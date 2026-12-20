"""Real-robot interface for the 14 arm joints of a G1 (29 DoF), with Dex3 hands or one Dex1-1 gripper.

Talks unitree_sdk2py (CycloneDDS). Two modes, as in Unitree's xr_teleoperate:
  - "debug":  rt/lowcmd. The robot is in debug mode (hanging on the gantry, sport mode released).
              We command every motor: arms track our targets, all other joints hold where they were.
  - "motion": rt/arm_sdk. The built-in locomotion controller keeps the legs; we only blend in the
              arms (weight on motor 29 ramps 0 -> 1 on start and 1 -> 0 on stop).

A 250 Hz publisher thread interpolates between the 30 Hz targets of the policy/expert, clamps joint
velocity and limits, and adds the gravity feed-forward torque (the sim robot is gravity-free, the
real arm sags ~2 cm under PD alone).

Gains follow xr_teleoperate: shoulder/elbow kp 80 kd 3, wrist kp 40 kd 1.5, other joints kp 300 kd 3
(kp 80 for the weak ankle-pitch motors).
"""
from __future__ import annotations

import threading
import time

import numpy as np

from g1_box_flip.kinematics import ARM_JOINTS, G1ArmKinematics

NUM_MOTORS = 29
ARM_IDS = np.arange(15, 29)  # Unitree motor index of ARM_JOINTS, same order
WEIGHT_ID = 29  # kNotUsedJoint0: arm_sdk blend weight
WEAK_IDS = {4, 10}  # ankle pitch
WAIST_YAW_ID = 12
WAIST_LIMIT = np.radians(100.0)  # the joint turns +-150 deg; nothing here needs more than 90
KP_ARM = np.array([80, 80, 80, 80, 40, 40, 40] * 2, dtype=np.float64)
KD_ARM = np.array([3, 3, 3, 3, 1.5, 1.5, 1.5] * 2, dtype=np.float64)

DEX1_OPEN_Q = 5.4  # Dex1-1 motor angle fully open [rad]; 0 = closed

# Dex3: 7 motors per hand, order thumb_0, thumb_1, thumb_2, middle_0, middle_1, index_0, index_1
DEX3_PUSH_Q = {
    "left": np.array([0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
    "right": np.array([0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0]),
}


def dex3_mode_byte(motor_id: int, status: int = 0x01, timeout: int = 0) -> int:
    return (motor_id & 0x0F) | ((status & 0x07) << 4) | ((timeout & 0x01) << 7)


def step_toward(q_cur: np.ndarray, q_goal: np.ndarray, max_step: float) -> np.ndarray:
    """Move from q_cur toward q_goal by at most max_step on the largest joint (direction kept)."""
    d = q_goal - q_cur
    scale = np.max(np.abs(d)) / max_step if max_step > 0 else np.inf
    return q_cur + d / max(scale, 1.0)


def gripper_rad(open_mm: float, rad_per_mm: float) -> float:
    """Dex1-1 motor command [rad] for a total finger opening [mm], inside the motor's 0 (closed) .. 5.4 (open)."""
    return float(np.clip(open_mm * rad_per_mm, 0.0, DEX1_OPEN_Q))


class ArmCommandShaper:
    """Pure logic of the publisher thread (testable without a robot)."""

    def __init__(self, q0: np.ndarray, q_lo: np.ndarray, q_hi: np.ndarray, max_vel: float, rate_hz: float,
                 target_period: float):
        self.q_lo, self.q_hi = q_lo, q_hi
        self.max_step = max_vel / rate_hz
        self.dt = 1.0 / rate_hz
        self.target_period = target_period
        self.q_cmd = np.clip(q0, q_lo, q_hi).astype(np.float64)
        self.seg_start = self.q_cmd.copy()
        self.seg_goal = self.q_cmd.copy()
        self.seg_t = 0.0
        self.vguard = None  # (VerticalGuard, points_fn): see set_vertical_guard
        self._P = None

    def set_vertical_guard(self, guard):
        """zguard.VerticalGuard: every step is slowed so that the hands obey its vertical limits."""
        self.vguard, self._P = guard, None

    def set_target(self, q: np.ndarray):
        self.seg_start = self.q_cmd.copy()
        self.seg_goal = np.clip(np.asarray(q, dtype=np.float64), self.q_lo, self.q_hi)
        self.seg_t = 0.0

    def tick(self) -> np.ndarray:
        self.seg_t = min(self.seg_t + self.dt, self.target_period)
        s = self.seg_t / self.target_period
        desired = self.seg_start + s * (self.seg_goal - self.seg_start)
        q_new = step_toward(self.q_cmd, desired, self.max_step)
        if self.vguard is not None:
            if self._P is None:
                self._P = self.vguard.points_fn(self.q_cmd)
            P_new = self.vguard.points_fn(q_new)
            k = self.vguard.scale(self._P, P_new, self.dt)
            if k < 1.0:
                q_new = self.q_cmd + k * (q_new - self.q_cmd)
                P_new = self.vguard.points_fn(q_new)
            self._P = P_new
        self.q_cmd = q_new
        return self.q_cmd


def waist_shaper(q0: float, max_vel: float, rate_hz: float, target_hz: float) -> ArmCommandShaper:
    lim = np.array([WAIST_LIMIT])
    return ArmCommandShaper(np.array([float(q0)]), -lim, lim, max_vel, rate_hz, 1.0 / target_hz)


class G1Arms:
    def __init__(self, iface: str, mode: str = "debug", dex3: bool = False, gravity_ff: bool = True,
                 max_vel: float | None = None, rate_hz: float = 250.0, target_hz: float = 30.0, domain_id: int = 0,
                 dex1_side: str | None = None, waist: bool = False):
        """waist: the waist yaw follows set_waist_target() instead of holding its start angle (motion mode only: turning
        the upper body moves the weight, and in debug mode nothing balances the robot). dex3: command Dex3 hands (rt/dex3/*/cmd). dex1_side: 'left'/'right' = the arm with a Dex1-1
        gripper, held closed (rt/dex1/<side>/cmd, unitree_go MotorCmds_, q 0 = closed .. 5.4 = open)."""
        assert mode in ("debug", "motion")
        if waist and mode != "motion":
            raise ValueError("turning the waist needs mode 'motion': in debug mode nothing keeps the robot's balance")
        self.use_waist, self.waist_shaper = waist, None
        self.mode, self.use_dex3, self.gravity_ff = mode, dex3, gravity_ff
        self.dex1_side = dex1_side
        if max_vel is None:  # the speed the training data was limited to (configs/sim.yaml)
            from g1_box_flip.sim_config import CFG

            max_vel = float(CFG.robot.max_joint_speed)
        self.rate_hz, self.target_hz, self.max_vel = rate_hz, target_hz, max_vel
        self.kin = G1ArmKinematics(limit_margin=0.02)
        self._lock = threading.Lock()
        self._state = None
        self._running = False
        self._weight = 0.0

        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__HandCmd_, unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandCmd_, LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        ChannelFactoryInitialize(domain_id, iface)
        self._crc = CRC()
        self._msg = unitree_hg_msg_dds__LowCmd_()
        topic = "rt/lowcmd" if mode == "debug" else "rt/arm_sdk"
        self._pub = ChannelPublisher(topic, LowCmd_)
        self._pub.Init()
        self._sub = ChannelSubscriber("rt/lowstate", LowState_)
        self._sub.Init(self._on_state, 10)
        if dex3:
            self._hand_pubs = {s: ChannelPublisher(f"rt/dex3/{s}/cmd", HandCmd_) for s in ("left", "right")}
            for p in self._hand_pubs.values():
                p.Init()
            self._hand_msgs = {s: unitree_hg_msg_dds__HandCmd_() for s in ("left", "right")}
        if dex1_side:
            from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_
            from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_

            self._grip_pub = ChannelPublisher(f"rt/dex1/{dex1_side}/cmd", MotorCmds_)
            self._grip_pub.Init()
            self._grip_msg = MotorCmds_(cmds=[unitree_go_msg_dds__MotorCmd_()])
            self._grip_state = None
            self._grip_sub = ChannelSubscriber(f"rt/dex1/{dex1_side}/state", MotorStates_)
            self._grip_sub.Init(self._on_gripper, 10)

    # ---- state -------------------------------------------------------------------------------
    def _on_state(self, msg):
        q = np.array([msg.motor_state[i].q for i in range(NUM_MOTORS)])
        dq = np.array([msg.motor_state[i].dq for i in range(NUM_MOTORS)])
        with self._lock:
            self._state = (q, dq, msg.mode_machine, time.time())

    def wait_state(self, timeout: float = 5.0):
        t0 = time.time()
        while self._state is None:
            if time.time() - t0 > timeout:
                raise TimeoutError("no rt/lowstate received: check the network interface and robot mode")
            time.sleep(0.01)

    def motor_q(self) -> np.ndarray:
        with self._lock:
            return self._state[0].copy()

    def arm_q(self) -> np.ndarray:
        return self.motor_q()[ARM_IDS]

    def state_age(self) -> float:
        with self._lock:
            return time.time() - self._state[3]

    # ---- command -----------------------------------------------------------------------------
    def start(self):
        self.wait_state()
        q_all = self.motor_q()
        with self._lock:
            mode_machine = self._state[2]
        m = self._msg
        m.mode_pr = 0
        m.mode_machine = mode_machine
        for i in range(NUM_MOTORS):
            m.motor_cmd[i].mode = 1
            m.motor_cmd[i].q = float(q_all[i])
            m.motor_cmd[i].dq = 0.0
            m.motor_cmd[i].tau = 0.0
            m.motor_cmd[i].kp = 80.0 if i in WEAK_IDS else 300.0
            m.motor_cmd[i].kd = 3.0
        for j, i in enumerate(ARM_IDS):
            m.motor_cmd[i].kp = float(KP_ARM[j])
            m.motor_cmd[i].kd = float(KD_ARM[j])
        self.shaper = ArmCommandShaper(q_all[ARM_IDS], self.kin.q_lo, self.kin.q_hi, self.max_vel, self.rate_hz,
                                       1.0 / self.target_hz)
        if self.use_waist:
            from g1_box_flip.sim_config import CFG

            self.waist_shaper = waist_shaper(q_all[WAIST_YAW_ID], float(CFG.release.max_waist_speed), self.rate_hz, self.target_hz)
        self._running = True
        self._weight = 0.0 if self.mode == "motion" else 1.0
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        if self.mode == "motion":
            self._ramp_weight(1.0, 1.0)

    def _ramp_weight(self, to: float, seconds: float):
        n = max(1, int(seconds * 50))
        w0 = self._weight
        for k in range(1, n + 1):
            self._weight = w0 + (to - w0) * k / n
            time.sleep(seconds / n)

    def _loop(self):
        dt = 1.0 / self.rate_hz
        m = self._msg
        while self._running:
            t0 = time.perf_counter()
            if self.state_age() > 0.1:
                # stale state: freeze the command where it is (do not extrapolate)
                q_cmd = self.shaper.q_cmd
            else:
                q_cmd = self.shaper.tick()
                if self.waist_shaper is not None:
                    m.motor_cmd[WAIST_YAW_ID].q = float(self.waist_shaper.tick()[0])
            tau = self.kin.gravity_torque(self.arm_q()) if self.gravity_ff else np.zeros(14)
            for j, i in enumerate(ARM_IDS):
                m.motor_cmd[i].q = float(q_cmd[j])
                m.motor_cmd[i].dq = 0.0
                m.motor_cmd[i].tau = float(tau[j])
            if self.mode == "motion":
                m.motor_cmd[WEIGHT_ID].q = float(self._weight)
            m.crc = self._crc.Crc(m)
            self._pub.Write(m)
            time.sleep(max(0.0, dt - (time.perf_counter() - t0)))

    def set_arm_target(self, q14: np.ndarray):
        self.shaper.set_target(q14)

    def set_table_guard(self, table_z: float, front_x: float = 0.19, **kw):
        """Limit the hands' vertical speed over the table and keep them above table_z - 1 cm (robot/zguard.py).
        Call after start()."""
        from g1_box_flip.robot.zguard import HandHeights, VerticalGuard

        hh = HandHeights(G1ArmKinematics(limit_margin=0.02))  # own model data: runs in the publisher thread
        g = VerticalGuard(hh.xyz, table_z, front_x, **kw)
        self.shaper.set_vertical_guard(g)
        self.table_guard = g
        return g

    def set_waist_target(self, yaw: float):
        """Waist yaw [rad], left positive; limited to +-100 deg and release.max_waist_speed."""
        if self.waist_shaper is None:
            raise RuntimeError("G1Arms(waist=True) and start() first")
        self.waist_shaper.set_target(np.array([yaw]))

    def move_to(self, q14: np.ndarray, duration: float):
        """Blocking smooth move (cosine profile) from the current command to q14."""
        q0 = self.shaper.q_cmd.copy()
        n = max(1, int(duration * self.target_hz))
        for k in range(1, n + 1):
            s = 0.5 - 0.5 * np.cos(np.pi * k / n)
            self.set_arm_target(q0 + s * (q14 - q0))
            time.sleep(1.0 / self.target_hz)

    def set_hands(self, q: dict[str, np.ndarray], kp: float = 1.5, kd: float = 0.2):
        if not self.use_dex3:
            return
        for side, qs in q.items():
            msg = self._hand_msgs[side]
            for i in range(7):
                c = msg.motor_cmd[i]
                c.mode = dex3_mode_byte(i)
                c.q, c.dq, c.tau, c.kp, c.kd = float(qs[i]), 0.0, 0.0, kp, kd
            self._hand_pubs[side].Write(msg)

    def set_gripper(self, q: float = 0.0, kp: float = 5.0, kd: float = 0.05):
        """Dex1-1 position command: q 0 = closed .. 5.4 = open (motor units). Gains: start low and
        check on site; the gripper only has to stay shut while it pushes."""
        if not self.dex1_side:
            return
        c = self._grip_msg.cmds[0]
        c.q, c.dq, c.tau, c.kp, c.kd = float(q), 0.0, 0.0, kp, kd
        self._grip_pub.Write(self._grip_msg)

    def set_gripper_mm(self, open_mm: float, rad_per_mm: float):
        """Dex1-1 by finger opening [mm] beyond closed; rad_per_mm: configs/sim.yaml attach.gripper_rad_per_mm."""
        self.set_gripper(gripper_rad(open_mm, rad_per_mm))

    def _on_gripper(self, msg):
        if msg.states:
            with self._lock:
                self._grip_state = (float(msg.states[0].q), float(msg.states[0].tau_est), time.time())

    def gripper_state(self, max_age: float = 0.5) -> tuple[float, float] | None:
        """(motor angle [rad], torque estimate) of the Dex1-1, or None without a recent message."""
        with self._lock:
            st = getattr(self, "_grip_state", None)
        return None if st is None or time.time() - st[2] > max_age else st[:2]

    def fold_thumbs(self):
        """The hand pose used in sim: Dex3 thumbs folded along the fingers, or the Dex1 gripper closed.
        Hand commands are not streamed by the arm thread, so call this a few times at start."""
        for _ in range(20):
            self.set_hands(DEX3_PUSH_Q)
            self.set_gripper(0.0)
            time.sleep(0.02)

    def stop(self):
        """Stop streaming. In motion mode the arms are handed back to the built-in controller. In debug
        mode the motors keep the last command only until the robot's command timeout, so move the
        arms to a rest pose (hanging down) before calling this."""
        if not self._running:
            return
        self.set_arm_target(self.shaper.q_cmd)
        if self.mode == "motion":
            self._ramp_weight(0.0, 2.0)
        self._running = False
        self._thread.join(timeout=1.0)


__all__ = ["G1Arms", "ArmCommandShaper", "ARM_IDS", "ARM_JOINTS", "dex3_mode_byte", "step_toward"]
