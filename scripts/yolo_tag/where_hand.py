"""Read-only: where is the right gripper now (from the joint angles) compared with the last pinch plan, and where
does the head camera see the tag? Publishes nothing."""
import sys, json, time, numpy as np
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "..", "src"))
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
from g1_box_flip.kinematics import G1ArmKinematics
ChannelFactoryInitialize(0, "end0"); got = []
s = ChannelSubscriber("rt/lowstate", LowState_); s.Init(lambda m: got.append(m), 10); time.sleep(1.0)
q = np.array([got[-1].motor_state[i].q for i in range(15, 29)]); waist = [got[-1].motor_state[i].q for i in (12, 13, 14)]
kin = G1ArmKinematics(); m = kin.palm_poses(q)[1]; tip = m.translation + m.rotation[:, 0] * 0.145
P = json.load(open(__import__("os").path.join(__import__("os").environ.get("YOLO_TAG_OUT", "outputs/yolo_tag"), "pinch_target.json")))
print("right arm now (deg):", np.round(np.degrees(q[7:]), 1).tolist(), " waist yaw/roll/pitch (deg):", np.round(np.degrees(waist), 1).tolist())
print("fingertip centre from the joint angles: x %.1f y %+.1f z %+.1f cm" % tuple(tip * 100))
for k in ("pre", "G"):
    d = (tip - np.array(P[k])) * 100; print(f"   minus the planned '{'to_tag' if k == 'pre' else 'insert'}' point: dx {d[0]:+.1f} dy {d[1]:+.1f} dz {d[2]:+.1f} cm")
print("finger axis (hand y) in the pelvis frame:", np.round(m.rotation[:, 1], 2).tolist(), "(z near +-1 = one finger above the other)")
print("tag free end as measured: x %.1f y %+.1f z %+.1f cm" % tuple(np.array(P["free"]) * 100))
