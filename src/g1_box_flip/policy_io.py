"""Wire format shared by the policy server and its clients (sim eval, real robot).

Requests and replies are dicts of plain Python values; numpy arrays are stored as .npy bytes so
the two ends may run different numpy versions. Transport: ZeroMQ REQ/REP.

Request:  {"state": (B,14) float32, "image": (B,H,W,3) uint8, "task": [str] * B}
Reply:    {"actions": (B,T,14) float32, "infer_ms": float}  absolute arm joint targets
"""
from __future__ import annotations

import io
import pickle

import numpy as np


def _pack_array(a: np.ndarray) -> dict:
    buf = io.BytesIO()
    np.save(buf, np.ascontiguousarray(a), allow_pickle=False)
    return {"__npy__": buf.getvalue()}


def _unpack(v):
    if isinstance(v, dict) and "__npy__" in v:
        return np.load(io.BytesIO(v["__npy__"]), allow_pickle=False)
    return v


def dumps(msg: dict) -> bytes:
    return pickle.dumps({k: _pack_array(v) if isinstance(v, np.ndarray) else v for k, v in msg.items()})


def loads(data: bytes) -> dict:
    # Only use between our own processes on a trusted network: pickle can execute code.
    return {k: _unpack(v) for k, v in pickle.loads(data).items()}


class PolicyClient:
    def __init__(self, address: str = "tcp://127.0.0.1:5555", timeout_ms: int = 30000,
                 hand: str | None = None, hand_side: str | None = None):
        """hand / hand_side: the robot the task strings are completed for (g1_box_flip.tasks);
        default configs/sim.yaml."""
        from g1_box_flip.sim_config import CFG

        self.hand = hand or CFG.robot.hand
        self.hand_side = hand_side or CFG.robot.hand_side
        import zmq

        self.ctx = zmq.Context.instance()
        self.sock = self.ctx.socket(zmq.REQ)
        self.sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.connect(address)

    def infer(self, state: np.ndarray, image: np.ndarray, task: list[str]) -> dict:
        from g1_box_flip.tasks import task_text

        task = [task_text(t, self.hand, self.hand_side) for t in task]
        self.sock.send(dumps({"state": state.astype(np.float32), "image": image.astype(np.uint8), "task": task}))
        return loads(self.sock.recv())


# Upper bound on one VLA primitive [s]. The training episodes (experts at primitives.timing_scale 1.6)
# last up to: rotate 8.5 s, pull 8.1, straighten 7.9, push 6.9, and end with the arms back at the ready
# pose; cutting a policy off before that leaves the arms mid-motion and the next primitive starts from a
# pose it never saw. The robot routine and the sim chained run stop earlier, once the arms are back and still.
HORIZON_S = {"rotate": 10.0, "straighten": 9.5, "push": 8.5, "pull": 10.0}
# A VLA primitive is done once the arms have left the ready pose (some joint more than LEFT_TOL away),
# come back within READY_TOL and stayed slower than STILL_SPEED for 10 control steps. The scripted
# experts stay more than ~0.38 rad away while working and are back within 0.25 rad 1 s after the end;
# policies hover 0.1-0.3 rad from the pose at the end, so a tighter tolerance never fires. "Has left"
# matters: a policy can wait at the ready pose for 2-3 s before it starts, which is not the end.
READY_TOL = 0.3  # [rad] max joint offset from the ready pose that counts as "back"
LEFT_TOL = 0.45  # [rad] max joint offset that counts as "has left the ready pose"
STILL_SPEED = 0.15  # [rad/s] max joint speed that counts as "still"


def horizon_s(primitive: str) -> float:
    return HORIZON_S["rotate" if primitive.startswith(("rotate", "yaw")) else primitive]


def exec_steps_for(primitive: str, override: int | None = None) -> int | None:
    """Steps of each chunk to run for a primitive ('yaw'/'rotate*', 'straighten', 'push', 'pull'):
    `override` when given (0 = whole chunk), else configs/sim.yaml policy.exec_steps. None = whole chunk."""
    if override is not None:
        return override or None
    from g1_box_flip.sim_config import CFG

    key = "rotate" if primitive.startswith(("rotate", "yaw")) else primitive
    table = getattr(getattr(CFG, "policy", None), "exec_steps", None)
    n = getattr(table, key, 0) if table is not None else 0
    return int(n) or None


class AsyncChunkExecutor:
    """Executes action chunks at the control rate while the next chunk is inferred in the background.

    The robot never waits for inference after the first chunk: when `lead` steps of the current chunk
    are left, the latest observation is sent; when the reply arrives, the new chunk replaces the old
    one, skipping the steps that already elapsed since that observation was taken.

    exec_steps: steps of each chunk to run before switching; None (default) runs the whole chunk.
    Replanning every few steps made the policies jitter between noise samples: in sim, GR00T went from
    31% to 41% and X-VLA (30-step chunks) to 52% closed-loop success when whole chunks were run.
    """

    def __init__(self, client: PolicyClient, task: str, exec_steps: int | None = None, lead: int = 4, adaptive: bool = True):
        import threading

        self.client, self.task, self.exec_steps, self.lead = client, task, exec_steps, lead
        self.lead0, self.adaptive = lead, adaptive
        self.chunk, self.idx = None, 0
        self.pending = None  # (thread, result dict, step counter at observation)
        self.k = 0  # control steps so far
        self.lock = threading.Lock()
        self.latency_steps = []
        # sim only: G1_POLICY_LATENCY_STEPS=N withholds every reply (after the first, blocking one) until N control
        # steps have passed since its observation, as an inference of N/30 s does on the robot. In sim a reply
        # arrives within 1-2 steps, so without this the stale-observation path the robot runs is never exercised.
        import os

        self.emulate = int(os.environ.get("G1_POLICY_LATENCY_STEPS", "0"))

    def _request(self, state, img):
        import threading

        res = {}
        k_obs = self.k

        def work():
            res["rep"] = self.client.infer(state[None].astype(np.float32), img[None], [self.task])

        t = threading.Thread(target=work, daemon=True)
        t.start()
        self.pending = (t, res, k_obs)

    def step(self, state: np.ndarray, img: np.ndarray) -> np.ndarray:
        if self.chunk is None:  # first chunk: blocking
            rep = self.client.infer(state[None].astype(np.float32), img[None], [self.task])
            if "error" in rep:
                raise RuntimeError(rep["error"])
            self.chunk, self.idx = rep["actions"][0], 0
        if self.pending is not None and self.emulate:
            if self.k - self.pending[2] >= self.emulate:
                self.pending[0].join()  # sim: the reply is due now
        if self.pending is not None and not self.pending[0].is_alive() and self.k - self.pending[2] >= self.emulate:
            _, res, k_obs = self.pending
            self.pending = None
            rep = res.get("rep", {"error": "no reply"})
            if "error" in rep:
                raise RuntimeError(rep["error"])
            elapsed = self.k - k_obs
            self.latency_steps.append(elapsed)
            self.chunk, self.idx = rep["actions"][0], elapsed
            # the next request goes out early enough for its reply to arrive before this chunk runs out: with the
            # fixed lead of 4 steps an inference of 0.5 s (15 steps) left the arms holding the last action for 11
            # steps of every 30. Never later than the fixed lead, never earlier than half a chunk.
            if self.adaptive:
                n_ = self.exec_steps or len(self.chunk)
                self.lead = int(min(max(self.lead0, max(self.latency_steps[-3:]) + 1), n_ // 2 + 4))
        n = self.exec_steps or len(self.chunk)
        if self.pending is None and self.idx >= n - self.lead:
            self._request(state, img)
        a = self.chunk[min(self.idx, len(self.chunk) - 1)]
        self.idx += 1
        self.k += 1
        return a

    def close(self):
        if self.pending is not None:
            self.pending[0].join(timeout=5)
