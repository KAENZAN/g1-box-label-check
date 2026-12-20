"""AsyncChunkExecutor: no waiting after the first chunk, and new chunks are aligned to their observation."""
import time

import numpy as np

from g1_box_flip.policy_io import AsyncChunkExecutor


class FakeClient:
    """Returns chunk[i] = observed step counter + i (state[0] carries the step counter); 0.1 s latency."""

    def infer(self, state, image, task):
        time.sleep(0.1)
        k = float(state[0, 0])
        return {"actions": (k + np.arange(16, dtype=np.float32))[None, :, None].repeat(14, -1)}


def test_async_alignment():
    ex = AsyncChunkExecutor(FakeClient(), "t", exec_steps=8, lead=4)
    out, t0 = [], time.perf_counter()
    for k in range(90):
        a = ex.step(np.full(14, k, np.float32), np.zeros((4, 4, 3), np.uint8))
        out.append(a[0])
        time.sleep(1 / 30)
    ex.close()
    out = np.array(out)
    # the action for step k is always the chunk entry meant for step k (no lag, no skipped steps)
    assert np.abs(out - np.arange(90)).max() <= 1
    assert len(ex.latency_steps) >= 5


def test_lead_follows_the_measured_inference_time():
    """An inference that takes 12 control steps: after the first late reply the requests go out 13 steps before
    the chunk ends, so the arms do not hold the last action while they wait."""
    import time

    import numpy as np

    from g1_box_flip.policy_io import AsyncChunkExecutor

    class SlowClient:
        def __init__(self):
            self.n = 0

        def infer(self, state, image, task):
            self.n += 1
            if self.n > 1:
                time.sleep(0.12)
            base = 100.0 * self.n
            return {"actions": np.array([[[base + i] * 14 for i in range(30)]], dtype=np.float32)}

    ex = AsyncChunkExecutor(SlowClient(), "t")
    out = []
    for _ in range(120):
        out.append(float(ex.step(np.zeros(14, np.float32), np.zeros((4, 4, 3), np.uint8))[0]))
        time.sleep(0.01)
    assert ex.lead >= 12
    # held steps = repeats of the same command; only the first switch (fixed lead of 4) may hold
    held = sum(1 for a, b in zip(out[45:], out[46:]) if a == b)
    assert held <= 2, held


def test_emulated_latency_withholds_the_reply(monkeypatch):
    """G1_POLICY_LATENCY_STEPS=8: the second chunk takes over 8 steps after its observation, at its own step 8."""
    import numpy as np

    from g1_box_flip.policy_io import AsyncChunkExecutor

    class Client:
        n = 0

        def infer(self, state, img, task):
            self.n += 1
            return {"actions": [np.full((30, 14), float(self.n)) + np.arange(30)[:, None] / 100.0]}

    monkeypatch.setenv("G1_POLICY_LATENCY_STEPS", "8")
    ex = AsyncChunkExecutor(Client(), "t")
    out = [ex.step(np.zeros(14), np.zeros((4, 4, 3), np.uint8))[0] for _ in range(40)]
    first2 = next(i for i, v in enumerate(out) if v >= 2.0)
    assert first2 == 26 + 8  # requested with 4 steps left (step 26), in force 8 steps later
    assert abs(out[first2] - 2.08) < 1e-6  # ... at the new chunk's step 8
    assert ex.latency_steps == [8] and ex.lead == 9
