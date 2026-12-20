"""Per-box stop on unsafe joint targets in the scripted show simulation."""
import numpy as np

from g1_box_flip.collision import BodyCollision, _load


class ClearanceGuard:
    """Check discrete, rate-limited commands. This does not certify swept or measured poses."""

    def __init__(self, kin, side, threshold):
        self.bc = BodyCollision(kin, side)
        self.threshold = threshold
        self.names = list(self.bc.moving) + list(self.bc.static)
        verts = [_load(side)["bodies"][b][0] for b in self.names]
        lo, hi = (np.stack([fn(v, axis=0) for v in verts]) for fn in (np.min, np.max))
        self.centers, self.radius = (hi + lo) / 2, (hi - lo) / 2
        # Same body and inter-arm pairs as BodyCollision.check(table=False).
        pairs = [(i, j) for i, a in enumerate(self.names) if a in self.bc.moving
                 for j, b in enumerate(self.names) if b in self.bc.static or
                 (a.startswith("left_") and b.startswith("right_") and b in self.bc.moving)]
        self.ii, self.jj = np.asarray(pairs).T
        self.hulls = {}
        for name in self.names:
            mesh = self.bc.shapes[name]
            mesh.buildConvexHull(True, "Qt")
            self.hulls[name] = mesh.convex

    def safe(self, q):
        return self.minimum(q, self.threshold) >= self.threshold

    def minimum(self, q, upper=np.inf):
        """Minimum mesh clearance capped at upper, for online and offline checks."""
        if not np.isfinite(q).all():
            return -np.inf
        bc = self.bc
        poses = {**bc.static, **bc.poses(q)}
        matrices = np.stack([poses[n] for n in self.names])
        rot = matrices[:, :3, :3]
        center = np.einsum("ijk,ik->ij", rot, self.centers) + matrices[:, :3, 3]
        half = np.einsum("ijk,ik->ij", np.abs(rot), self.radius)
        i, j = self.ii, self.jj
        sep = np.maximum(0., np.abs(center[i] - center[j]) - half[i] - half[j])
        # Both bounding boxes and convex hulls contain the corresponding mesh.
        lower = np.linalg.norm(sep, axis=1)
        for idx in np.argsort(lower):
            if lower[idx] > max(0., upper) + 1e-5:
                break
            a, b = self.names[i[idx]], self.names[j[idx]]
            if bc._dist(self.hulls[a], poses[a], self.hulls[b], poses[b]) > max(0., upper) + 1e-5:
                continue
            distance = bc._dist(bc.shapes[a], poses[a], bc.shapes[b], poses[b])
            if not np.isfinite(distance):
                return -np.inf
            upper = min(distance, upper)
        return upper


def trajectory_clearance(guard, labels, applied):
    """Minimum over every saved label and rate-limited target, including the last frame."""
    if labels.shape != applied.shape or not len(labels):
        raise ValueError("Expected matching, nonempty command sequences")
    minimum = np.inf
    for label, target in zip(labels, applied):
        minimum = guard.minimum(label.astype(np.float64), minimum)
        if not np.array_equal(label, target):
            minimum = guard.minimum(target.astype(np.float64), minimum)
    return minimum
