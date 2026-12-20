"""A jig that holds shipping tags for the gripper at the robot's right: n_rows x n_cols sloped slots.

Every tag sits with its far end in a slot and its free end in the air toward the robot. tilt_deg < 0 (default): the
printed face looks at the robot's head camera, the free edge is the low one, and every row stands `far_raise` higher
than the row before it so that the hand passes over that row. tilt_deg > 0: the free edge is the high one.
Default: one column of three (a 2 x 3 jig leaves the hands no room beside the box, and its outer column is outside
the head camera's picture). Pure geometry
(numpy): scripts/tag_jig_sim.py draws it in Isaac Sim, scripts/yolo_tag/jig_check.py plans the pick for each slot.
All positions in the pelvis frame [m]; x ahead, y left, z up.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

TAG_LONG, TAG_SHORT = 0.09, 0.06  # the shipping tag (sim/text_labels.LABEL_W, LABEL_H)


@dataclass
class Jig:
    n_rows: int = 3
    n_cols: int = 1
    near_x: float = 0.26       # free edge of the near row, ahead of the pelvis
    row_pitch: float = 0.08    # every further row's free edge is this much further
    y_first: float = -0.25     # column nearest to the box
    col_pitch: float = 0.075   # columns go to the right
    edge_h: float = 0.08       # free edge of the near row above the table
    far_raise: float = 0.095   # every further row stands this much higher
    tilt_deg: float = -30.0    # tag plane vs the table plane; < 0: the free edge is the low one
    in_slot: float = 0.03      # length of tag held in the slot
    along: float = TAG_LONG    # tag side that runs down the slope (the other side lies across)

    @property
    def across(self) -> float:
        return TAG_SHORT if self.along == TAG_LONG else TAG_LONG

    def axes(self):
        """d: from the slot up the tag to its free edge; n: the printed face's normal; s: across the tag."""
        a = math.radians(self.tilt_deg)
        return np.array([-math.cos(a), 0.0, math.sin(a)]), np.array([math.sin(a), 0.0, math.cos(a)]), np.array([0.0, 1.0, 0.0])

    def tags(self, table_z: float) -> list[dict]:
        """The tags, near row first, in each row from the box outward: name, row, col, free (middle of the free
        edge), centre, corners (free-left, free-right, slot-right, slot-left, seen from the robot)."""
        d, n, s = self.axes()
        out = []
        for r in range(self.n_rows):
            for c in range(self.n_cols):
                free = np.array([self.near_x + r * self.row_pitch, self.y_first - c * self.col_pitch,
                                 table_z + self.edge_h + r * self.far_raise])
                end, hs = free - d * self.along, s * self.across / 2
                out.append(dict(name=f"row{r + 1}" + (f"_{c + 1}" if self.n_cols > 1 else ""), row=r, col=c, free=free, centre=free - d * self.along / 2,
                                corners=[free + hs, free - hs, end - hs, end + hs]))
        return out

    def parts(self, table_z: float) -> list[dict]:
        """Boxes that make up the jig: centre, size (x, y, z), pitch about y [rad]. A base plate, a block per row
        and two jaws per slot that hold the tag's last `in_slot`."""
        d, n, s = self.axes()
        a = math.radians(self.tilt_deg)
        tags = self.tags(table_z)
        ys = [t["free"][1] for t in tags]
        y_mid, wid = (max(ys) + min(ys)) / 2, max(ys) - min(ys) + self.across + 0.03
        out = []
        ends = [t["free"] - d * self.along for t in tags]
        x0, x1 = min(e[0] for e in ends) - self.in_slot * math.cos(a) - 0.005, max(e[0] for e in ends) + 0.015
        out.append(dict(name="plate", centre=[(x0 + x1) / 2, y_mid, table_z + 0.004], size=[x1 - x0, wid, 0.008], pitch=0.0))
        for r in range(self.n_rows):
            e = ends[self.n_cols * r]  # slot end of this row
            grip = e + d * self.in_slot  # where the tag leaves the jaws
            bx0, bx1 = grip[0] + 0.004, e[0] + 0.012
            top = e[2] - 0.004  # the block stops under the lower jaw
            out.append(dict(name=f"block{r}", centre=[(bx0 + bx1) / 2, y_mid, (table_z + top) / 2], size=[bx1 - bx0, wid, top - table_z], pitch=0.0))
            for c in range(self.n_cols):
                t = tags[self.n_cols * r + c]
                mid = t["free"] - d * (self.along - self.in_slot / 2)
                for k, off in (("lower", -0.004), ("upper", 0.004)):
                    out.append(dict(name=f"jaw_{t['name']}_{k}", centre=(mid + n * off).tolist(), size=[self.in_slot, self.across + 0.012, 0.006], pitch=a))
        return out

    def hand_room(self) -> list[float]:
        """For every row after the first: how far the top of the row before it lies under this row's tag plane [m].
        The open gripper reaches about 4 cm under the tag it comes for; less than that and it meets the row before."""
        d, n, s = self.axes()
        t = self.tags(0.0)
        out = []
        for r in range(1, self.n_rows):
            top = t[self.n_cols * (r - 1)]["free"] - d * self.along + np.array([0.012, 0.0, 0.010])  # back of the jaws
            out.append(float((t[self.n_cols * r]["free"] - top) @ n))
        return out

    def measured(self, table_z: float) -> list[dict]:
        """The tags as scripts/yolo_tag/tag_measure.py would report them (for pinch_tag.py --no_measure)."""
        d, n, s = self.axes()
        return [dict(conf=1.0, cut=False, centre=t["centre"].tolist(), n=n.tolist(), length=self.along, width=self.across,
                     free=t["free"].tolist(), a_in=(-d).tolist(), gap=float(t["free"][2] - table_z), beyond=0, tilt=self.tilt_deg, name=t["name"])
                for t in self.tags(table_z)]
