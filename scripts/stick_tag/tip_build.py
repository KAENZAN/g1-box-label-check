"""No stick: double-sided tape on the closed gripper's fingertips. The gripper comes down at 45 deg onto the tag, carries it to the box top,
the left hand holds it, the gripper lifts off. One checked plan per stamp point of a 2 cm grid."""
import sys, os, json, math, types, numpy as np
REPO = "/home/kalfazed/ghq/github.com/KAENZAN/g1-box-flip-vla"; sys.path.insert(0, REPO + "/scripts/stick_tag"); sys.path.insert(0, REPO + "/src")
HERE = os.path.dirname(os.path.abspath(__file__)); LIB = HERE + "/lib"; os.makedirs(LIB, exist_ok=True)
TZ, BOX_TOP = -0.052, 0.0665
sys.argv = ["stick_plan.py", "--table_z", str(TZ), "--box_h", str(BOX_TOP - TZ)]
import stick_plan as sp
import g1_box_flip.attach_tag as aat
from multiprocessing import Pool
kin, up, FPS = sp.kin, sp.up, sp.FPS
PLANE = lambda x, y: -0.0803 + 0.0586 * x - 0.0255 * y      # the table top as the depth camera saw it after the last stand-up (12/20)
DIP, TIP_UP, DY, MM = 45, 0.002, -0.020, 2.0                # the fingertips' centre stays 4 mm above the surface: their lower edge is what touches
def rot(az, dip=DIP):
    a, d = math.radians(az), math.radians(dip); x = np.array([math.cos(a) * math.cos(d), math.sin(a) * math.cos(d), -math.sin(d)]); y = np.array([-math.sin(a), math.cos(a), 0.0]); return np.c_[x, y, np.cross(x, y)]
def err(q, tip): m = kin.palm_poses(q)[1]; return float(np.linalg.norm(m.translation + m.rotation[:, 0] * sp.TIP - tip))
def plan(x, y, az, laz):
    P = np.array([x, y, PLANE(x, y) + TIP_UP]); B = np.array([sp.bx, sp.by + DY, BOX_TOP + TIP_UP]); R1, R2 = rot(az), rot(laz); SAFE = BOX_TOP + 0.07
    RL = aat.rpy(sp.args.left_yaw, sp.args.left_pitch, sp.TK.roll); tack = np.array([sp.bx, sp.by + 0.025, BOX_TOP - sp.TK.depth + 0.001]) - RL @ np.array(sp.TK.tip); Lr, Lo, Lt = sp.Lr, (tack + up * 0.06, RL), (tack, RL)
    q, segs, bad = sp.qr.copy(), [], None
    def add(name, qs, e, contact=None, left=False):
        nonlocal q, bad
        qf = q; cs = [sp.clear(v, stick=False) for v in list(qs[::3]) + [qs[-1]]]; w = {k: min(c[k] for c in cs) for k in ("body", "table", "box")}
        speed = float(np.degrees(np.abs(np.diff(np.vstack([qf[None], qs]), axis=0)).max()) * FPS); why = None
        if e > 0.004: why = "an arm does not reach"
        elif speed > 150: why = f"a joint would jump ({speed:.0f} deg/s)"
        elif w["body"] < (0.008 if left else 0.015): why = "an arm would touch the body or the other arm"
        elif contact != "table" and w["table"] < 0.004: why = "the gripper would touch the table"
        elif contact != "box" and w["box"] < 0.003: why = "the gripper would touch the box"
        if float(np.degrees(min((qs - kin.q_lo).min(), (kin.q_hi - qs).min()))) < 2: why = why or "a joint at its limit"
        segs.append(types.SimpleNamespace(name=name, q=qs)); q = qs[-1]; bad = bad or (f"{name}: {why}" if why else None)
    # over the tag: joint by joint from the ready pose
    t0 = P + up * 0.08; q1 = sp.solve(Lr[0], Lr[1], t0, R1, sp.qr, iters=300); add("over_tag", sp.joint_move(q, q1), err(q1, t0))
    qs, e = sp.path(q, t0, R1, P, R1, Lr, Lr); add("touch", qs, e, "table")
    segs.append(types.SimpleNamespace(name="press", q=np.repeat(q[None], int(0.6 * FPS), 0)))
    t1 = P + up * 0.09; qs, e = sp.path(q, P, R1, t1, R1, Lr, Lr); add("lift_tag", qs, e, "table")
    # across to above the box top
    hi0 = np.array([P[0], P[1], max(t1[2], SAFE)]); hi1 = B + up * (SAFE - B[2]); parts, e = [], 0.0; qq, pp = q, t1
    if hi0[2] > t1[2] + 1e-6: qa, e1 = sp.path(qq, pp, R1, hi0, R1, Lr, Lr); parts.append(qa); qq, pp, e = qa[-1], hi0, max(e, e1)
    qa, e1 = sp.path(qq, pp, R1, hi1, R2, Lr, Lr)
    if e1 > 0.004 or float(np.degrees(np.abs(np.diff(np.vstack([qq[None], qa]), axis=0)).max()) * FPS) > 150:
        q1 = sp.solve(Lr[0], Lr[1], hi1, R2, sp.qr, iters=300); e1 = err(q1, hi1); qa = sp.joint_move(qq, q1, speed=0.8)
    parts.append(qa); e = max(e, e1); add("over_box", np.vstack(parts), e)
    qs, e = sp.path(q, hi1, R2, B, R2, Lr, Lr); add("lay", qs, e, "box")
    qs, e = sp.path(q, B, R2, B, R2, Lr, Lo); add("hold_over", qs, e, "box", True)
    qs, e = sp.path(q, B, R2, B, R2, Lo, Lt); add("hold", qs, e, "box", True)
    t2 = B + up * 0.07; qs, e = sp.path(q, B, R2, t2, R2, Lt, Lt); add("peel", qs, e, "box", True)
    qs, e = sp.path(q, t2, R2, t2, R2, Lt, Lo); add("left_up", qs, e, "box", True)
    qs, e = sp.path(q, t2, R2, t2, R2, Lo, Lr); add("left_home", qs, e, None, True)
    qs, e = sp.path(q, t2, R2, sp.tip_r, sp.Rr.rotation, Lr, Lr); add("back", qs, e)      # straight back to the ready pose: joint by joint the gripper would sweep through the box
    add("settle", sp.joint_move(q, sp.qr), 0.0)
    return segs, bad
def one(j):
    x, y, azs, lays = j; name = f"t_{x*1000:.0f}_{-y*1000:.0f}"; last = None
    for laz in lays:
        for az in sorted(azs, key=lambda a: abs((a - laz + 180) % 360 - 180))[:2]:
            try: segs, bad = plan(x, y, az, laz)
            except Exception as ex: segs, bad = None, f"error: {ex}"
            last = bad
            if bad is None:
                n = [len(s.q) for s in segs]
                np.savez_compressed(f"{LIB}/{name}.npz", q=np.vstack([s.q for s in segs]).astype(np.float32), mm=np.full(sum(n), MM, np.float32), holding=np.zeros(sum(n), bool),
                                    seg=np.concatenate([np.full(k, i) for i, k in enumerate(n)]).astype(np.int16), names=np.array([s.name for s in segs]), table_z=TZ, box_top=BOX_TOP)
                json.dump(dict(x=x, y=y, az=az, lay_az=laz, turn=laz - az, ok=True, why=None, seconds=sum(n) / FPS), open(f"{LIB}/{name}.json", "w")); print(f"({x*100:.0f}, {y*100:+.0f}) az {az:+d} -> box {laz:+d}: plans, {sum(n)/FPS:.0f} s", flush=True); return True
    json.dump(dict(x=x, y=y, az=0, lay_az=0, turn=0, ok=False, why=last), open(f"{LIB}/{name}.json", "w")); print(f"({x*100:.0f}, {y*100:+.0f}): REFUSED, {last}", flush=True); return False
if __name__ == "__main__":
    S1 = json.load(open(HERE + "/stage1_flat.json")); lays = [int(a) for a, v in S1[-3]["ok"][str(DIP)].items() if v >= 8] or [int(a) for a in S1[-3]["ok"][str(DIP)]]
    J = [(e["P"][0], e["P"][1], [int(a) for a in e["ok"][str(DIP)]], lays) for e in S1[:-3] if e["ok"][str(DIP)]]
    if os.environ.get("ONE"): J = [j for j in J if abs(j[0] - 0.37) < 1e-6 and abs(j[1] + 0.22) < 1e-6]
    print(len(J), "points, box turns", lays, flush=True)
    with Pool(19) as p: r = p.map(one, J, chunksize=1)
    print(sum(r), "of", len(J), "plan")
