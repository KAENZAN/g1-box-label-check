"""Offline: for which places, heights and slopes of the tag edge does the pick part of pinch_tag.py plan?
Same arm model, same straight-line paths and limits as pinch_tag.py (hand straight ahead, rolled to the tag's slope).
Nothing is sent to the robot. Positions are in the arm's frame (what the camera gives + 3.5 cm in y)."""
import sys, math, json, numpy as np, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "..", "src"))
import pinocchio as pin
from g1_box_flip.kinematics import G1ArmKinematics
from g1_box_flip.attach_tag import ready_q
tz, FPS, TIP = -0.0727, 30, 0.145
kin = G1ArmKinematics(); qr = ready_q(kin, tz); L, Rr = kin.palm_poses(qr); tip_r = Rr.translation + Rr.rotation[:, 0] * TIP
def path(q, P0, Ra, P1, Rb, v=0.10):
    n = max(int(FPS * max(np.linalg.norm(P1 - P0) / v, 1.2)), 2); worst, low, qs = 0.0, 9.0, []
    for k in range(1, n + 1):
        s = 0.5 - 0.5 * math.cos(math.pi * k / n); R = Ra @ pin.exp3(s * pin.log3(Ra.T @ Rb)); tip = P0 + s * (P1 - P0)
        q, _ = kin.solve(np.array([L.translation, tip - R[:, 0] * TIP]), np.array([L.rotation, R]), q, iters=40, max_dq=3.0 / FPS)
        m = kin.palm_poses(q)[1]; worst = max(worst, float(np.linalg.norm(m.translation + m.rotation[:, 0] * TIP - tip))); qs.append(q.copy())
        if k % 5 == 0 or k == n:
            low = min(low, min((m.translation + m.rotation[:, 0] * x + m.rotation[:, 1] * y + m.rotation[:, 2] * z)[2] for x in (0.0, 0.074) for y in (-0.036, 0.036) for z in (-0.036, 0.036)) - tz)
    qs = np.array(qs); return q, worst, low, float(np.degrees(min((qs - kin.q_lo).min(), (kin.q_hi - qs).min())))
def case(x, y, h, slope):
    best = None
    for s1 in (1, -1):
        a = np.array([1.0, 0, 0]); n = np.array([0, math.sin(slope), math.cos(slope)]) * s1; R = np.c_[a, n, np.cross(a, n)]
        G = np.array([x + 0.018, y, tz + h + 0.005]); q, P, Rc, err, low, mar = qr.copy(), tip_r, Rr.rotation, 0.0, 9.0, 99.0
        for T in (G - a * 0.09, G, G - a * 0.08, G - a * 0.08 + [0, 0, 0.05]):
            q, e, l, m = path(q, P, Rc, T, R); P, Rc = T, R; err, low, mar = max(err, e), min(low, l), min(mar, m)
            if err > 0.004: break
        r = "reach" if err > 0.004 else "table" if low < 0.012 else mar
        if not isinstance(r, str): best = max(best, r) if isinstance(best, float) else r
        elif best is None or (best == "reach" and r == "table"): best = r
    return best
xs, ys = [0.28, 0.30, 0.32, 0.34, 0.36, 0.38, 0.40, 0.42], [-0.14, -0.18, -0.22, -0.26, -0.30]
out = {}
for slope in (0, 25, 50):
    for h in (0.04, 0.06, 0.08, 0.10):
        print(f"\ntag slope {slope} deg, edge {h * 100:.0f} cm above the table: joint-limit margin [deg], T = gripper touches the table, . = not reachable", flush=True)
        print("   x ahead \\ y:" + "".join(f"{y * 100:7.0f}" for y in ys), flush=True)
        for x in xs:
            row = [case(x, y, h, math.radians(slope)) for y in ys]; out[f"{slope},{h},{x}"] = row
            print(f"   {x * 100:5.0f} cm     " + "".join(f"{'      .' if r == 'reach' else '      T' if r == 'table' else f'{r:7.0f}'}" for r in row), flush=True)
json.dump(out, open(__import__("os").path.join(__import__("os").environ.get("YOLO_TAG_OUT", "."), "reach_map.json"), "w"))
