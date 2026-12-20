"""Play a plan of scripts/stick_tag/stick_plan.py on the simulated G1 in Isaac Sim and film it.

  source scripts/isaac_env.sh
  python scripts/stick_tag/stick_plan.py --all --out outputs/stick_tag
  python scripts/stick_tag/stick_sim.py --plan outputs/stick_tag --tag 3 --out outputs/stick_tag/sim3

The scene is the real one as the robot's own camera sees it: the head camera is placed from the robot's calibration
(G1_CALIB), the table edge and the box are where the real pictures put them (layout.json), the table is dark grey.
The robot's arms are simulated (PhysX, the box task's gains) and follow the plan. The stick, its plate and the tags
are PICTURES that are moved by rule: the stick follows the right hand while the plan says it is held, a tag follows
the stick from the end of `touch` to the start of `peel` and then stays where it is. Nothing here tests whether
the gripper holds the stick, the tag sticks or comes off. It shows the motion, the room around it and the camera's view.

Writes overview/*.jpg and head/*.jpg (every 2nd control step, 15 per second), still_<segment>.jpg, and tracking.json
(how far the simulated hand was from the planned one).
"""
import argparse
import json
import os
import sys

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--plan", default="outputs/stick_tag")
parser.add_argument("--tag", type=int, default=1)
parser.add_argument("--out", default=None)
parser.add_argument("--view", type=float, nargs=6, default=(1.30, -1.00, 1.30, 0.40, -0.18, 0.72), help="overview camera: eye, target (env frame)")
add_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
args.out = args.out or os.path.join(args.plan, f"sim{args.tag}")

import numpy as np  # noqa: E402
import yaml  # noqa: E402

LAY = json.load(open(os.path.join(args.plan, "layout.json")))
_cfg_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "configs", "sim.yaml")
_pz = float(yaml.safe_load(open(_cfg_file))["robot"]["pelvis_height"])
os.environ["G1_SIM_SET"] = ",".join(filter(None, [os.environ.get("G1_SIM_SET", ""), "labels.tags=false", f"table.top_height={_pz + LAY['table_z']:.4f}", f"table.front_x={LAY['front_x']}"]))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real_cam  # noqa: E402

CAM_K, CAM_T, _ = real_cam.load()

import math  # noqa: E402

import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def main():
    from PIL import Image

    from g1_box_flip.kinematics import G1ArmKinematics
    from g1_box_flip.sim import text_labels as TL
    from g1_box_flip.sim.constants import PHYSICS_HZ

    for d in ("overview", "head"):
        os.makedirs(os.path.join(args.out, d), exist_ok=True)
    P = np.load(os.path.join(args.plan, f"plan_tag{args.tag}.npz"), allow_pickle=True)
    Q, MM, HOLD, SEG, NAMES = P["q"], P["mm"], P["holding"], P["seg"], [str(n) for n in P["names"]]
    tz, LEN, RAD, TIP, BACK = LAY["table_z"], LAY["stick"][0], LAY["stick"][1] / 2, LAY["tip"], LAY["back"]
    cards = TL.make_tags(os.path.join(args.out, "cards"), seed=3)
    kin = G1ArmKinematics()
    sim_cfg = sim_utils.SimulationCfg(dt=1.0 / PHYSICS_HZ, render_interval=PHYSICS_HZ // 30, device=args.device)
    with launch_simulation(sim_cfg, args):
        from pxr import Gf, UsdGeom

        from isaaclab.sim.utils import get_current_stage

        from g1_box_flip.sim import scene as S
        from g1_box_flip.sim.runner import BoxSimRunner

        real_cam.patch_scene(S, sim_utils, CAM_K)
        R = BoxSimRunner(sim_cfg, 1, seed=0, randomize=False, overview=True, lateral=0.0)
        R.table_dx, R.table_dx_range = 0.0, (0.0, 0.0)
        spec, q_ready = R.reset("push")
        PZ = float(S.PELVIS_Z)
        org = R.origins[0].cpu().numpy()
        stage = get_current_stage()
        print("head camera placed from the calibration, difference", real_cam.place_camera(R, CAM_T), flush=True)
        real_cam.dress_table(stage)

        def w(p):
            return np.array([p[0] + org[0], p[1] + org[1], p[2] + org[2] + PZ], dtype=float)

        b = R.boxes[int(R.var[0])]
        pose = b.data.root_pose_w.torch.clone()
        pose[0, :3] = torch.tensor(w((LAY["box"][0], LAY["box"][1], tz + float(R.sizes_all[R.var[0], 2]) / 2)), device=R.dev, dtype=torch.float32)
        pose[0, 3:] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=R.dev)
        b.write_root_pose_to_sim_index(root_pose=pose)
        b.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=R.dev))

        def place(path, pos, Rm):
            """Move a picture prim: position (pelvis frame) and rotation matrix."""
            xf = UsdGeom.Xformable(stage.GetPrimAtPath(path))
            xf.ClearXformOpOrder()
            p = w(pos)
            m = Gf.Matrix4d(*[float(v) for v in (*Rm[:, 0], 0, *Rm[:, 1], 0, *Rm[:, 2], 0, *p, 1)])
            xf.AddTransformOp().Set(m)

        def solid(path, cfg, pos=(0, 0, 0)):
            cfg.func(path, cfg, translation=tuple(map(float, pos)))

        mat = lambda c, r=0.6: sim_utils.PreviewSurfaceCfg(diffuse_color=c, roughness=r)  # noqa: E731
        # the stick: its origin at the band, local y = its axis toward the sticky end
        D, AL = LAY["band"], math.radians(LAY["alpha"]); FRONT = LAY["front"]; REAR = LEN - FRONT
        S_HAND = np.array([math.cos(AL), 0, -math.sin(AL)])
        sim_utils.create_prim("/World/Stick", "Xform")
        solid("/World/Stick/wood", sim_utils.CylinderCfg(radius=RAD, height=LEN, axis="Y", visual_material=mat((0.72, 0.52, 0.28))), pos=(0, (FRONT - REAR) / 2, 0))
        solid("/World/Stick/band", sim_utils.CylinderCfg(radius=RAD + 0.0012, height=0.02, axis="Y", visual_material=mat((0.02, 0.02, 0.02))))
        solid("/World/Stick/sticky", sim_utils.CylinderCfg(radius=RAD + 0.0010, height=LAY["sticky"], axis="Y", visual_material=mat((0.85, 0.85, 0.2), 0.2)), pos=(0, FRONT - LAY["sticky"] / 2, 0))
        raz = math.radians(LAY["rest_az"])
        rest = np.array([*LAY["plate"], tz + LAY["rest_h"]])
        R_rest = rz(raz - math.pi / 2)
        # two low supports under the stick
        sim_utils.create_prim("/World/Plate", "Xform")
        a0 = np.array([math.cos(raz), math.sin(raz), 0.0]); mid = rest + a0 * (FRONT - REAR) / 2; rim = LAY["rest_h"] - RAD
        for k, u in enumerate((-0.095, 0.095)):
            c = mid + a0 * u
            solid(f"/World/Plate/rim{k}", sim_utils.CuboidCfg(size=(0.03, 0.03, rim), visual_material=mat((0.96, 0.96, 0.95))), pos=w((c[0], c[1], tz + rim / 2)))
        # the tags: flat, text upright for the robot
        Quad = TL._spawner_classes()
        sim_utils.create_prim("/World/Tags", "Xform")
        tag_pose = {}
        for t in LAY["tags"]:
            card = cards[(t["k"] - 1) % len(cards)]
            hw, hd = t["w"] / 2, t["d"] / 2
            # local frame: x ahead, y left; the picture's right = -y (the robot's right), its top = +x
            bl, br, tr, tl = (-hd, hw, 0), (-hd, -hw, 0), (hd, -hw, 0), (hd, hw, 0)
            sim_utils.create_prim(f"/World/Tags/tag{t['k']}", "Xform")
            for nm, cs, dz in (("front", (bl, br, tr, tl), 0.0), ("back", (tl, tr, br, bl), -0.0008)):
                qd = Quad(corners=[[c[0], c[1], c[2] + dz] for c in cs], texture=os.path.abspath(card["png"]))
                qd.func(f"/World/Tags/tag{t['k']}/{nm}", qd)
            tag_pose[t["k"]] = (np.array(t["centre"]) + [0, 0, 0.0012], rz(math.radians(t["yaw"])))
            place(f"/World/Tags/tag{t['k']}", *tag_pose[t["k"]])

        names = list(R.robot.joint_names)
        grip_ids = [i for i, n in enumerate(names) if "hand" in n.lower() and n.lower().startswith("right")]
        lim = R.robot.data.joint_pos_limits.torch[0, grip_ids].cpu().numpy() if grip_ids else None
        print("gripper joints:", [names[i] for i in grip_ids], "limits", None if lim is None else lim.round(4).tolist(), flush=True)

        def stick_pose(q14):
            m = kin.palm_poses(q14)[1]
            Rh = m.rotation
            g = m.translation + Rh[:, 0] * (TIP - BACK)
            a = Rh @ S_HAND
            x = Rh[:, 1]
            return g, np.c_[x, a, np.cross(x, a)]

        def img(x):
            x = x.torch if hasattr(x, "torch") else x
            return x[0].cpu().numpy().astype(np.uint8)

        R.set_overview_view(list(args.view[:3]), list(args.view[3:]))
        place("/World/Stick", rest, R_rest)
        for _ in range(20):
            R.step(q_ready)
        i_touch_end = max(i for i in range(len(SEG)) if NAMES[SEG[i]] == "touch")
        i_peel = min(i for i in range(len(SEG)) if NAMES[SEG[i]] == "peel")
        rel, err, stills = None, [], {}
        want = ("to_stick", "lift_stick", "touch", "lift_tag", "over_box", "lay", "hold", "peel", "put_back", "back")
        for i in range(len(Q)):
            if grip_ids:
                half = float(MM[i]) / 2000.0   # metres per finger
                for j, gi in enumerate(grip_ids):
                    lo, hi = lim[j]
                    R.q_all[0, gi] = float(np.clip(half if hi > abs(lo) else -half, lo, hi))
            R.step(Q[i])
            qa = R.arm_q()[0].cpu().numpy().astype(np.float64)
            mp, ma = kin.palm_poses(Q[i])[1], kin.palm_poses(qa)[1]
            err.append(float(np.linalg.norm(mp.translation + mp.rotation[:, 0] * TIP - ma.translation - ma.rotation[:, 0] * TIP)))
            if HOLD[i]:
                g, Rs = stick_pose(qa)
                place("/World/Stick", g, Rs)
            elif i > 0 and HOLD[i - 1]:
                place("/World/Stick", rest, R_rest)
            if i_touch_end < i < i_peel:
                if rel is None:   # the tag as the stick meets it: it keeps this place relative to the stick
                    tp, tR = tag_pose[args.tag]
                    rel = (Rs.T @ (tp - g), Rs.T @ tR)
                tag_pose[args.tag] = (g + Rs @ rel[0], Rs @ rel[1])
                place(f"/World/Tags/tag{args.tag}", *tag_pose[args.tag])
            last = i == len(Q) - 1 or SEG[i + 1] != SEG[i]
            if i % 2 == 0 or last:
                R.sim.render()
                ov, hd = img(R.overview_rgb()), img(R.rgb())
                if i % 2 == 0:
                    Image.fromarray(ov).save(os.path.join(args.out, "overview", f"{i // 2:04d}.jpg"), quality=88)
                    Image.fromarray(hd).save(os.path.join(args.out, "head", f"{i // 2:04d}.jpg"), quality=88)
                if last and NAMES[SEG[i]] in want:
                    Image.fromarray(np.hstack([ov, hd])).save(os.path.join(args.out, f"still_{len(stills):02d}_{NAMES[SEG[i]]}.jpg"), quality=90)
                    stills[NAMES[SEG[i]]] = i
        e = np.array(err)
        per = {NAMES[k]: round(float(e[SEG == k].max()) * 1000, 1) for k in range(len(NAMES))}
        tp = tag_pose[args.tag][0]
        print(f"tag {args.tag}: simulated fingertip within {e.max() * 1000:.1f} mm of the plan (worst), {np.median(e) * 1000:.1f} mm (median)", flush=True)
        print(f"tag ends at ({tp[0] * 100:.1f}, {tp[1] * 100:+.1f}) cm, {100 * (tp[2] - tz):.1f} cm above the table; box centre ({LAY['box'][0] * 100:.1f}, {LAY['box'][1] * 100:+.1f}) cm", flush=True)
        json.dump(dict(worst_mm=float(e.max() * 1000), median_mm=float(np.median(e) * 1000), per_segment_mm=per, tag_end=tp.tolist()), open(os.path.join(args.out, "tracking.json"), "w"), indent=1)
        print("wrote", os.path.abspath(args.out), flush=True)


if __name__ == "__main__":
    main()
