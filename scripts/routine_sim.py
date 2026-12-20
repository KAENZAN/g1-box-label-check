"""Run the real-robot label-check routine (robot/routine.py) unchanged in Isaac Sim.

The routine only sees what it would see on the robot: head-camera RGB + depth (optionally with
RealSense-like noise), joint positions, and the URDF-nominal camera extrinsics. The sim box pose is
used only to score the run: which faces were in front of the camera at each capture, and how far
the depth estimates were off.

  python scripts/routine_sim.py --boxes 4 --executor expert --depth_noise --out outputs/routine_sim
  python scripts/routine_sim.py --boxes 4 --executor auto --server tcp://127.0.0.1:5555
"""
import argparse
import os

from isaaclab.app import add_launcher_args, launch_simulation
from g1_box_flip.sim_config import CFG

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--boxes", type=int, default=4, help="boxes to run, one after another")
parser.add_argument("--executor", default="expert", choices=["expert", "vla", "auto"])
parser.add_argument("--blind", action="store_true", help="four policy shows in a row, no box estimate (routine.run_show_blind)")
parser.add_argument("--vla_prims", nargs="+", default=None,
                      choices=["rotate_ccw", "rotate_cw", "straighten", "push", "pull", "show"],
                      help="primitives the VLA runs (default: all); the others run the expert")
parser.add_argument("--server", default="tcp://127.0.0.1:5555")
parser.add_argument("--seed", type=int, default=3000)
parser.add_argument("--depth_noise", action="store_true", help="RealSense-like depth noise and holes")
parser.add_argument("--known_footprint", action="store_true",
                    help="give the routine the box footprint up front (as from the organizers' spec)")
parser.add_argument("--mass_range", type=float, nargs=2, default=CFG.randomization.box_mass)
parser.add_argument("--table_dz", type=float, default=0.0)
parser.add_argument("--cam_dy_err", type=float, default=0.0, help="error of the camera's sideways place [m]: every measured y is off by this much (the venue robot: -0.035 before correction)")
parser.add_argument("--clutter", type=int, default=0)
parser.add_argument("--place", type=float, nargs=2, default=None, metavar=("X", "Y"), help="put each box down here (+-2 cm) instead of on the spot, to test the recovery")
parser.add_argument("--record_video", action="store_true", help="record head-camera and third-person videos per box")
parser.add_argument("--mismatch_frac", type=float, default=CFG.labels.mismatch_fraction)
parser.add_argument("--ocr", action="store_true", help="read each captured face (scripts/read_label.py in the OCR venv) "
                    "and score the reads and the accept/reject decision against the ground truth ")
parser.add_argument("--ocr_python", default=os.path.join(os.path.dirname(__file__), "..", "..", "hht3", ".venv-ocr", "bin", "python"))
parser.add_argument("--mode", default="show", choices=["show", "pushpull"], help="show: one grasp per face (docs/show_face.md)")
parser.add_argument("--out", default="outputs/routine_sim")
add_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True

import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402

FPS = 30


class SimRobot:
    """robot/g1.py's interface on env 0 of a BoxSimRunner."""

    def __init__(self, R, on_step=None):
        self.R, self.on_step = R, on_step
        self.q_cmd = R.arm_q()[0].cpu().numpy()

    def arm_q(self) -> np.ndarray:
        return self.R.arm_q()[0].cpu().numpy()

    def set_arm_target(self, q):
        self.q_cmd = np.asarray(q, dtype=np.float32)
        self.R.step(self.q_cmd[None])
        if self.on_step:
            self.on_step()

    def move_to(self, q, seconds: float):
        q0, q1 = self.q_cmd.copy(), np.asarray(q, dtype=np.float32)
        n = max(1, int(seconds * FPS))
        for k in range(1, n + 1):
            s = k / n
            s = s * s * (3 - 2 * s)
            self.set_arm_target(q0 + s * (q1 - q0))


class SimCamera:
    """hires: the sim renders 1440x1080 (the 4:3 crop of the D435 1080p stream); like robot/camera.py the
    policy and the box estimator get it resized to 640x480 and `last_hires` keeps the full frame for OCR."""

    def __init__(self, R, noise: bool, rng: np.random.Generator, hires: bool = False):
        self.R, self.noise, self.rng, self.hires = R, noise, rng, hires
        self.last_hires = None

    def read(self) -> np.ndarray:
        rgb = self.R.rgb()[0].cpu().numpy().astype(np.uint8)
        if self.hires:
            import cv2

            self.last_hires = rgb
            rgb = cv2.resize(rgb, (640, 480), interpolation=cv2.INTER_AREA)
        return rgb

    def read_rgbd(self):
        rgb = self.read()
        d = self.R.depth()[0].cpu().numpy().astype(np.float32).copy()
        if self.hires:
            import cv2

            d = cv2.resize(d, (640, 480), interpolation=cv2.INTER_NEAREST)
        d[~np.isfinite(d)] = 0.0
        if self.noise:  # D435 at 0.4-0.8 m: ~1-3 mm noise growing with d^2, holes, edge dropouts
            d += self.rng.normal(0.0, 1.0, d.shape).astype(np.float32) * (0.001 + 0.003 * d * d)
            d[self.rng.random(d.shape) < 0.02] = 0.0
            gy, gx = np.gradient(d)
            d[np.hypot(gx, gy) > 0.02] = 0.0
        return rgb, d


def main():
    from g1_box_flip.sim.constants import PHYSICS_HZ

    sim_cfg = sim_utils.SimulationCfg(dt=1.0 / PHYSICS_HZ, render_interval=PHYSICS_HZ // FPS, device=args.device)
    with launch_simulation(sim_cfg, args):
        from g1_box_flip.kinematics import G1ArmKinematics
        from g1_box_flip.robot import routine as RT
        from g1_box_flip.sim import scene as S
        from g1_box_flip.sim.runner import BoxSimRunner
        from g1_box_flip.sim.yaw_expert import tilt_of, yaw_of

        torch.manual_seed(args.seed)
        from g1_box_flip.sim.text_labels import make_label_set

        labels = make_label_set(os.path.join(os.path.abspath(args.out), "labels"), S.BOX_SIZES, seed=args.seed,
                                mismatch_frac=args.mismatch_frac)
        R = BoxSimRunner(sim_cfg, 1, fps=FPS, seed=args.seed, dyn_randomize=True, mass_range=tuple(args.mass_range),
                         hand_friction=1.0, table_dz=args.table_dz, lateral=0.03, depth=True,
                         label_seed=args.seed, clutter=args.clutter,
                         overview=args.record_video, text_labels=labels, hires_head=True)
        if args.record_video:
            R.set_overview_view([1.05, 0.80, 1.30], [0.30, 0.0, 0.84])
        rng = np.random.default_rng(args.seed)
        kin = G1ArmKinematics()
        K = np.array(S.HEAD_CAM_K, dtype=np.float64).reshape(3, 3)
        T_nom = RT.head_cam_T_nominal()
        T_nom = np.array(T_nom, dtype=np.float64); T_nom[1, 3] += args.cam_dy_err  # a camera that reads every y off by this much
        client = None
        if args.executor != "expert":
            from g1_box_flip.policy_io import PolicyClient

            client = PolicyClient(args.server, timeout_ms=120000)
        summary = []
        for b in range(args.boxes):
            R.place_show = args.mode == "show"  # start where the shows keep the box (primitives.show.home)
            if args.place:
                R.place_xy = tuple(args.place)
            spec, q_cmd = R.reset("straighten")
            writers = []
            if args.record_video:
                import omni.usd
                from pxr import UsdGeom

                from g1_box_flip.video import VideoWriter

                stage = omni.usd.get_context().get_stage()
                for i in range(S.NUM_BOX_VARIANTS):  # hide the parked variants behind the robot
                    img = UsdGeom.Imageable(stage.GetPrimAtPath(f"/World/envs/env_0/Box{i}"))
                    img.MakeVisible() if i == int(spec.var[0]) else img.MakeInvisible()
                os.makedirs(os.path.join(args.out, f"box{b:02d}"), exist_ok=True)
                writers = [VideoWriter(os.path.join(args.out, f"box{b:02d}", "head.mp4"), S.HEAD_CAM_W, S.HEAD_CAM_H, FPS),
                           VideoWriter(os.path.join(args.out, f"box{b:02d}", "overview.mp4"), S.OVERVIEW_W, S.OVERVIEW_H, FPS)]

            n_frames = [0]

            def frame_count():
                return n_frames[0]

            hist, hold_gt = [], [None]

            def on_step():
                n_frames[0] += 1
                p_ = R.box_pose()[0]
                hist.append((p_[:3].cpu().numpy(), float(yaw_of(p_[None, 3:7])[0]), float(torch.rad2deg(tilt_of(p_[None, 3:7]))[0])))
                if writers:
                    head = R.rgb()[0].cpu().numpy()
                    if labels is not None:
                        import cv2

                        head = cv2.resize(head, (S.HEAD_CAM_W, S.HEAD_CAM_H), interpolation=cv2.INTER_AREA)
                    writers[0].write(head)
                    writers[1].write(R.overview_rgb()[0].cpu().numpy())

            robot, cam = SimRobot(R, on_step), SimCamera(R, args.depth_noise, rng, hires=True)
            # the first box gets 3 s: right after start the renderer is still streaming the label textures
            # in and the first face images come out blurred (QR read on 1-2 of 5 faces vs 4-5 later)
            for _ in range(90 if b == 0 else 10):
                robot.set_arm_target(q_cmd[0])
            table_z = float(R.table_z_b[0])
            size = spec.size[0].cpu().numpy()
            out = os.path.join(args.out, f"box{b:02d}")
            rt = RT.LabelCheckRoutine(robot, cam, kin, table_z, T_nom, K, args.executor, client=client, out_dir=out, vla_prims=args.vla_prims,
                                    confirm=False, footprint=size[:2] if args.known_footprint else None,
                                    ocr_cmd=(f"{os.path.abspath(args.ocr_python)} "
                                             f"{os.path.join(os.path.dirname(os.path.abspath(__file__)), 'read_label.py')}")
                                    if args.ocr else None)
            rt.blind = args.blind
            truth = {"captures": [], "est_err": []}

            def gt():
                p = R.box_pose()[0]
                return p[:3].cpu().numpy(), float(yaw_of(p[None, 3:7])[0])

            est_orig, cap_orig = rt.estimate, rt.capture

            def estimate(tag):
                est, rgb = est_orig(tag)
                c, yaw = gt()
                if est.ok:
                    dyaw = (est.yaw - yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
                    truth["est_err"].append({"tag": tag, "dxy_cm": float(np.hypot(*(est.center[:2] - c[:2])) * 100),
                                             "dyaw_deg": math.degrees(dyaw), "reason": est.reason})
                return est, rgb

            def capture(name, rgb, est=None, **kw):
                c, yaw = gt()
                tilt = 0.0
                if kw.get("quad") is not None and hold_gt[0] is not None:  # a show: the box as it was at the read
                    c, yaw, tilt = hold_gt[0]
                j = int(round((math.pi - yaw) / (math.pi / 2))) % 4  # box face (+x,+y,-x,-y) facing the robot
                align = math.degrees((yaw + j * math.pi / 2 - math.pi + math.pi) % (2 * math.pi) - math.pi)
                k_near = [0, 1, 0, 1][j]
                near_x = c[0] - size[k_near] / 2
                face_name = ["px", "py", "nx", "ny"][j]
                truth["captures"].append({"name": name, "face": j, "face_name": face_name, "align_deg": align,
                                          "near_face_x": float(near_x), "frame": frame_count(), "tilt_deg": tilt})
                out = cap_orig(name, rgb, est, **kw)
                if labels is not None and "reads" in out:  # score the read of the face toward the camera
                    gtf = labels["boxes"][int(spec.var[0])]["faces"].get(face_name)  # None: no label on this face
                    rd = out["reads"].get("near") or out["reads"].get("full") or {}
                    if gtf is None:
                        truth["captures"][-1].update({"labelled": False, "phantom": bool(rd.get("has_label"))})
                    else:
                        truth["captures"][-1].update({
                            "labelled": True,
                            "part_ok": part_key(rd.get("part_no")) == part_key(gtf["part_no"]),
                            "name_ok": match_name(rd.get("name"), CATALOG) == gtf["name"],
                            "qty_ok": rd.get("quantity") == gtf["quantity"],
                            "read": {k: rd.get(k) for k in ("name", "part_no", "quantity")},
                            "truth": {k: gtf[k] for k in ("name", "part_no", "quantity")}})
                return out

            do_orig = rt.do

            def do(prim, est, check):
                truth.setdefault("steps", []).append({"primitive": prim, "frame": frame_count()})
                return do_orig(prim, est, check)

            show_orig = rt.run_show

            def run_show(est, turn_in, turn_out, read=True):
                from g1_box_flip.sim.show_expert import HOLD, ShowTimeline

                f0, b_ = len(hist), ShowTimeline().bounds()
                truth.setdefault("steps", []).append({"primitive": "show" if read else "turn", "frame": frame_count()})
                out_ = show_orig(est, turn_in, turn_out, read)
                k = f0 + int((b_[HOLD] + b_[HOLD + 1]) / 2 * FPS)
                hold_gt[0] = hist[min(k, len(hist) - 1)] if read else None
                return out_

            show_vla_orig = rt.run_show_vla

            def run_show_vla(est, last):
                f0 = len(hist)
                truth.setdefault("steps", []).append({"primitive": "show-vla", "frame": frame_count()})
                out_ = show_vla_orig(est, last)
                k = rt.last_show.get("read_step")
                hold_gt[0] = None if k is None else hist[min(f0 + k, len(hist) - 1)]
                truth.setdefault("vla_shows", []).append({**rt.last_show, "frames": len(hist) - f0,
                                                           "yaw_at_pauses_deg": [math.degrees(hist[min(f0 + j, len(hist) - 1)][1]) for j in rt.last_show["pauses"]]})
                return out_

            rt.estimate, rt.capture, rt.do, rt.run_show, rt.run_show_vla = estimate, capture, do, run_show, run_show_vla
            t0 = time.time()
            try:
                rt.run(args.mode)
                err = None
            except Exception as e:  # noqa: BLE001 - score what happened so far
                err = repr(e)
                print(f"box {b}: routine stopped: {err}", flush=True)
            for w in writers:
                w.close()
            sides = [c for c in truth["captures"] if c["name"].startswith("side")]
            if args.mode == "show":
                flat = float(getattr(CFG.primitives.show, "tilt_deg", 34.0)) == 0  # fingertip pinch: read flat at the reading spot
                seen = {c["face"] for c in sides if (flat or c.get("tilt_deg", 0) > 12) and abs(c["align_deg"]) < 15}
            else:
                seen = {c["face"] for c in sides if c["near_face_x"] > S_VIEW_MIN and abs(c["align_deg"]) < 15}
            check = None
            if labels is not None:
                gtb = labels["boxes"][int(spec.var[0])]
                dec = getattr(rt, "decision", None)
                want = "accept" if gtb["consistent"] else "reject"
                reads = [c for c in truth["captures"] if c.get("labelled")]
                right = bool(dec and dec["decision"] == want and
                             (want == "reject" or (dec.get("tag") or {}).get("id") == gtb["tag"]["id"]))
                check = {"truth": want, "mismatch_face": gtb["mismatch_face"], "decision": dec,
                         "mismatch_kind": gtb.get("mismatch_kind"), "labels": gtb["labels"], "correct": right,
                         "part_read": sum(c["part_ok"] for c in reads), "names_read": sum(c["name_ok"] for c in reads),
                         "qty_read": sum(c["qty_ok"] for c in reads), "captures": len(reads),
                         "phantoms": sum(bool(c.get("phantom")) for c in truth["captures"])}
                kind = f" ({gtb['mismatch_face']}, {gtb.get('mismatch_kind')})" if gtb["mismatch_face"] else ""
                tag = f", tag {dec['tag']['id']}" if dec and dec.get("tag") else ""
                print(f"CHECK box {b}: {gtb['labels']} label(s), truth {want}{kind}, decision {dec['decision'] if dec else None}"
                      f"{tag}, correct {right}, 品番 {check['part_read']}/{len(reads)}, 品名 {check['names_read']}/{len(reads)}, "
                      f"数量 {check['qty_read']}/{len(reads)}; {dec['why'] if dec else ''}", flush=True)
            res = {"box": b, "size": size.tolist(), "faces_seen": len(seen), "all_faces": len(seen) == 4 and err is None,
                   "check": check,
                   "error": err, "seconds_wall": time.time() - t0, "captures": truth["captures"],
                   "est_err": truth["est_err"], "log": rt.log, "steps": truth.get("steps", []), "frames": n_frames[0]}
            summary.append(res)
            print(f"BOX {b}: side faces seen {len(seen)}/4  all four: {res['all_faces']}  "
                  f"est err xy med {np.median([e['dxy_cm'] for e in truth['est_err']] or [0]):.2f} cm  "
                  f"yaw med {np.median([abs(e['dyaw_deg']) for e in truth['est_err']] or [0]):.2f} deg", flush=True)
            os.makedirs(args.out, exist_ok=True)
            with open(os.path.join(args.out, "summary.json"), "w") as f:
                json.dump(summary, f, indent=1, default=float)
        n_ok = sum(r["all_faces"] for r in summary)
        fallbacks = sum(1 for r in summary for e in r["log"] if e.get("executor") == "expert-fallback")
        print(f"ROUTINE {args.executor}: {n_ok}/{len(summary)} boxes with all four side faces seen; expert fallbacks {fallbacks}",
              flush=True)
        if labels is not None and args.ocr:
            n_right = sum(bool(r["check"] and r["check"]["correct"]) for r in summary)
            print(f"LABEL CHECK: {n_right}/{len(summary)} boxes judged right (accept + right tag, or reject)", flush=True)


from g1_box_flip.sim.constants import VIEW_NEAR_FACE  # noqa: E402
from g1_box_flip.perception.label_check import load_catalog, match_name, part_key  # noqa: E402
from g1_box_flip.robot.routine import DEFAULT_CATALOG  # noqa: E402

CATALOG = load_catalog(DEFAULT_CATALOG)

# near face beyond this x [m] counts as seen: the view zone's near end - 1 cm (the face is fully in
# the head camera from ~0.26 m; docs/design.md, Hands)
S_VIEW_MIN = VIEW_NEAR_FACE[0] - 0.01

if __name__ == "__main__":
    main()
