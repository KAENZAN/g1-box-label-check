"""Export the robot's collision geometry from the sim USD for the off-line self-collision check
(src/g1_box_flip/collision.py): per body, the collision-mesh vertices in the body frame (PhysX uses
their convex hulls), the pose of the bodies that do not move with the arms (legs, pelvis, waist, torso)
in the pelvis frame, and the Dex1 links' pose on the wrist (fingers held closed).

  python scripts/export_collision_geom.py            # -> assets/collision/g1_dex1_<side>.npz, per robot.hand_side
"""
import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--out", default=None)
add_launcher_args(parser)
args = parser.parse_args()

import numpy as np  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg  # noqa: E402
from isaaclab.scene import InteractiveSceneCfg  # noqa: E402
from isaaclab.utils import configclass, instantiate  # noqa: E402


def _t(x):
    return (x.torch if hasattr(x, "torch") else x).cpu().numpy()


def main():
    sim_cfg = sim_utils.SimulationCfg(dt=0.005, device=args.device)
    with launch_simulation(sim_cfg, args):
        import omni.usd
        from pxr import Usd, UsdGeom, Gf

        from g1_box_flip.kinematics import ARM_JOINTS, quat_xyzw_to_mat
        from g1_box_flip.sim.assets import robot_cfg
        from g1_box_flip.sim_config import CFG

        @configclass
        class SceneCfg(InteractiveSceneCfg):
            ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
            robot = robot_cfg(pelvis_height=float(CFG.robot.pelvis_height))

        sim = sim_utils.SimulationContext(sim_cfg)
        scene = instantiate(SceneCfg(num_envs=1, env_spacing=2.0))
        sim.reset()
        rob = scene["robot"]
        bodies, joints = list(rob.body_names), list(rob.joint_names)
        stage = omni.usd.get_context().get_stage()
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        root = "/World/envs/env_0/Robot"

        def mat(prim):
            m = cache.GetLocalToWorldTransform(prim)
            return np.array([[m[j][i] for j in range(4)] for i in range(4)])  # Gf is row-vector: transpose

        verts, tris = {}, {}
        for b in bodies:
            bp = stage.GetPrimAtPath(f"{root}/{b}")
            if not bp.IsValid():
                continue
            Tb_inv = np.linalg.inv(mat(bp))
            pts, faces, off = [], [], 0
            col = bp.GetChild("collisions")
            if not col.IsValid():
                continue
            for p in Usd.PrimRange(col, Usd.TraverseInstanceProxies()):
                T = Tb_inv @ mat(p)
                f = None
                if p.IsA(UsdGeom.Mesh):
                    m_ = UsdGeom.Mesh(p)
                    v = np.array(m_.GetPointsAttr().Get(), dtype=np.float64)
                    cnt, idx = np.array(m_.GetFaceVertexCountsAttr().Get()), np.array(m_.GetFaceVertexIndicesAttr().Get())
                    f, k = [], 0
                    for c in cnt:  # fan triangulation
                        for j in range(1, c - 1):
                            f.append((idx[k], idx[k + j], idx[k + j + 1]))
                        k += c
                    f = np.array(f, dtype=np.int64)
                elif p.IsA(UsdGeom.Cylinder) or p.IsA(UsdGeom.Capsule):
                    g = UsdGeom.Cylinder(p) if p.IsA(UsdGeom.Cylinder) else UsdGeom.Capsule(p)
                    r, h, ax = g.GetRadiusAttr().Get(), g.GetHeightAttr().Get(), g.GetAxisAttr().Get()
                    a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
                    ring = np.stack([r * np.cos(a), r * np.sin(a)], -1)
                    v = []
                    for z in (-h / 2 - (r if p.IsA(UsdGeom.Capsule) else 0), h / 2 + (r if p.IsA(UsdGeom.Capsule) else 0)):
                        for c in ring:
                            v.append({"X": (z, c[0], c[1]), "Y": (c[0], z, c[1]), "Z": (c[0], c[1], z)}[ax])
                    v = np.array(v)
                elif p.IsA(UsdGeom.Sphere):
                    r = UsdGeom.Sphere(p).GetRadiusAttr().Get()
                    v = np.array([[sx * r, sy * r, sz * r] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * 0.8
                elif p.IsA(UsdGeom.Cube):
                    s = UsdGeom.Cube(p).GetSizeAttr().Get() / 2
                    v = np.array([[sx * s, sy * s, sz * s] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
                else:
                    continue
                if len(v):
                    pts.append(v @ T[:3, :3].T + T[:3, 3])
                    if f is None:  # a primitive: its convex hull
                        from scipy.spatial import ConvexHull
                        f = ConvexHull(v).simplices
                    faces.append(f + off)
                    off += len(v)
            if pts:
                v = np.concatenate(pts)
                f = np.concatenate(faces)
                vu, inv = np.unique(np.round(v, 6), axis=0, return_inverse=True)  # STL: 3 vertices per triangle
                verts[b], tris[b] = vu, inv.reshape(-1)[f]
        # hold the default joint positions; then read the body poses in the pelvis frame
        q = _t(rob.data.default_joint_pos).copy()
        for _ in range(100):
            rob.set_joint_position_target_index(target=rob.data.default_joint_pos.torch if hasattr(rob.data.default_joint_pos, "torch") else rob.data.default_joint_pos)
            scene.write_data_to_sim(); sim.step(); scene.update(sim.get_physics_dt())
        pos, quat = _t(rob.data.body_pos_w)[0], _t(rob.data.body_quat_w)[0]
        T = {}
        for i, b in enumerate(bodies):
            M = np.eye(4); M[:3, :3] = quat_xyzw_to_mat(quat[i].astype(np.float64)); M[:3, 3] = pos[i]
            T[b] = M
        Tp_inv = np.linalg.inv(T["pelvis"])
        arm_q = np.array([_t(rob.data.joint_pos)[0][joints.index(j)] for j in ARM_JOINTS])
        out = {"bodies": np.array(list(verts)), "arm_q": arm_q}
        for b, v in verts.items():
            out[f"v/{b}"] = v.astype(np.float32)
            out[f"f/{b}"] = tris[b].astype(np.int32)
            out[f"T/{b}"] = Tp_inv @ T[b]  # pelvis frame, at the default pose (arms at arm_q)
        side = CFG.robot.hand_side
        path = args.out or f"assets/collision/g1_dex1_{side}.npz"
        np.savez_compressed(path, **out)
        print("EXPORTED", path, len(verts), "bodies:", " ".join(f"{b}({len(v)})" for b, v in verts.items()), flush=True)


main()
