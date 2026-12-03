"""Dynamic MjSpec scene builder and RGB-D/Segmentation renderer for Lab 04 (FFW-SG2)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from lab01_ai_worker.controllers import ARM_L_JOINTS, ARM_R_JOINTS, POSTURE_L, POSTURE_R
from lab01_ai_worker.scene import FFW_SCENE_PATH

from .config import PerceptionPerturbation
from .perturbations import DEFAULT_PLACE_XY, TABLE_TOP_Z

HEAD_CAM_NAME = "head_rgbd"
CAM_WIDTH = 160
CAM_HEIGHT = 120
CAM_FOVY_DEG = 58.0

BOX_HALF_X = 0.085
BOX_HALF_Y = 0.125
BOX_HALF_Z = 0.070
NOMINAL_BOX_POS = (0.41, -0.04, TABLE_TOP_Z + BOX_HALF_Z)


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole RGB-D camera intrinsics."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int


@dataclass(frozen=True)
class RgbdCapture:
    """Rendered RGB-D frame, sensor intrinsics/extrinsics, and offline GT mask."""

    rgb: np.ndarray
    depth_m: np.ndarray
    gt_mask: np.ndarray
    intrinsics: CameraIntrinsics
    cam_pos: np.ndarray
    cam_xmat: np.ndarray


def _quat_from_yaw(yaw_rad: float) -> list[float]:
    return [math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)]


def _compute_camera_quat(cam_world_pos: np.ndarray, target_world_pos: np.ndarray) -> list[float]:
    """Compute MuJoCo camera quaternion wxyz (+X right, +Y up, -Z forward)."""
    fwd = target_world_pos - cam_world_pos
    fwd = fwd / float(np.linalg.norm(fwd))
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    right = right / float(np.linalg.norm(right))
    up = np.cross(right, fwd)
    up = up / float(np.linalg.norm(up))
    rmat = np.column_stack([right, up, -fwd]).reshape(9)
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, rmat)
    return [float(q) for q in quat]


def build_perception_model(
    sample: PerceptionPerturbation | None = None,
    ffw_scene_path: Path = FFW_SCENE_PATH,
) -> mujoco.MjModel:
    """Compose official ROBOTIS FFW-SG2 with head RGB-D sensor, rotated tote, target zone, and clutter."""
    if not ffw_scene_path.exists():
        raise FileNotFoundError(
            f"Official ROBOTIS FFW-SG2 MJCF not found at {ffw_scene_path}. "
            "Run `uv run python scripts/fetch_robotis_assets.py` first."
        )

    spec = mujoco.MjSpec.from_file(str(ffw_scene_path))
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 5.0
    spec.option.noslip_iterations = 3
    spec.visual.global_.offwidth = 960
    spec.visual.global_.offheight = 720

    # Lock mobile base during tabletop pick-and-place
    base_body = spec.body("base_link")
    for jnt in list(base_body.joints):
        if jnt.type == mujoco.mjtJoint.mjJNT_FREE:
            spec.delete(jnt)
    base_body.pos = [0.0, 0.0, 0.15]

    # Attach calibrated bimanual friction pads & palm TCP sites
    for side, y_sign in (("l", 1.0), ("r", -1.0)):
        wrist = spec.body(f"arm_{side}_link7")
        pad = wrist.add_geom()
        pad.name = f"bimanual_pad_{side}"
        pad.type = mujoco.mjtGeom.mjGEOM_BOX
        pad.pos = [0.0, -0.015 * y_sign, -0.105]
        pad.size = [0.050, 0.012, 0.042]
        pad.mass = 0.12
        pad.rgba = [0.95, 0.52, 0.10, 1.0]
        pad.condim = 4
        pad.friction = [1.45, 0.03, 0.008]
        pad.solref = [0.010, 1.0]
        pad.solimp = [0.92, 0.98, 0.001, 0.5, 2.0]

        tcp = wrist.add_site()
        tcp.name = f"palm_tcp_{side}"
        tcp.pos = [0.0, -0.027 * y_sign, -0.105]
        tcp.size = [0.008, 0.008, 0.008]
        tcp.rgba = [0.1, 0.95, 0.3, 0.8]

    # Attach head RGB-D sensor on official head_link2 body
    head_body = spec.body("head_link2")
    head_cam = head_body.add_camera()
    head_cam.name = HEAD_CAM_NAME
    head_cam.pos = [0.08, 0.0, 0.02]
    head_cam.quat = _compute_camera_quat(
        np.array([0.172, 0.0, 1.753], dtype=np.float64),
        np.array([0.45, 0.02, 0.86], dtype=np.float64),
    )
    head_cam.fovy = CAM_FOVY_DEG

    # Industrial workbench
    wb = spec.worldbody.add_body()
    wb.name = "workbench"
    wb.pos = [0.48, 0.0, 0.0]

    top = wb.add_geom()
    top.name = "workbench_top"
    top.type = mujoco.mjtGeom.mjGEOM_BOX
    top.pos = [0.0, 0.0, TABLE_TOP_Z - 0.02]
    top.size = [0.28, 0.48, 0.02]
    top.rgba = list(sample.table_rgba) if sample is not None else [0.26, 0.29, 0.34, 1.0]
    top.friction = [0.80, 0.02, 0.005]

    for lx in (-0.22, 0.22):
        for ly in (-0.42, 0.42):
            leg = wb.add_geom()
            leg.name = f"workbench_leg_{lx:+.2f}_{ly:+.2f}"
            leg.type = mujoco.mjtGeom.mjGEOM_BOX
            leg.pos = [lx, ly, (TABLE_TOP_Z - 0.04) * 0.5]
            leg.size = [0.025, 0.025, (TABLE_TOP_Z - 0.04) * 0.5]
            leg.rgba = [0.18, 0.20, 0.24, 1.0]

    # Target placement zone mat (visual only)
    px, py = sample.target_place_xy if sample is not None else DEFAULT_PLACE_XY
    zone = wb.add_geom()
    zone.name = "place_zone_mat"
    zone.type = mujoco.mjtGeom.mjGEOM_BOX
    zone.pos = [px - 0.48, py, TABLE_TOP_Z + 0.0015]
    zone.size = [BOX_HALF_X + 0.025, BOX_HALF_Y + 0.025, 0.0015]
    zone.contype = 0
    zone.conaffinity = 0
    zone.rgba = [0.16, 0.68, 0.34, 0.55]

    # Free-body industrial tote box with SE(3) initial pose & yaw
    dx, dy = sample.box_pos_offset_m if sample is not None else (0.0, 0.0)
    yaw = sample.box_yaw_rad if sample is not None else 0.0
    box_rgba = list(sample.box_rgba) if sample is not None else [0.16, 0.52, 0.80, 1.0]

    tote = spec.worldbody.add_body()
    tote.name = "tote_box"
    tote.pos = [NOMINAL_BOX_POS[0] + dx, NOMINAL_BOX_POS[1] + dy, NOMINAL_BOX_POS[2]]
    tote.quat = _quat_from_yaw(yaw)
    j_free = tote.add_freejoint()
    j_free.name = "tote_freejoint"

    shell = tote.add_geom()
    shell.name = "tote_shell"
    shell.type = mujoco.mjtGeom.mjGEOM_BOX
    shell.size = [BOX_HALF_X, BOX_HALF_Y, BOX_HALF_Z]
    shell.mass = 1.6
    shell.rgba = box_rgba
    shell.condim = 4
    shell.friction = [1.15, 0.02, 0.005]

    # Top container rim ribs (distinctive industrial tote geometry for visual & depth cues)
    for rx, ry, sx, sy, suffix in (
        (0.0, BOX_HALF_Y - 0.012, BOX_HALF_X - 0.005, 0.010, "rim_l"),
        (0.0, -(BOX_HALF_Y - 0.012), BOX_HALF_X - 0.005, 0.010, "rim_r"),
    ):
        rim = tote.add_geom()
        rim.name = f"tote_{suffix}"
        rim.type = mujoco.mjtGeom.mjGEOM_BOX
        rim.pos = [rx, ry, BOX_HALF_Z + 0.003]
        rim.size = [sx, sy, 0.003]
        rim.mass = 0.005
        rim.contype = 0
        rim.conaffinity = 0
        rim.rgba = [min(1.0, box_rgba[0] + 0.18), min(1.0, box_rgba[1] + 0.18), min(1.0, box_rgba[2] + 0.18), 1.0]

    # Clutter / partial occlusion distractors
    if sample is not None:
        for dspec in sample.distractors:
            dbody = spec.worldbody.add_body()
            dbody.name = dspec.name
            dbody.pos = list(dspec.pos_xyz)
            dbody.quat = _quat_from_yaw(dspec.yaw_rad)
            dg = dbody.add_geom()
            dg.name = f"{dspec.name}_geom"
            if dspec.shape == "cylinder":
                dg.type = mujoco.mjtGeom.mjGEOM_CYLINDER
                dg.size = [dspec.size_xyz[0], dspec.size_xyz[2], 0.0]
            else:
                dg.type = mujoco.mjtGeom.mjGEOM_BOX
                dg.size = list(dspec.size_xyz)
            dg.rgba = list(dspec.rgba)
            dg.contype = 0
            dg.conaffinity = 0

    # Diagnostic external overview camera framed on FFW-SG2 torso, arms, and tote workspace
    cam_ov = spec.worldbody.add_camera()
    cam_ov.name = "lab_overview"
    cam_ov.pos = [1.65, -1.05, 1.48]
    cam_ov.quat = _compute_camera_quat(
        np.array([1.65, -1.05, 1.48], dtype=np.float64),
        np.array([0.42, 0.0, 0.96], dtype=np.float64),
    )
    cam_ov.fovy = 44

    model = spec.compile()

    # Apply lighting domain randomization scale
    if sample is not None and abs(sample.light_scale - 1.0) > 1e-4:
        model.vis.headlight.diffuse[:] = np.clip(model.vis.headlight.diffuse * sample.light_scale, 0.15, 1.0)
        model.vis.headlight.ambient[:] = np.clip(model.vis.headlight.ambient * sample.light_scale, 0.05, 0.8)
        if model.nlight > 0:
            model.light_diffuse[:] = np.clip(model.light_diffuse * sample.light_scale, 0.15, 1.0)

    return model


def init_perception_robot_pose(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, list[int]]:
    """Initialize FFW-SG2 arms in ready posture with straight head for stable RGB-D framing."""
    l_jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_L_JOINTS]
    r_jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_R_JOINTS]
    l_aids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ARM_L_JOINTS]
    r_aids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ARM_R_JOINTS]

    for i, jid in enumerate(l_jids):
        data.qpos[model.jnt_qposadr[jid]] = POSTURE_L[i]
        data.ctrl[l_aids[i]] = POSTURE_L[i]
    for i, jid in enumerate(r_jids):
        data.qpos[model.jnt_qposadr[jid]] = POSTURE_R[i]
        data.ctrl[r_aids[i]] = POSTURE_R[i]

    for hname in ("head_joint1", "head_joint2"):
        hjid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, hname)
        haid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, hname)
        if hjid >= 0:
            data.qpos[model.jnt_qposadr[hjid]] = 0.0
        if haid >= 0:
            data.ctrl[haid] = 0.0

    mujoco.mj_forward(model, data)
    return {
        "l_qadr": [int(model.jnt_qposadr[j]) for j in l_jids],
        "r_qadr": [int(model.jnt_qposadr[j]) for j in r_jids],
        "l_dadr": [int(model.jnt_dofadr[j]) for j in l_jids],
        "r_dadr": [int(model.jnt_dofadr[j]) for j in r_jids],
        "l_aids": l_aids,
        "r_aids": r_aids,
    }


def get_camera_intrinsics(
    model: mujoco.MjModel,
    camera_name: str,
    width: int = CAM_WIDTH,
    height: int = CAM_HEIGHT,
) -> CameraIntrinsics:
    """Compute exact pinhole intrinsics from MuJoCo camera fovy."""
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
    if cam_id < 0:
        raise ValueError(f"Camera not found: {camera_name}")
    fovy_rad = math.radians(float(model.cam_fovy[cam_id]))
    fy = 0.5 * height / math.tan(0.5 * fovy_rad)
    fx = fy  # MuJoCo uses square pixels
    return CameraIntrinsics(
        fx=fx,
        fy=fy,
        cx=0.5 * (width - 1),
        cy=0.5 * (height - 1),
        width=width,
        height=height,
    )


def get_tote_geom_ids(model: mujoco.MjModel) -> np.ndarray:
    """Return geom IDs belonging to tote_box body (for offline GT mask / grading only)."""
    tote_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tote_box")
    gids = [gid for gid in range(model.ngeom) if int(model.geom_bodyid[gid]) == tote_bid]
    return np.array(gids, dtype=np.int32)


def capture_rgbd_and_mask(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    renderer: mujoco.Renderer,
    camera_name: str = HEAD_CAM_NAME,
    rgb_noise_std: float = 0.0,
    depth_noise_std_m: float = 0.0,
    depth_dropout_prob: float = 0.0,
    rng: np.random.Generator | None = None,
    blackout: bool = False,
) -> RgbdCapture:
    """Render RGB, noisy metric depth, and offline GT segmentation mask from head camera."""
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
    intrinsics = get_camera_intrinsics(model, camera_name, width=renderer.width, height=renderer.height)
    cam_pos = data.cam_xpos[cam_id].copy()
    cam_xmat = data.cam_xmat[cam_id].reshape(3, 3).copy()

    # 1. RGB
    renderer.disable_depth_rendering()
    renderer.disable_segmentation_rendering()
    renderer.update_scene(data, camera=camera_name)
    rgb = renderer.render().copy()

    # 2. Metric Depth (meters)
    renderer.enable_depth_rendering()
    renderer.update_scene(data, camera=camera_name)
    depth = renderer.render().astype(np.float32).copy()
    renderer.disable_depth_rendering()

    # 3. Ground-truth semantic mask (strictly for dataset generation & offline grading)
    renderer.enable_segmentation_rendering()
    renderer.update_scene(data, camera=camera_name)
    seg = renderer.render().copy()
    renderer.disable_segmentation_rendering()

    tote_gids = get_tote_geom_ids(model)
    is_geom = seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    gt_mask = is_geom & np.isin(seg[:, :, 0], tote_gids)

    if blackout:
        rgb = np.zeros_like(rgb)
        depth = np.zeros_like(depth)
        return RgbdCapture(rgb, depth, gt_mask, intrinsics, cam_pos, cam_xmat)

    if rng is not None:
        if rgb_noise_std > 0.0:
            noisy = rgb.astype(np.float32) + rng.normal(0.0, rgb_noise_std, size=rgb.shape).astype(np.float32)
            rgb = np.clip(noisy, 0.0, 255.0).astype(np.uint8)
        if depth_noise_std_m > 0.0:
            # Quadratic RealSense-like depth noise scaling with range
            scale = depth_noise_std_m * np.clip(depth, 0.3, 3.0) ** 2
            depth = np.clip(depth + rng.normal(0.0, scale).astype(np.float32), 0.0, 10.0)
        if depth_dropout_prob > 0.0:
            drop = rng.random(depth.shape) < depth_dropout_prob
            depth = np.where(drop, np.float32(0.0), depth)

    return RgbdCapture(rgb, depth, gt_mask, intrinsics, cam_pos, cam_xmat)
