"""Dynamic MjSpec scene builder composing official ROBOTIS FFW-SG2 + Off-Center Tote."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from .config import BimanualPerturbation, SolverConfig

FFW_SCENE_PATH = (
    Path(__file__).resolve().parents[2]
    / "third_party"
    / "robotis_mujoco_menagerie"
    / "robotis_ffw"
    / "scene_ffw_sg2.xml"
)

TABLE_TOP_Z = 0.80
BOX_HALF_X = 0.105
BOX_HALF_Y = 0.155
BOX_HALF_Z = 0.080
NOMINAL_BOX_POS = (0.44, 0.0, TABLE_TOP_Z + BOX_HALF_Z)


def build_ai_worker_model(
    sample: BimanualPerturbation | None = None,
    solver: SolverConfig = SolverConfig(),
    ffw_scene_path: Path = FFW_SCENE_PATH,
) -> mujoco.MjModel:
    """Compose official ROBOTIS FFW-SG2 with workbench, pads, and off-center CoM tote."""
    if not ffw_scene_path.exists():
        raise FileNotFoundError(
            f"Official ROBOTIS FFW-SG2 MJCF not found at {ffw_scene_path}. "
            "Run `uv run python scripts/fetch_robotis_assets.py` first."
        )

    spec = mujoco.MjSpec.from_file(str(ffw_scene_path))

    # Configure contact solver for physics fidelity sweeps
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = (
        mujoco.mjtCone.mjCONE_ELLIPTIC if solver.cone == "elliptic" else mujoco.mjtCone.mjCONE_PYRAMIDAL
    )
    spec.option.impratio = solver.impratio
    spec.option.noslip_iterations = solver.noslip_iterations
    spec.visual.global_.offwidth = 960
    spec.visual.global_.offheight = 720

    # Lock mobile base in place during tabletop bimanual manipulation by removing freejoint
    base_body = spec.body("base_link")
    for jnt in list(base_body.joints):
        if jnt.type == mujoco.mjtJoint.mjJNT_FREE:
            spec.delete(jnt)
    base_body.pos = [0.0, 0.0, 0.15]

    # Attach calibrated rubber bimanual friction pads + TCP sites on left/right wrist links
    fric_scale = sample.friction_scale if sample is not None else 1.0
    pad_friction = [1.35 * fric_scale, 0.03, 0.008]

    for side, y_sign in (("l", 1.0), ("r", -1.0)):
        wrist = spec.body(f"arm_{side}_link7")
        pad = wrist.add_geom()
        pad.name = f"bimanual_pad_{side}"
        pad.type = mujoco.mjtGeom.mjGEOM_BOX
        pad.pos = [0.0, -0.015 * y_sign, -0.105]
        pad.size = [0.055, 0.012, 0.045]
        pad.mass = 0.12
        pad.rgba = [0.95, 0.52, 0.10, 1.0]
        pad.condim = 4
        pad.friction = pad_friction
        pad.solref = [0.010, 1.0]
        pad.solimp = [0.92, 0.98, 0.001, 0.5, 2.0]

        tcp = wrist.add_site()
        tcp.name = f"palm_tcp_{side}"
        tcp.pos = [0.0, -0.027 * y_sign, -0.105]
        tcp.size = [0.008, 0.008, 0.008]
        tcp.rgba = [0.1, 0.95, 0.3, 0.8]

    # Add industrial workbench in front of FFW-SG2
    wb = spec.worldbody.add_body()
    wb.name = "workbench"
    wb.pos = [0.48, 0.0, 0.0]

    top = wb.add_geom()
    top.name = "workbench_top"
    top.type = mujoco.mjtGeom.mjGEOM_BOX
    top.pos = [0.0, 0.0, TABLE_TOP_Z - 0.02]
    top.size = [0.28, 0.48, 0.02]
    top.rgba = [0.26, 0.29, 0.34, 1.0]
    top.friction = [0.7, 0.02, 0.005]

    for lx in (-0.22, 0.22):
        for ly in (-0.42, 0.42):
            leg = wb.add_geom()
            leg.name = f"workbench_leg_{lx:+.2f}_{ly:+.2f}"
            leg.type = mujoco.mjtGeom.mjGEOM_BOX
            leg.pos = [lx, ly, (TABLE_TOP_Z - 0.04) * 0.5]
            leg.size = [0.025, 0.025, (TABLE_TOP_Z - 0.04) * 0.5]
            leg.rgba = [0.18, 0.20, 0.24, 1.0]

    # Add free-body Tote Box with configurable off-center internal ballast
    dx, dy = sample.box_pos_offset_m if sample is not None else (0.0, 0.0)
    com_y = sample.com_y_offset_m if sample is not None else 0.0
    ballast_kg = sample.ballast_mass_kg if sample is not None else 1.0

    tote = spec.worldbody.add_body()
    tote.name = "tote_box"
    tote.pos = [NOMINAL_BOX_POS[0] + dx, NOMINAL_BOX_POS[1] + dy, NOMINAL_BOX_POS[2]]
    j_free = tote.add_freejoint()
    j_free.name = "tote_freejoint"

    shell = tote.add_geom()
    shell.name = "tote_shell"
    shell.type = mujoco.mjtGeom.mjGEOM_BOX
    shell.size = [BOX_HALF_X, BOX_HALF_Y, BOX_HALF_Z]
    shell.mass = 1.4
    shell.rgba = [0.16, 0.52, 0.80, 1.0]
    shell.condim = 4
    shell.friction = [1.05 * fric_scale, 0.02, 0.005]

    # Internal off-center ballast (visualized as a bright orange/red stripe on top)
    ballast = tote.add_geom()
    ballast.name = "tote_ballast"
    ballast.type = mujoco.mjtGeom.mjGEOM_BOX
    ballast.pos = [0.0, com_y, -0.02]
    ballast.size = [0.055, 0.032, 0.045]
    ballast.mass = ballast_kg
    ballast.contype = 0
    ballast.conaffinity = 0
    ballast.rgba = [0.92, 0.22, 0.18, 1.0]

    marker = tote.add_geom()
    marker.name = "tote_com_marker"
    marker.type = mujoco.mjtGeom.mjGEOM_BOX
    marker.pos = [0.0, com_y, BOX_HALF_Z + 0.003]
    marker.size = [0.06, 0.022, 0.003]
    marker.mass = 0.001
    marker.contype = 0
    marker.conaffinity = 0
    marker.rgba = [0.98, 0.30, 0.15, 1.0]

    tote_site = tote.add_site()
    tote_site.name = "tote_center"
    tote_site.pos = [0.0, 0.0, 0.0]
    tote_site.size = [0.008, 0.008, 0.008]
    tote_site.rgba = [1.0, 0.9, 0.1, 0.8]

    # Add crisp diagnostic cameras aimed cleanly at the bimanual workspace
    cam_ov = spec.worldbody.add_camera()
    cam_ov.name = "lab_overview"
    cam_ov.pos = [1.85, -1.25, 1.58]
    cam_ov.mode = mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY
    cam_ov.targetbody = "tote_box"
    cam_ov.fovy = 46

    cam_fr = spec.worldbody.add_camera()
    cam_fr.name = "lab_front"
    cam_fr.pos = [1.45, 0.0, 1.18]
    cam_fr.mode = mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY
    cam_fr.targetbody = "tote_box"
    cam_fr.fovy = 38

    model = spec.compile()

    # Apply actuator stiffness perturbation if requested
    if sample is not None and abs(sample.actuator_kp_scale - 1.0) > 1e-6:
        for i in range(model.nu):
            aname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or ""
            if aname.startswith("arm_"):
                model.actuator_gainprm[i, 0] *= sample.actuator_kp_scale
                model.actuator_biasprm[i, 1] *= sample.actuator_kp_scale

    return model
