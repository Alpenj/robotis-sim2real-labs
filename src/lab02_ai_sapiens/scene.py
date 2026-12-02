"""MjSpec scene builder for official ROBOTIS AI SAPIENS K1 rev2."""

from __future__ import annotations

from pathlib import Path

import mujoco

from .config import PushScenario

K1_SCENE_PATH = (
    Path(__file__).resolve().parents[2]
    / "third_party"
    / "ai_sapiens"
    / "ai_sapiens_description"
    / "mujoco"
    / "k1_rev2"
    / "scene.xml"
)


def build_k1_model(
    scenario: PushScenario | None = None,
    k1_scene_path: Path = K1_SCENE_PATH,
) -> mujoco.MjModel:
    """Load official ROBOTIS AI SAPIENS K1 rev2 with configurable friction and solver."""
    if not k1_scene_path.exists():
        raise FileNotFoundError(
            f"Official ROBOTIS AI SAPIENS K1 MJCF not found at {k1_scene_path}. "
            "Run `uv run python scripts/fetch_robotis_assets.py` first."
        )

    spec = mujoco.MjSpec.from_file(str(k1_scene_path))
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    cone = scenario.solver_cone if scenario is not None else "elliptic"
    spec.option.cone = (
        mujoco.mjtCone.mjCONE_ELLIPTIC if cone == "elliptic" else mujoco.mjtCone.mjCONE_PYRAMIDAL
    )
    spec.option.impratio = 5.0
    spec.option.noslip_iterations = 3
    spec.visual.global_.offwidth = 960
    spec.visual.global_.offheight = 720

    # Add diagnostic cameras tracking torso_link
    cam_ov = spec.worldbody.add_camera()
    cam_ov.name = "k1_overview"
    cam_ov.pos = [1.85, -1.45, 1.15]
    cam_ov.mode = mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY
    cam_ov.targetbody = "torso_link"
    cam_ov.fovy = 42

    cam_side = spec.worldbody.add_camera()
    cam_side.name = "k1_side"
    cam_side.pos = [0.20, -2.05, 0.95]
    cam_side.mode = mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY
    cam_side.targetbody = "torso_link"
    cam_side.fovy = 40

    model = spec.compile()

    # Apply floor friction perturbation if specified
    if scenario is not None:
        floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        if floor_gid >= 0:
            model.geom_friction[floor_gid, 0] = scenario.floor_friction

    return model
