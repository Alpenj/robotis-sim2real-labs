"""Official ROBOTIS AI SAPIENS K1 ONNX velocity-policy controller.

Observation preprocessing, history stacking (term-major, oldest-to-newest, length=5),
and action scaling strictly follow:
  - third_party/ai_sapiens/ai_sapiens_sim2real/assets/k1/locomotion/velocity/walk_default/params/sim2real.yaml
  - third_party/ai_sapiens/ai_sapiens_sim2real/src/observation/observation_manager.cpp
  - third_party/ai_sapiens/ai_sapiens_sim2real/src/observation/observations.cpp
  - third_party/ai_sapiens/ai_sapiens_sim2real/src/policy/action_pipeline.cpp
  - third_party/ai_sapiens/ai_sapiens_sim2real/include/ai_sapiens_sim2real/shared_control_data.hpp
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
import yaml


def default_k1_walk_policy_dir() -> Path:
    """Return path to official ROBOTIS K1 walk_default policy directory."""
    return (
        Path(__file__).resolve().parents[2]
        / "third_party"
        / "ai_sapiens"
        / "ai_sapiens_sim2real"
        / "assets"
        / "k1"
        / "locomotion"
        / "velocity"
        / "walk_default"
    )


def projected_gravity_from_quat_wxyz(quat_wxyz: np.ndarray) -> np.ndarray:
    """Compute q.conjugate() * [0, 0, -1], matching SensorData::compute_projected_gravity()."""
    w, x, y, z = (
        float(quat_wxyz[0]),
        float(quat_wxyz[1]),
        float(quat_wxyz[2]),
        float(quat_wxyz[3]),
    )
    norm = float(np.sqrt(w * w + x * x + y * y + z * z))
    if norm > 1e-9:
        w, x, y, z = w / norm, x / norm, y / norm, z / norm
    # R^T * [0, 0, -1] = -[R_20, R_21, R_22]
    return np.array(
        [
            -2.0 * (x * z - w * y),
            -2.0 * (y * z + w * x),
            -(1.0 - 2.0 * (x * x + y * y)),
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class OnnxPolicySpec:
    """Parsed metadata from sim2real.yaml + ONNX model."""

    policy_joints: tuple[str, ...]
    step_dt: float
    default_pos: np.ndarray
    stiffness: np.ndarray
    damping: np.ndarray
    action_scale: np.ndarray
    action_offset: np.ndarray
    ang_vel_scale: np.ndarray
    proj_grav_scale: np.ndarray
    cmd_scale: np.ndarray
    q_rel_scale: np.ndarray
    dq_rel_scale: np.ndarray
    last_act_scale: np.ndarray
    history_length: int
    obs_dim: int
    act_dim: int


class K1OnnxWalkController:
    """Unprivileged 50 Hz ONNX RL policy + 250 Hz local PD servo for ROBOTIS K1 rev2."""

    name = "rl_walk_onnx"

    def __init__(
        self,
        policy_dir: Path | None = None,
        velocity_command: tuple[float, float, float] = (0.0, 0.0, 0.0),
        gain_scale: float = 1.0,
    ) -> None:
        self._policy_dir = policy_dir or default_k1_walk_policy_dir()
        self._onnx_path = self._policy_dir / "exported" / "policy.onnx"
        self._yaml_path = self._policy_dir / "params" / "sim2real.yaml"
        if not self._onnx_path.exists() or not self._yaml_path.exists():
            raise FileNotFoundError(
                f"Official ROBOTIS K1 ONNX policy not found under {self._policy_dir}. "
                "Run `uv run python scripts/fetch_robotis_assets.py` first."
            )

        self._vel_cmd = np.array(velocity_command, dtype=np.float64)
        self._gain_scale = float(gain_scale)
        self._spec = self._load_spec()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(self._onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name

        # Runtime state populated on reset(model)
        self._policy_aids: list[int] = []
        self._tau_lim = np.zeros(23, dtype=np.float64)
        self._hist: dict[str, deque[np.ndarray]] = {}
        self._last_action = np.zeros(23, dtype=np.float64)
        self._q_target = self._spec.default_pos.copy()
        self._initialized = False

    @property
    def spec(self) -> OnnxPolicySpec:
        return self._spec

    def _load_spec(self) -> OnnxPolicySpec:
        raw = yaml.safe_load(self._yaml_path.read_text(encoding="utf-8"))
        p_joints = tuple(str(j) for j in raw["policy_joints"])
        jp = raw["joint_properties"]
        obs_cfg = raw["observations"]
        act_cfg = raw["actions"]["joint_pos"]
        hist_len = int(obs_cfg["base_ang_vel"].get("history_length", 5))
        n = len(p_joints)
        obs_dim = (3 + 3 + 3 + n + n + n) * hist_len
        return OnnxPolicySpec(
            policy_joints=p_joints,
            step_dt=float(raw["step_dt"]),
            default_pos=np.array([float(jp[j]["default_position"]) for j in p_joints], dtype=np.float64),
            stiffness=np.array([float(jp[j]["stiffness"]) for j in p_joints], dtype=np.float64),
            damping=np.array([float(jp[j]["damping"]) for j in p_joints], dtype=np.float64),
            action_scale=np.array(act_cfg["scale"], dtype=np.float64),
            action_offset=np.array(act_cfg["offset"], dtype=np.float64),
            ang_vel_scale=np.array(obs_cfg["base_ang_vel"]["scale"], dtype=np.float64),
            proj_grav_scale=np.array(obs_cfg["projected_gravity"]["scale"], dtype=np.float64),
            cmd_scale=np.array(obs_cfg["velocity_commands"]["scale"], dtype=np.float64),
            q_rel_scale=np.array(obs_cfg["joint_pos_rel"]["scale"], dtype=np.float64),
            dq_rel_scale=np.array(obs_cfg["joint_vel_rel"]["scale"], dtype=np.float64),
            last_act_scale=np.array(obs_cfg["last_action"]["scale"], dtype=np.float64),
            history_length=hist_len,
            obs_dim=obs_dim,
            act_dim=n,
        )

    def reset(self, model: mujoco.MjModel) -> None:
        jname_to_aid: dict[str, int] = {}
        for aid in range(model.nu):
            jid = int(model.actuator_trnid[aid, 0])
            jn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
            jname_to_aid[jn] = aid

        self._policy_aids = [jname_to_aid[jn] for jn in self._spec.policy_joints]
        self._tau_lim = np.array([float(model.actuator_forcerange[a, 1]) for a in range(model.nu)], dtype=np.float64)
        self._last_action = np.zeros(self._spec.act_dim, dtype=np.float64)
        self._q_target = self._spec.default_pos.copy()
        self._hist = {
            k: deque(maxlen=self._spec.history_length)
            for k in ("base_ang_vel", "projected_gravity", "velocity_commands", "joint_pos_rel", "joint_vel_rel", "last_action")
        }
        self._initialized = False

    def _push_history(
        self,
        gyro_xyz: np.ndarray,
        quat_wxyz: np.ndarray,
        q_policy: np.ndarray,
        dq_policy: np.ndarray,
    ) -> None:
        terms = {
            "base_ang_vel": gyro_xyz * self._spec.ang_vel_scale,
            "projected_gravity": projected_gravity_from_quat_wxyz(quat_wxyz) * self._spec.proj_grav_scale,
            "velocity_commands": self._vel_cmd * self._spec.cmd_scale,
            "joint_pos_rel": (q_policy - self._spec.default_pos) * self._spec.q_rel_scale,
            "joint_vel_rel": dq_policy * self._spec.dq_rel_scale,
            "last_action": self._last_action * self._spec.last_act_scale,
        }
        if not self._initialized:
            for _ in range(self._spec.history_length):
                for k, v in terms.items():
                    self._hist[k].append(v.copy())
            self._initialized = True
        else:
            for k, v in terms.items():
                self._hist[k].append(v.copy())

    def step_policy(
        self,
        gyro_xyz: np.ndarray,
        quat_wxyz: np.ndarray,
        q_act_order: np.ndarray,
        dq_act_order: np.ndarray,
    ) -> np.ndarray:
        """Run one 50 Hz ONNX inference step and return policy-order target joint positions."""
        q_policy = q_act_order[self._policy_aids]
        dq_policy = dq_act_order[self._policy_aids]
        self._push_history(gyro_xyz, quat_wxyz, q_policy, dq_policy)

        # Term-major concatenation (use_gym_history=false), oldest-to-newest per term
        obs_parts = [
            np.concatenate(list(self._hist[k]))
            for k in (
                "base_ang_vel",
                "projected_gravity",
                "velocity_commands",
                "joint_pos_rel",
                "joint_vel_rel",
                "last_action",
            )
        ]
        obs_vec = np.concatenate(obs_parts).astype(np.float32)[None, :]
        raw_act = self._session.run([self._output_name], {self._input_name: obs_vec})[0][0].astype(np.float64)
        self._last_action = raw_act.copy()
        self._q_target = raw_act * self._spec.action_scale + self._spec.action_offset
        return self._q_target.copy()

    def compute_pd_torques(
        self,
        q_target_policy: np.ndarray,
        q_act_order: np.ndarray,
        dq_act_order: np.ndarray,
    ) -> np.ndarray:
        """Compute local DYNAMIXEL-Q PD torques in MuJoCo actuator order."""
        q_policy = q_act_order[self._policy_aids]
        dq_policy = dq_act_order[self._policy_aids]
        kp = self._spec.stiffness * self._gain_scale
        kd = self._spec.damping * self._gain_scale
        tau_policy = kp * (q_target_policy - q_policy) - kd * dq_policy
        tau_act = np.zeros(len(self._tau_lim), dtype=np.float64)
        for i, aid in enumerate(self._policy_aids):
            tau_act[aid] = float(np.clip(tau_policy[i], -self._tau_lim[aid], self._tau_lim[aid]))
        return tau_act
