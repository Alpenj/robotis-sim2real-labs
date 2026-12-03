"""PyTorch Depthwise-Separable TinyRGBDUNet training, ONNX FP32/INT8 export, and held-out benchmark."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from .config import DistractorSpec, PerceptionPerturbation, PerceptionTier
from .perception import (
    ColorCentroidBaselineEstimator,
    OnnxRgbdPoseEstimator,
    backproject_rgbd_to_world,
    default_onnx_int8_model_path,
    default_onnx_model_path,
    preprocess_rgbd_tensor,
)
from .perturbations import DR_BOX_COLORS, DR_TABLE_COLORS, TABLE_TOP_Z
from .scene import (
    BOX_HALF_X,
    BOX_HALF_Y,
    BOX_HALF_Z,
    CAM_HEIGHT,
    CAM_WIDTH,
    HEAD_CAM_NAME,
    NOMINAL_BOX_POS,
    CameraIntrinsics,
    build_perception_model,
    capture_rgbd_and_mask,
    init_perception_robot_pose,
)


def _quat_from_yaw(yaw_rad: float) -> tuple[float, float, float, float]:
    return (math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad))


def _build_reusable_dataset_model() -> tuple[mujoco.MjModel, dict[str, Any]]:
    """Compile ONE FFW-SG2 MjModel with 4 reusable distractor bodies for fast in-place rendering."""
    # Pre-allocate 1 occluder slot + 3 clutter slots (parked underground when inactive)
    placeholders = (
        DistractorSpec("occ_0", (0.2, 0.0, -2.0), (0.028, 0.038, 0.095), 0.0, (0.5, 0.5, 0.5, 1.0), "box"),
        DistractorSpec("cl_0", (0.6, -0.3, -2.0), (0.042, 0.042, 0.050), 0.0, (0.14, 0.48, 0.84, 1.0), "box"),
        DistractorSpec("cl_1", (0.6, 0.3, -2.0), (0.040, 0.040, 0.055), 0.0, (0.5, 0.5, 0.5, 1.0), "cylinder"),
        DistractorSpec("cl_2", (0.3, -0.3, -2.0), (0.042, 0.042, 0.045), 0.0, (0.5, 0.5, 0.5, 1.0), "box"),
    )
    base_sample = PerceptionPerturbation(tier=PerceptionTier.T2, episode_idx=0, seed_hex="0" * 16, distractors=placeholders)
    model = build_perception_model(sample=base_sample)

    ids = {
        "tote_jid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "tote_freejoint"),
        "tote_bid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tote_box"),
        "tote_gids": [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n)
            for n in ("tote_shell", "tote_rim_l", "tote_rim_r")
        ],
        "table_gid": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "workbench_top"),
        "dist_bids": [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{d.name}") for d in placeholders],
        "dist_gids": [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{d.name}_geom") for d in placeholders],
        "base_hl_diff": model.vis.headlight.diffuse.copy(),
        "base_hl_amb": model.vis.headlight.ambient.copy(),
        "base_light_diff": model.light_diffuse.copy() if model.nlight > 0 else None,
    }
    return model, ids


def generate_rgbd_split(n_samples: int, seed: int) -> dict[str, Any]:
    """Render a strictly independent MuJoCo RGB-D dataset split reusing one compiled model & Renderer."""
    rng = np.random.default_rng(seed)
    model, ids = _build_reusable_dataset_model()
    data = mujoco.MjData(model)
    idx_map = init_perception_robot_pose(model, data)
    qadr = int(model.jnt_qposadr[ids["tote_jid"]])

    from lab01_ai_worker.controllers import POSTURE_L, POSTURE_R
    from .controllers import _YawAwareArmIkHelper, _palm_targets_for_pose

    ik_helper = _YawAwareArmIkHelper(model)

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    rgbs: list[np.ndarray] = []
    depths: list[np.ndarray] = []
    metas: list[dict[str, Any]] = []

    slots = [(0.62, -0.30), (0.60, 0.34), (0.32, -0.34), (0.34, 0.36), (0.64, 0.02)]

    with mujoco.Renderer(model, height=CAM_HEIGHT, width=CAM_WIDTH) as renderer:
        for i in range(n_samples):
            u = float(rng.random())
            if u < 0.05:
                phase = "blackout"
                bx, by, bz, yaw_deg = NOMINAL_BOX_POS[0], NOMINAL_BOX_POS[1], NOMINAL_BOX_POS[2], 0.0
            elif u < 0.56:
                phase = "pre_grasp"
                bx = NOMINAL_BOX_POS[0] + float(rng.uniform(-0.05, 0.06))
                by = NOMINAL_BOX_POS[1] + float(rng.uniform(-0.075, 0.085))
                bz = NOMINAL_BOX_POS[2]
                yaw_deg = float(rng.uniform(-26.0, 26.0))
            elif u < 0.82:
                phase = "post_place"
                bx = 0.50 + float(rng.uniform(-0.055, 0.055))
                by = 0.0 + float(rng.uniform(-0.08, 0.08))
                bz = NOMINAL_BOX_POS[2]
                yaw_deg = float(rng.uniform(-22.0, 22.0))
            else:
                phase = "lifted"
                bx = float(rng.uniform(0.39, 0.52))
                by = float(rng.uniform(-0.08, 0.08))
                bz = NOMINAL_BOX_POS[2] + float(rng.uniform(0.09, 0.24))
                yaw_deg = float(rng.uniform(-16.0, 16.0))

            yaw_rad = math.radians(yaw_deg)
            data.qpos[qadr : qadr + 3] = [bx, by, bz]
            data.qpos[qadr + 3 : qadr + 7] = _quat_from_yaw(yaw_rad)

            # Randomize robot arm poses in-FOV (self-occlusion & in-hand manipulation augmentation!)
            if phase == "lifted":
                tl, tr = _palm_targets_for_pose(np.array([bx, by, bz]), yaw_rad, y_clearance_m=-0.024)
                ql = POSTURE_L.copy()
                qr = POSTURE_R.copy()
                for _ in range(8):
                    ql = ik_helper.solve_side("l", ql, tl, max_step_rad=0.35)
                    qr = ik_helper.solve_side("r", qr, tr, max_step_rad=0.35)
            elif phase == "pre_grasp" and float(rng.random()) < 0.45:
                # Mid-approach arm poses partially entering head_rgbd FOV
                blend = float(rng.uniform(0.25, 0.95))
                tl, tr = _palm_targets_for_pose(np.array([bx, by, bz + 0.04]), yaw_rad, y_clearance_m=0.07)
                ql = POSTURE_L.copy()
                qr = POSTURE_R.copy()
                for _ in range(6):
                    ql = ik_helper.solve_side("l", ql, tl, max_step_rad=0.35)
                    qr = ik_helper.solve_side("r", qr, tr, max_step_rad=0.35)
                ql = (1.0 - blend) * POSTURE_L + blend * ql
                qr = (1.0 - blend) * POSTURE_R + blend * qr
            else:
                ql = POSTURE_L.copy()
                qr = POSTURE_R.copy()

            for j_i, adr in enumerate(idx_map["l_qadr"]):
                data.qpos[adr] = ql[j_i]
            for j_i, adr in enumerate(idx_map["r_qadr"]):
                data.qpos[adr] = qr[j_i]

            # Domain randomize tote albedo, workbench albedo, and lighting in-place
            cu = float(rng.random())
            if cu < 0.22:
                box_rgba = np.array([0.16, 0.52, 0.80, 1.0], dtype=np.float32)
            elif cu < 0.68:
                base_c = DR_BOX_COLORS[int(rng.integers(0, len(DR_BOX_COLORS)))]
                box_rgba = np.array(
                    [float(np.clip(c + rng.uniform(-0.06, 0.06), 0.1, 0.92)) for c in base_c[:3]] + [1.0],
                    dtype=np.float32,
                )
            else:
                box_rgba = np.array(
                    [float(rng.uniform(0.15, 0.85)), float(rng.uniform(0.15, 0.85)), float(rng.uniform(0.15, 0.85)), 1.0],
                    dtype=np.float32,
                )

            rim_rgba = np.minimum(1.0, box_rgba + np.array([0.18, 0.18, 0.18, 0.0], dtype=np.float32))
            model.geom_rgba[ids["tote_gids"][0]] = box_rgba
            model.geom_rgba[ids["tote_gids"][1]] = rim_rgba
            model.geom_rgba[ids["tote_gids"][2]] = rim_rgba
            model.geom_rgba[ids["table_gid"]] = np.array(DR_TABLE_COLORS[int(rng.integers(0, len(DR_TABLE_COLORS)))], dtype=np.float32)

            light_scale = float(rng.uniform(0.65, 1.35))
            model.vis.headlight.diffuse[:] = np.clip(ids["base_hl_diff"] * light_scale, 0.15, 1.0)
            model.vis.headlight.ambient[:] = np.clip(ids["base_hl_amb"] * light_scale, 0.05, 0.8)
            if ids["base_light_diff"] is not None:
                model.light_diffuse[:] = np.clip(ids["base_light_diff"] * light_scale, 0.15, 1.0)

            # Configure partial occluder and clutter distractors in-place
            occluded = phase not in ("blackout", "lifted") and float(rng.random()) < 0.38
            if occluded:
                occ_side = -1.0 if float(rng.random()) < 0.5 else 1.0
                occ_h = float(rng.uniform(0.085, 0.115))
                model.body_pos[ids["dist_bids"][0]] = [bx - 0.145, by + occ_side * float(rng.uniform(0.02, 0.065)), TABLE_TOP_Z + occ_h]
                model.body_quat[ids["dist_bids"][0]] = _quat_from_yaw(float(rng.uniform(-0.35, 0.35)))
                model.geom_rgba[ids["dist_gids"][0]] = [float(rng.uniform(0.15, 0.8)), float(rng.uniform(0.18, 0.78)), float(rng.uniform(0.2, 0.85)), 1.0]
            else:
                model.body_pos[ids["dist_bids"][0]] = [0.2, 0.0, -2.0]

            n_clutter = int(rng.integers(0, 4)) if phase != "blackout" else 0
            perm = rng.permutation(len(slots))
            for k in range(3):
                bid, gid = ids["dist_bids"][k + 1], ids["dist_gids"][k + 1]
                if k < n_clutter:
                    sx, sy = slots[int(perm[k])]
                    jx, jy = sx + float(rng.uniform(-0.03, 0.03)), sy + float(rng.uniform(-0.03, 0.03))
                    if math.hypot(jx - bx, jy - by) >= 0.21:
                        model.body_pos[bid] = [jx, jy, TABLE_TOP_Z + 0.05]
                        model.body_quat[bid] = _quat_from_yaw(float(rng.uniform(-0.8, 0.8)))
                        if k == 0 and float(rng.random()) < 0.5:
                            model.geom_rgba[gid] = [0.14, 0.48, 0.84, 1.0]
                        else:
                            model.geom_rgba[gid] = [float(rng.uniform(0.15, 0.8)), float(rng.uniform(0.15, 0.8)), float(rng.uniform(0.15, 0.85)), 1.0]
                        continue
                model.body_pos[bid] = [0.2, 0.0, -2.0]

            mujoco.mj_forward(model, data)

            cap = capture_rgbd_and_mask(
                model,
                data,
                renderer,
                camera_name=HEAD_CAM_NAME,
                rgb_noise_std=float(rng.uniform(2.0, 11.0)),
                depth_noise_std_m=float(rng.uniform(0.0015, 0.0055)),
                depth_dropout_prob=float(rng.uniform(0.005, 0.075)),
                rng=rng,
                blackout=(phase == "blackout"),
            )

            tensor = preprocess_rgbd_tensor(cap.rgb, cap.depth_m)[0]
            gt_mask = np.zeros_like(cap.gt_mask, dtype=bool) if phase == "blackout" else cap.gt_mask
            xs.append(tensor)
            ys.append(gt_mask.astype(np.float32)[None, :, :])
            rgbs.append(cap.rgb)
            depths.append(cap.depth_m)
            metas.append(
                {
                    "phase": phase,
                    "occluded": occluded,
                    "true_pos": data.xpos[ids["tote_bid"]].tolist(),
                    "true_yaw_rad": yaw_rad,
                    "intrinsics": {
                        "fx": cap.intrinsics.fx,
                        "fy": cap.intrinsics.fy,
                        "cx": cap.intrinsics.cx,
                        "cy": cap.intrinsics.cy,
                        "width": cap.intrinsics.width,
                        "height": cap.intrinsics.height,
                    },
                    "cam_pos": cap.cam_pos.tolist(),
                    "cam_xmat": cap.cam_xmat.tolist(),
                    "gt_pixels": int(gt_mask.sum()),
                }
            )

    return {
        "x": np.stack(xs, axis=0).astype(np.float32),
        "y": np.stack(ys, axis=0).astype(np.float32),
        "rgb": np.stack(rgbs, axis=0).astype(np.uint8),
        "depth": np.stack(depths, axis=0).astype(np.float32),
        "meta": metas,
    }


def _compute_add_s_mm(
    est_pos: np.ndarray,
    est_yaw: float,
    true_pos: np.ndarray,
    true_yaw: float,
) -> float:
    corners = np.array(
        [
            [sx * BOX_HALF_X, sy * BOX_HALF_Y, sz * BOX_HALF_Z]
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for sz in (-1.0, 1.0)
        ],
        dtype=np.float64,
    )

    def xform(pos: np.ndarray, yaw: float) -> np.ndarray:
        c, s = math.cos(yaw), math.sin(yaw)
        rmat = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        return corners @ rmat.T + pos[None, :]

    p_est = xform(est_pos, est_yaw)
    p_gt = xform(true_pos, true_yaw)
    dists = np.linalg.norm(p_est[:, None, :] - p_gt[None, :, :], axis=2)
    return float(np.mean(np.min(dists, axis=1)) * 1000.0)


def _evaluate_estimator_on_split(
    estimator: Any,
    split: dict[str, Any],
    also_eval_raw_centroid: bool = False,
) -> dict[str, Any]:
    ious: list[float] = []
    dices: list[float] = []
    pos_errs: list[float] = []
    yaw_errs: list[float] = []
    adds_errs: list[float] = []
    raw_cent_errs: list[float] = []
    occ_pos_errs: list[float] = []
    clean_pos_errs: list[float] = []
    occ_ious: list[float] = []
    clean_ious: list[float] = []
    valid_count = 0
    total_non_blackout = 0
    blackout_fp = 0
    blackout_total = 0

    for i, meta in enumerate(split["meta"]):
        rgb = split["rgb"][i]
        depth = split["depth"][i]
        gt_mask = split["y"][i, 0] > 0.5
        intr = CameraIntrinsics(**meta["intrinsics"])
        cam_pos = np.array(meta["cam_pos"], dtype=np.float64)
        cam_xmat = np.array(meta["cam_xmat"], dtype=np.float64)

        pred_mask, est = estimator.predict(rgb, depth, intr, cam_pos, cam_xmat)
        if meta["phase"] == "blackout":
            blackout_total += 1
            if est.valid:
                blackout_fp += 1
            continue

        total_non_blackout += 1
        inter = int(np.logical_and(pred_mask, gt_mask).sum())
        union = int(np.logical_or(pred_mask, gt_mask).sum())
        iou = 1.0 if union == 0 else float(inter) / float(union)
        denom = int(pred_mask.sum()) + int(gt_mask.sum())
        dice = 1.0 if denom == 0 else 2.0 * float(inter) / float(denom)
        ious.append(iou)
        dices.append(dice)
        if meta["occluded"]:
            occ_ious.append(iou)
        else:
            clean_ious.append(iou)

        if est.valid:
            valid_count += 1
            true_pos = np.array(meta["true_pos"], dtype=np.float64)
            true_yaw = float(meta["true_yaw_rad"])
            pos_err = float(np.linalg.norm(np.array(est.pos_xyz) - true_pos) * 1000.0)
            yaw_diff = abs(math.degrees(est.yaw_rad - true_yaw))
            yaw_diff = min(yaw_diff, abs(180.0 - yaw_diff))
            adds = _compute_add_s_mm(np.array(est.pos_xyz), est.yaw_rad, true_pos, true_yaw)
            pos_errs.append(pos_err)
            yaw_errs.append(yaw_diff)
            adds_errs.append(adds)
            if meta["occluded"]:
                occ_pos_errs.append(pos_err)
            else:
                clean_pos_errs.append(pos_err)

            if also_eval_raw_centroid:
                pts = backproject_rgbd_to_world(depth, pred_mask, intr, cam_pos, cam_xmat)
                if pts.shape[0] >= 20:
                    raw_cent_errs.append(float(np.linalg.norm(np.median(pts, axis=0) - true_pos) * 1000.0))

    summary: dict[str, Any] = {
        "name": getattr(estimator, "name", str(estimator)),
        "test_frames_non_blackout": total_non_blackout,
        "valid_detection_rate_pct": round(100.0 * valid_count / max(1, total_non_blackout), 2),
        "miou": round(float(np.mean(ious)), 4) if ious else 0.0,
        "dice": round(float(np.mean(dices)), 4) if dices else 0.0,
        "clean_miou": round(float(np.mean(clean_ious)), 4) if clean_ious else 0.0,
        "occluded_miou": round(float(np.mean(occ_ious)), 4) if occ_ious else 0.0,
        "pos_err_mean_mm": round(float(np.mean(pos_errs)), 2) if pos_errs else 999.0,
        "pos_err_median_mm": round(float(np.median(pos_errs)), 2) if pos_errs else 999.0,
        "clean_pos_err_mm": round(float(np.mean(clean_pos_errs)), 2) if clean_pos_errs else 999.0,
        "occluded_pos_err_mm": round(float(np.mean(occ_pos_errs)), 2) if occ_pos_errs else 999.0,
        "yaw_err_mae_deg": round(float(np.mean(yaw_errs)), 2) if yaw_errs else 90.0,
        "adds_mean_mm": round(float(np.mean(adds_errs)), 2) if adds_errs else 999.0,
        "blackout_false_positives": blackout_fp,
        "blackout_total": blackout_total,
    }
    if also_eval_raw_centroid and raw_cent_errs:
        summary["raw_depth_centroid_err_mm"] = round(float(np.mean(raw_cent_errs)), 2)
    return summary


def train_and_export(
    output_dir: Path,
    n_train: int = 360,
    n_val: int = 60,
    n_test: int = 80,
    epochs: int = 24,
    batch_size: int = 32,
    seed: int = 42,
) -> dict[str, Any]:
    """Train Depthwise-Separable TinyRGBDUNet in PyTorch, export FP32 & static INT8 ONNX, and benchmark."""
    import onnxruntime as ort
    import torch
    import torch.nn as nn
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(min(8, max(1, torch.get_num_threads())))
    output_dir.mkdir(parents=True, exist_ok=True)

    class DSConvBlock(nn.Module):
        """Edge-friendly Depthwise-Separable Conv + BN + ReLU block."""

        def __init__(self, in_c: int, out_c: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(in_c, in_c, 3, padding=1, groups=in_c, bias=False),
                nn.BatchNorm2d(in_c),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_c, out_c, 1, bias=False),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    class TinyRGBDUNet(nn.Module):
        """Lightweight 4-channel RGB-D Depthwise-Separable UNet for low-latency CPU/edge deployment."""

        def __init__(self) -> None:
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(4, 16, 3, padding=1, bias=False),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                DSConvBlock(16, 16),
            )
            self.pool1 = nn.MaxPool2d(2)
            self.enc2 = nn.Sequential(DSConvBlock(16, 32), DSConvBlock(32, 32))
            self.pool2 = nn.MaxPool2d(2)
            self.bottleneck = nn.Sequential(DSConvBlock(32, 64), DSConvBlock(64, 64))
            self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
            self.dec2 = DSConvBlock(64, 32)
            self.up1 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
            self.dec1 = DSConvBlock(32, 16)
            self.head = nn.Conv2d(16, 1, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            e1 = self.stem(x)
            e2 = self.enc2(self.pool1(e1))
            b = self.bottleneck(self.pool2(e2))
            d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
            return self.head(d1)

    t_gen0 = time.perf_counter()
    print(f"[Lab04] Generating MuJoCo RGB-D splits (train={n_train}, val={n_val}, test={n_test})...", flush=True)
    train_split = generate_rgbd_split(n_train, seed=1001)
    val_split = generate_rgbd_split(n_val, seed=2002)
    test_split = generate_rgbd_split(n_test, seed=3003)
    gen_s = time.perf_counter() - t_gen0
    print(f"[Lab04] Data generated in {gen_s:.1f}s.", flush=True)

    model = TinyRGBDUNet()
    param_count = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=4.0e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([4.0]))

    def bce_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        inter = (probs * target).sum(dim=(1, 2, 3))
        union = probs.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1e-5
        dice_loss = 1.0 - (2.0 * inter + 1e-5) / union
        return 0.5 * bce(logits, target) + 0.5 * dice_loss.mean()

    x_train = torch.from_numpy(train_split["x"])
    y_train = torch.from_numpy(train_split["y"])
    x_val = torch.from_numpy(val_split["x"])
    y_val = torch.from_numpy(val_split["y"])

    best_val_iou = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []

    t_tr0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(x_train.shape[0])
        tr_loss = 0.0
        n_batches = 0
        for start in range(0, x_train.shape[0], batch_size):
            bidx = perm[start : start + batch_size]
            bx, by = x_train[bidx], y_train[bidx]
            optimizer.zero_grad()
            loss = bce_dice_loss(model(bx), by)
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        model.eval()
        with torch.no_grad():
            v_logits = model(x_val)
            v_loss = float(bce_dice_loss(v_logits, y_val).item())
            v_pred = torch.sigmoid(v_logits) >= 0.5
            v_gt = y_val > 0.5
            inter = (v_pred & v_gt).float().sum(dim=(1, 2, 3))
            union = (v_pred | v_gt).float().sum(dim=(1, 2, 3))
            valid_mask = v_gt.sum(dim=(1, 2, 3)) > 0
            v_iou = float((inter[valid_mask] / torch.clamp(union[valid_mask], min=1.0)).mean().item())

        history.append({"epoch": ep, "train_loss": round(tr_loss / max(1, n_batches), 4), "val_loss": round(v_loss, 4), "val_miou": round(v_iou, 4)})
        if v_iou > best_val_iou:
            best_val_iou = v_iou
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep % 6 == 0 or ep == epochs:
            print(f"[Lab04] Epoch {ep:2d}/{epochs} | tr_loss={tr_loss/n_batches:.4f} | val_miou={v_iou:.4f} | best={best_val_iou:.4f}", flush=True)

    train_s = time.perf_counter() - t_tr0
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    fp32_path = output_dir / default_onnx_model_path().name
    int8_path = output_dir / default_onnx_int8_model_path().name
    dummy = torch.zeros((1, 4, CAM_HEIGHT, CAM_WIDTH), dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(fp32_path),
        input_names=["rgbd"],
        output_names=["mask_logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    class ValCalibReader(CalibrationDataReader):
        def __init__(self, samples: np.ndarray) -> None:
            self._iter = iter({"rgbd": samples[i : i + 1]} for i in range(samples.shape[0]))

        def get_next(self) -> dict[str, np.ndarray] | None:
            return next(self._iter, None)

    quantize_static(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        calibration_data_reader=ValCalibReader(val_split["x"]),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )

    # Benchmark inference latency
    sample_np = test_split["x"][0:1]
    sample_pt = torch.from_numpy(sample_np)

    def bench_fn(fn: Any, warmup: int = 25, runs: int = 200) -> dict[str, float]:
        for _ in range(warmup):
            fn()
        times: list[float] = []
        for _ in range(runs):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1000.0)
        arr = np.array(times, dtype=np.float64)
        mean_ms = float(np.mean(arr))
        return {
            "mean_ms": round(mean_ms, 3),
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "fps": round(1000.0 / max(1e-6, mean_ms), 1),
        }

    torch.set_num_threads(1)
    with torch.no_grad():
        lat_pt_1t = bench_fn(lambda: model(sample_pt))

    def make_ort_sess(path: Path, threads: int) -> ort.InferenceSession:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])

    s_fp32_1t = make_ort_sess(fp32_path, 1)
    s_int8_1t = make_ort_sess(int8_path, 1)
    s_fp32_4t = make_ort_sess(fp32_path, 4)
    s_int8_4t = make_ort_sess(int8_path, 4)

    lat_bench = {
        "pytorch_fp32_1t": lat_pt_1t,
        "ort_fp32_1t": bench_fn(lambda: s_fp32_1t.run(["mask_logits"], {"rgbd": sample_np})),
        "ort_int8_1t": bench_fn(lambda: s_int8_1t.run(["mask_logits"], {"rgbd": sample_np})),
        "ort_fp32_4t": bench_fn(lambda: s_fp32_4t.run(["mask_logits"], {"rgbd": sample_np})),
        "ort_int8_4t": bench_fn(lambda: s_int8_4t.run(["mask_logits"], {"rgbd": sample_np})),
        "fp32_size_kb": round(fp32_path.stat().st_size / 1024.0, 1),
        "int8_size_kb": round(int8_path.stat().st_size / 1024.0, 1),
    }

    est_color = ColorCentroidBaselineEstimator()
    est_fp32 = OnnxRgbdPoseEstimator(fp32_path)
    est_int8 = OnnxRgbdPoseEstimator(int8_path)

    print("[Lab04] Evaluating held-out Test split...", flush=True)
    eval_color = _evaluate_estimator_on_split(est_color, test_split, also_eval_raw_centroid=False)
    eval_fp32 = _evaluate_estimator_on_split(est_fp32, test_split, also_eval_raw_centroid=True)
    eval_int8 = _evaluate_estimator_on_split(est_int8, test_split, also_eval_raw_centroid=False)

    # Save 3 qualitative Test examples
    qual_indices: list[int] = []
    for cond in (
        lambda m: m["phase"] == "pre_grasp" and not m["occluded"],
        lambda m: m["phase"] == "post_place" and not m["occluded"],
        lambda m: m["phase"] == "pre_grasp" and m["occluded"],
    ):
        found = next((i for i, m in enumerate(test_split["meta"]) if cond(m) and i not in qual_indices), 0)
        qual_indices.append(found)

    q_rgbs, q_depths, q_gt, q_pred_color, q_pred_onnx, q_labels = [], [], [], [], [], []
    for qi, tag in zip(qual_indices, ("Clean Pre-Grasp", "DR Clutter / Place", "Partial Occlusion"), strict=True):
        meta = test_split["meta"][qi]
        rgb, depth = test_split["rgb"][qi], test_split["depth"][qi]
        intr = CameraIntrinsics(**meta["intrinsics"])
        cam_pos = np.array(meta["cam_pos"], dtype=np.float64)
        cam_xmat = np.array(meta["cam_xmat"], dtype=np.float64)
        mc, _ = est_color.predict(rgb, depth, intr, cam_pos, cam_xmat)
        mo, eo = est_fp32.predict(rgb, depth, intr, cam_pos, cam_xmat)
        true_pos = np.array(meta["true_pos"], dtype=np.float64)
        err_mm = float(np.linalg.norm(np.array(eo.pos_xyz) - true_pos) * 1000.0) if eo.valid else 999.0
        yaw_err = abs(math.degrees(eo.yaw_rad - float(meta["true_yaw_rad"])))
        q_rgbs.append(rgb)
        q_depths.append(depth)
        q_gt.append((test_split["y"][qi, 0] > 0.5).astype(np.uint8))
        q_pred_color.append(mc.astype(np.uint8))
        q_pred_onnx.append(mo.astype(np.uint8))
        q_labels.append(f"{tag}\nPos err {err_mm:.1f}mm, Yaw {yaw_err:.1f}deg")

    np.savez_compressed(
        output_dir / "qualitative_test_samples.npz",
        rgbs=np.stack(q_rgbs),
        depths=np.stack(q_depths),
        gt_masks=np.stack(q_gt),
        color_masks=np.stack(q_pred_color),
        onnx_masks=np.stack(q_pred_onnx),
        labels=np.array(q_labels),
    )

    report = {
        "model": {
            "architecture": "TinyRGBDUNet (Depthwise-Separable 4ch RGB-D -> 1ch logits, 120x160)",
            "param_count": param_count,
            "splits": {"train": n_train, "val": n_val, "test_held_out": n_test},
            "epochs": epochs,
            "best_val_miou": round(best_val_iou, 4),
            "data_gen_seconds": round(gen_s, 1),
            "train_seconds": round(train_s, 1),
        },
        "latency_benchmark": lat_bench,
        "held_out_test_eval": {
            "color_centroid_baseline": eval_color,
            "onnx_fp32_6dpose": eval_fp32,
            "onnx_int8_6dpose": eval_int8,
        },
        "training_history": history,
    }
    (output_dir / "perception_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Lab 04 TinyRGBDUNet and export FP32/INT8 ONNX.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/lab04"))
    parser.add_argument("--n-train", type=int, default=360)
    parser.add_argument("--n-val", type=int, default=60)
    parser.add_argument("--n-test", type=int, default=80)
    parser.add_argument("--epochs", type=int, default=24)
    args = parser.parse_args()
    report = train_and_export(
        output_dir=args.output_dir,
        n_train=args.n_train,
        n_val=args.n_val,
        n_test=args.n_test,
        epochs=args.epochs,
    )
    print(json.dumps(report["held_out_test_eval"], indent=2), flush=True)
    print(json.dumps(report["latency_benchmark"], indent=2), flush=True)


if __name__ == "__main__":
    main()
