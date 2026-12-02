"""Reusable offscreen MuJoCo side-by-side comparison video renderer."""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw


def annotate_hud_frame(
    frame: np.ndarray,
    title: str,
    subtitle: str,
    badge: str,
    badge_color: tuple[int, int, int],
) -> np.ndarray:
    """Overlay compact dark HUD bar + PASS/FAIL badge onto an RGB frame."""
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img, "RGBA")
    w, _ = img.size
    draw.rectangle([0, 0, w, 54], fill=(14, 18, 24, 210))
    draw.text((10, 6), title, fill=(242, 246, 250, 255))
    draw.text((10, 28), subtitle, fill=(195, 212, 228, 255))
    draw.rectangle([w - 92, 6, w - 8, 26], fill=(*badge_color, 235))
    draw.text((w - 84, 10), badge, fill=(255, 255, 255, 255))
    return np.asarray(img)


def save_side_by_side_mp4(
    left_frames: list[np.ndarray],
    right_frames: list[np.ndarray],
    output_path: Path,
    fps: int = 25,
) -> Path:
    """Concatenate equal-height left/right annotated frame sequences into MP4."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = max(len(left_frames), len(right_frames))
    if n_frames == 0:
        raise ValueError("Cannot render video with zero frames.")

    composed: list[np.ndarray] = []
    for idx in range(n_frames):
        lf = left_frames[min(idx, len(left_frames) - 1)]
        rf = right_frames[min(idx, len(right_frames) - 1)]
        divider = np.full((lf.shape[0], 4, 3), 38, dtype=np.uint8)
        composed.append(np.concatenate([lf, divider, rf], axis=1))

    imageio.mimsave(str(output_path), composed, fps=fps, macro_block_size=1)
    return output_path
