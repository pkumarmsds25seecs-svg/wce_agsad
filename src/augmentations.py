"""Paired geometric (D4) and asymmetric device-shift augmentations for WCE.

RNG design (fixes multi-worker & multi-epoch repetition):
  - Uses Python's module-level `random` (NOT a pickled instance `random.Random(seed)`)
    when `deterministic_seed is None`.
  - PyTorch DataLoader workers MUST use `make_worker_init_fn(base_seed)` from
    `src.utils`, which reseeds `random` and `numpy` using `torch.initial_seed()`
    so every worker AND every epoch produces distinct augmentation sequences.
  - For deterministic shifted validation (teacher selection on Kvasir internal val),
    pass `deterministic_seed=<int>` or call `set_rng_seed(seed)` before each pass.
"""

from __future__ import annotations

import io
import random
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class SeverityParams:
    wb_gain_range: Tuple[float, float]
    wb_bias_range: Tuple[float, float]
    gamma_range: Tuple[float, float]
    vignette_strength: Tuple[float, float]
    fov_radius_range: Tuple[float, float]
    downscale_range: Tuple[float, float]
    jpeg_quality_range: Tuple[int, int]
    blur_sigma_range: Tuple[float, float]
    apply_prob: float


SEVERITY_PRESETS = {
    "light": SeverityParams(
        wb_gain_range=(0.90, 1.10),
        wb_bias_range=(-8.0, 8.0),
        gamma_range=(0.88, 1.15),
        vignette_strength=(0.05, 0.20),
        fov_radius_range=(0.94, 1.02),
        downscale_range=(0.75, 0.95),
        jpeg_quality_range=(65, 92),
        blur_sigma_range=(0.3, 0.8),
        apply_prob=0.5,
    ),
    "medium": SeverityParams(
        wb_gain_range=(0.82, 1.20),
        wb_bias_range=(-14.0, 14.0),
        gamma_range=(0.75, 1.35),
        vignette_strength=(0.12, 0.38),
        fov_radius_range=(0.88, 1.00),
        downscale_range=(0.55, 0.88),
        jpeg_quality_range=(45, 85),
        blur_sigma_range=(0.4, 1.3),
        apply_prob=0.7,
    ),
    "strong": SeverityParams(
        wb_gain_range=(0.72, 1.30),
        wb_bias_range=(-22.0, 22.0),
        gamma_range=(0.65, 1.55),
        vignette_strength=(0.20, 0.55),
        fov_radius_range=(0.82, 0.96),
        downscale_range=(0.40, 0.78),
        jpeg_quality_range=(30, 72),
        blur_sigma_range=(0.6, 1.9),
        apply_prob=0.85,
    ),
}


def apply_dihedral_d4(img: np.ndarray, k_rot: int, hflip: bool) -> np.ndarray:
    """Apply exact 90-degree rotation (k_rot in 0..3) and optional horizontal flip."""
    out = np.rot90(img, k=k_rot % 4)
    if hflip:
        out = np.ascontiguousarray(out[:, ::-1, :])
    else:
        out = np.ascontiguousarray(out)
    return out


class DeviceShiftAugmenter:
    """Simulates cross-vendor capsule endoscopy imaging shifts on RGB uint8 images."""

    def __init__(
        self,
        severity: str = "medium",
        deterministic_seed: Optional[int] = None,
    ) -> None:
        if severity not in SEVERITY_PRESETS:
            raise ValueError(
                f"Unknown severity {severity!r}. Choose from {list(SEVERITY_PRESETS)}"
            )
        self.severity = severity
        self.params = SEVERITY_PRESETS[severity]
        self._fixed_rng = random.Random(deterministic_seed) if deterministic_seed is not None else None

    @property
    def _rng(self):
        # In training, use worker-reseeded module-level `random` so workers & epochs never repeat
        return self._fixed_rng if self._fixed_rng is not None else random

    def _white_balance_and_color_temp(self, img: np.ndarray) -> np.ndarray:
        p = self.params
        rng = self._rng
        temp_shift = rng.uniform(-0.10, 0.10)
        gains = np.array(
            [
                rng.uniform(*p.wb_gain_range) * (1.0 + temp_shift),
                rng.uniform(*p.wb_gain_range),
                rng.uniform(*p.wb_gain_range) * (1.0 - temp_shift),
            ],
            dtype=np.float32,
        )
        biases = np.array(
            [rng.uniform(*p.wb_bias_range) for _ in range(3)], dtype=np.float32
        )
        out = img.astype(np.float32) * gains[None, None, :] + biases[None, None, :]
        return np.clip(out, 0, 255).astype(np.uint8)

    def _gamma_correction(self, img: np.ndarray) -> np.ndarray:
        gamma = self._rng.uniform(*self.params.gamma_range)
        inv_gamma = 1.0 / max(gamma, 1e-3)
        lut = np.array(
            [min(255, int(round(((i / 255.0) ** inv_gamma) * 255.0))) for i in range(256)],
            dtype=np.uint8,
        )
        return cv2.LUT(img, lut)

    def _vignette_and_fov_mask(self, img: np.ndarray) -> np.ndarray:
        rng = self._rng
        h, w = img.shape[:2]
        yy, xx = np.ogrid[:h, :w]
        cy = (h - 1) / 2.0 + rng.uniform(-0.03, 0.03) * h
        cx = (w - 1) / 2.0 + rng.uniform(-0.03, 0.03) * w
        max_r = np.sqrt((h / 2.0) ** 2 + (w / 2.0) ** 2)
        dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) / max(max_r, 1e-6)

        strength = rng.uniform(*self.params.vignette_strength)
        vignette = np.clip(1.0 - strength * (dist ** 2), 0.25, 1.0).astype(np.float32)

        fov_r = rng.uniform(*self.params.fov_radius_range)
        fov_mask = np.clip((fov_r - dist) / 0.04, 0.0, 1.0).astype(np.float32)

        out = img.astype(np.float32) * vignette[:, :, None] * fov_mask[:, :, None]
        return np.clip(out, 0, 255).astype(np.uint8)

    def _downscale_upscale(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        scale = self._rng.uniform(*self.params.downscale_range)
        nh, nw = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
        small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    def _jpeg_compression(self, img: np.ndarray) -> np.ndarray:
        quality = self._rng.randint(*self.params.jpeg_quality_range)
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        return np.asarray(Image.open(buf).convert("RGB"))

    def _blur(self, img: np.ndarray) -> np.ndarray:
        sigma = self._rng.uniform(*self.params.blur_sigma_range)
        ksize = int(2 * round(2 * sigma) + 1)
        ksize = max(3, min(ksize, 9))
        return cv2.GaussianBlur(img, (ksize, ksize), sigmaX=sigma)

    def __call__(self, img: np.ndarray) -> np.ndarray:
        out = img.copy()
        p = self.params.apply_prob
        rng = self._rng
        if rng.random() < p:
            out = self._white_balance_and_color_temp(out)
        if rng.random() < p:
            out = self._gamma_correction(out)
        if rng.random() < p * 0.85:
            out = self._vignette_and_fov_mask(out)
        if rng.random() < p * 0.7:
            out = self._downscale_upscale(out)
        if rng.random() < p * 0.7:
            out = self._jpeg_compression(out)
        if rng.random() < p * 0.5:
            out = self._blur(out)
        return out


def resize_and_normalize_to_chw(
    img_rgb: np.ndarray,
    img_size: int = 224,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> np.ndarray:
    """Resize RGB uint8 image to (img_size, img_size) and normalize to float32 CHW."""
    if img_rgb.shape[0] != img_size or img_rgb.shape[1] != img_size:
        img_rgb = cv2.resize(img_rgb, (img_size, img_size), interpolation=cv2.INTER_CUBIC)
    arr = img_rgb.astype(np.float32) / 255.0
    arr = (arr - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return np.transpose(arr, (2, 0, 1)).astype(np.float32)


class PairedWCETransform:
    """Produces aligned (teacher_view, student_view) float32 CHW arrays.

    Modes:
      - is_train=False, eval_device_shift=False: deterministic clean resize + normalize.
      - is_train=False, eval_device_shift=True: deterministic device-shifted validation
        (used for leakage-free teacher selection on Kvasir internal val without touching SEE-AI).
      - is_train=True:
          1. Sample one shared D4 geometric orientation (k_rot, hflip).
          2. If use_device_aug=False: both views are clean.
          3. If use_device_aug=True and asymmetric_views=True (E3/E4):
             teacher gets clean view, student gets device-shifted view.
          4. If use_device_aug=True and asymmetric_views=False (E1/E2):
             both teacher and student get the same device-shifted view.
    """

    def __init__(
        self,
        img_size: int = 224,
        is_train: bool = True,
        use_device_aug: bool = False,
        asymmetric_views: bool = False,
        severity: str = "medium",
        eval_device_shift: bool = False,
        deterministic_seed: Optional[int] = None,
    ) -> None:
        self.img_size = img_size
        self.is_train = is_train
        self.use_device_aug = use_device_aug
        self.asymmetric_views = asymmetric_views
        self.eval_device_shift = eval_device_shift
        self._fixed_rng = random.Random(deterministic_seed) if deterministic_seed is not None else None
        need_aug = (is_train and use_device_aug) or (not is_train and eval_device_shift)
        self.device_aug = (
            DeviceShiftAugmenter(severity=severity, deterministic_seed=deterministic_seed)
            if need_aug
            else None
        )

    def __call__(self, img_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if img_rgb.shape[0] != self.img_size or img_rgb.shape[1] != self.img_size:
            img_rgb = cv2.resize(img_rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_CUBIC)

        if not self.is_train:
            if self.eval_device_shift and self.device_aug is not None:
                shifted = self.device_aug(img_rgb)
                arr = resize_and_normalize_to_chw(shifted, self.img_size)
                return arr, arr
            clean = resize_and_normalize_to_chw(img_rgb, self.img_size)
            return clean, clean

        rng = self._fixed_rng if self._fixed_rng is not None else random
        k_rot = rng.randint(0, 3)
        hflip = rng.random() < 0.5
        geo = apply_dihedral_d4(img_rgb, k_rot=k_rot, hflip=hflip)

        if not self.use_device_aug or self.device_aug is None:
            t_arr = resize_and_normalize_to_chw(geo, self.img_size)
            return t_arr, t_arr

        shifted = self.device_aug(geo)
        s_arr = resize_and_normalize_to_chw(shifted, self.img_size)
        if self.asymmetric_views:
            t_arr = resize_and_normalize_to_chw(geo, self.img_size)
        else:
            t_arr = s_arr
        return t_arr, s_arr
