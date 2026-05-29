from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np

from quanxiguang import HologramConfig

logger = logging.getLogger(__name__)


def _build_slm_grid(w: int, h: int, pixel_pitch: float) -> tuple[np.ndarray, np.ndarray]:
    cx, cy = w / 2.0, h / 2.0
    x = (np.arange(w) - cx) * pixel_pitch
    y = (np.arange(h) - cy) * pixel_pitch
    xx, yy = np.meshgrid(x, y)
    return xx, yy


def _grating_phase(
    xx: np.ndarray,
    yy: np.ndarray,
    wavelength: float,
    kx: float,
    ky: float,
) -> np.ndarray:
    k = 2.0 * np.pi / wavelength
    return k * (kx * xx + ky * yy)


def _lens_phase(
    xx: np.ndarray,
    yy: np.ndarray,
    wavelength: float,
    focal_length: float,
) -> np.ndarray:
    k = 2.0 * np.pi / wavelength
    r2 = xx**2 + yy**2
    return -k * r2 / (2.0 * focal_length)


def gerchberg_saxton(
    target_amplitude: np.ndarray,
    slm_width: int,
    slm_height: int,
    iterations: int = 50,
    wavelength: float = 0.473e-6,
    pixel_pitch: float = 8e-6,
    propagation_distance: float = 0.3,
) -> np.ndarray:
    th, tw = target_amplitude.shape
    pad_h = (slm_height - th) // 2
    pad_w = (slm_width - tw) // 2

    if pad_h < 0 or pad_w < 0:
        target_amplitude = target_amplitude[:slm_height, :slm_width]
        pad_h, pad_w = 0, 0

    target_amp_norm = target_amplitude.astype(np.float64)
    amp_sum = target_amp_norm.sum()
    if amp_sum > 0:
        target_amp_norm /= amp_sum
    target_amp_norm = np.sqrt(target_amp_norm)

    padded = np.zeros((slm_height, slm_width), dtype=np.float64)
    padded[pad_h : pad_h + target_amp_norm.shape[0], pad_w : pad_w + target_amp_norm.shape[1]] = (
        target_amp_norm
    )

    k = 2.0 * np.pi / wavelength
    xx, yy = _build_slm_grid(slm_width, slm_height, pixel_pitch)
    transfer = np.exp(1j * k * propagation_distance) * np.exp(
        1j * k * (xx**2 + yy**2) / (2.0 * propagation_distance)
    )
    transfer_inv = np.conj(transfer)

    random_phase = np.random.default_rng().uniform(0, 2 * np.pi, (slm_height, slm_width))
    slm_field = padded * np.exp(1j * random_phase)

    for i in range(iterations):
        image_field = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(slm_field))) * transfer
        image_field = padded * np.exp(1j * np.angle(image_field))
        slm_field = (
            np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(image_field))) * transfer_inv
        )
        slm_field = np.exp(1j * np.angle(slm_field))

    phase = np.angle(slm_field)
    return phase


class HologramEngine:
    def __init__(self, cfg: HologramConfig | None = None) -> None:
        self._cfg = cfg or HologramConfig()
        self._wavelength_m = self._cfg.wavelength_um * 1e-6
        self._pixel_pitch_m = self._cfg.pixel_pitch_um * 1e-6
        self._xx: Optional[np.ndarray] = None
        self._yy: Optional[np.ndarray] = None
        self._compute_time_ms = 0.0
        self._propagation_distance = 0.3

    @property
    def config(self) -> HologramConfig:
        return self._cfg

    @property
    def compute_time_ms(self) -> float:
        return self._compute_time_ms

    def _ensure_grid(self) -> None:
        if self._xx is None:
            self._xx, self._yy = _build_slm_grid(
                self._cfg.slm_width, self._cfg.slm_height, self._pixel_pitch_m
            )

    def compute_targets(
        self,
        targets: list[dict],
        frame_shape: tuple[int, int],
        propagation_distance: float = 0.3,
        power_coeffs: Optional[dict[int, float]] = None,
    ) -> np.ndarray:
        t0 = time.perf_counter()
        self._propagation_distance = propagation_distance
        self._ensure_grid()

        target_amplitude = np.zeros(
            (self._cfg.slm_height, self._cfg.slm_width), dtype=np.float64
        )

        if not targets:
            self._compute_time_ms = (time.perf_counter() - t0) * 1000
            return np.zeros((self._cfg.slm_height, self._cfg.slm_width), dtype=np.float64)

        scale_y = self._cfg.slm_height / frame_shape[0]
        scale_x = self._cfg.slm_width / frame_shape[1]

        for t in targets:
            cx_s = int(t["center_x"] * scale_x)
            cy_s = int(t["center_y"] * scale_y)
            radius = max(3, int(np.sqrt(t["pixel_count"] / np.pi) * min(scale_x, scale_y) * 0.3))
            yy, xx = np.ogrid[
                max(0, cy_s - radius) : min(self._cfg.slm_height, cy_s + radius + 1),
                max(0, cx_s - radius) : min(self._cfg.slm_width, cx_s + radius + 1),
            ]
            mask = (xx - cx_s) ** 2 + (yy - cy_s) ** 2 <= radius**2
            weight = t.get("confidence", 1.0)
            if power_coeffs is not None:
                power = power_coeffs.get(t["id"], 1.0)
                weight *= power
            if t.get("phototoxicity_risk", False):
                weight *= 0.3
                logger.warning("Target #%d power reduced to 30%% due to phototoxicity risk", t["id"])
            target_amplitude[
                max(0, cy_s - radius) : min(self._cfg.slm_height, cy_s + radius + 1),
                max(0, cx_s - radius) : min(self._cfg.slm_width, cx_s + radius + 1),
            ][mask] += weight

        phase = gerchberg_saxton(
            target_amplitude,
            self._cfg.slm_width,
            self._cfg.slm_height,
            iterations=self._cfg.gs_iterations,
            wavelength=self._wavelength_m,
            pixel_pitch=self._pixel_pitch_m,
            propagation_distance=propagation_distance,
        )

        self._compute_time_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            "Hologram computed: %d targets, %.1f ms",
            len(targets),
            self._compute_time_ms,
        )
        return phase

    def phase_to_uint8(self, phase: np.ndarray) -> np.ndarray:
        normalized = (phase + np.pi) / (2.0 * np.pi)
        return (normalized * 255).clip(0, 255).astype(np.uint8)

    def compute_blazed_grating(
        self,
        kx: float = 0.0,
        ky: float = 0.0,
    ) -> np.ndarray:
        self._ensure_grid()
        phase = _grating_phase(self._xx, self._yy, self._wavelength_m, kx, ky)
        return phase

    def compute_focusing_lens(
        self,
        focal_length: float,
        kx: float = 0.0,
        ky: float = 0.0,
    ) -> np.ndarray:
        self._ensure_grid()
        phase = _lens_phase(self._xx, self._yy, self._wavelength_m, focal_length)
        if kx != 0 or ky != 0:
            phase += _grating_phase(self._xx, self._yy, self._wavelength_m, kx, ky)
        return phase
