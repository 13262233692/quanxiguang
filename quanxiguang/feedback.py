from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Optional

import numpy as np

from quanxiguang import FeedbackConfig

logger = logging.getLogger(__name__)


@dataclass
class FluorescenceReading:
    timestamp: float
    mean_intensity: float
    peak_intensity: float
    target_id: int
    roi_mean: float


class PIDController:
    def __init__(
        self,
        kp: float = 0.5,
        ki: float = 0.01,
        kd: float = 0.1,
        setpoint: float = 100.0,
        output_min: float = 0.0,
        output_max: float = 1.0,
        integral_window: int = 100,
    ) -> None:
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.setpoint = setpoint
        self.output_min = output_min
        self.output_max = output_max
        self._integral = 0.0
        self._prev_error = 0.0
        self._integral_window = integral_window
        self._error_history: Deque[float] = deque(maxlen=integral_window)

    def reset(self) -> None:
        self._integral = 0.0
        self._prev_error = 0.0
        self._error_history.clear()

    def step(self, measurement: float, dt: float = 0.033) -> float:
        error = self.setpoint - measurement
        self._error_history.append(error)

        self._integral = sum(self._error_history) / len(self._error_history) if self._error_history else 0.0

        derivative = (error - self._prev_error) / dt if dt > 0 else 0.0
        self._prev_error = error

        output = self.kp * error + self.ki * self._integral + self.kd * derivative
        output = max(self.output_min, min(self.output_max, output))

        return output


class PeakDetector:
    def __init__(
        self,
        window_size: int = 20,
        min_peak_height: float = 10.0,
        min_peak_distance: int = 5,
        baseline_alpha: float = 0.95,
    ) -> None:
        self._window_size = window_size
        self._min_peak_height = min_peak_height
        self._min_peak_distance = min_peak_distance
        self._baseline_alpha = baseline_alpha
        self._baseline: Optional[float] = None
        self._history: Deque[float] = deque(maxlen=window_size)
        self._peak_indices: Deque[int] = deque(maxlen=50)
        self._peak_values: Deque[float] = deque(maxlen=50)
        self._sample_count = 0
        self._last_peak_idx = -1

    def update(self, value: float) -> tuple[bool, float, float]:
        if self._baseline is None:
            self._baseline = value

        self._baseline = (
            self._baseline_alpha * self._baseline + (1 - self._baseline_alpha) * value
        )
        self._history.append(value)
        self._sample_count += 1

        dff = (value - self._baseline) / max(self._baseline, 1e-6) * 100.0

        is_peak = False
        if len(self._history) >= self._window_size:
            center = len(self._history) // 2
            center_val = self._history[center]
            window_list = list(self._history)
            is_local_max = center_val == max(window_list)
            above_threshold = (center_val - self._baseline) > self._min_peak_height
            far_enough = self._sample_count - self._last_peak_idx > self._min_peak_distance

            if is_local_max and above_threshold and far_enough:
                is_peak = True
                self._last_peak_idx = self._sample_count
                self._peak_indices.append(self._sample_count)
                self._peak_values.append(value)
                logger.info(
                    "Fluorescence peak detected: %.2f, ΔF/F=%.1f%%",
                    value,
                    dff,
                )

        return is_peak, dff, self._baseline

    @property
    def peak_count(self) -> int:
        return len(self._peak_indices)

    @property
    def recent_peaks(self) -> list[float]:
        return list(self._peak_values)


class TargetFluorescenceTracker:
    def __init__(self, target_id: int, config: FeedbackConfig) -> None:
        self.target_id = target_id
        self._config = config
        self._peak_detector = PeakDetector(
            window_size=config.peak_window_size,
            min_peak_height=config.min_peak_height,
            min_peak_distance=config.min_peak_distance,
            baseline_alpha=config.baseline_alpha,
        )
        self._pid = PIDController(
            kp=config.kp,
            ki=config.ki,
            kd=config.kd,
            setpoint=config.target_peak_intensity,
            output_min=config.min_power_coeff,
            output_max=config.max_power_coeff,
        )
        self._power_coeff = config.initial_power_coeff
        self._intensity_history: Deque[tuple[float, float]] = deque(maxlen=config.history_length)
        self._peak_count = 0
        self._last_update = 0.0

    def update(
        self,
        roi_mean: float,
        timestamp: float,
    ) -> tuple[float, bool, float]:
        dt = timestamp - self._last_update if self._last_update > 0 else 0.033
        self._last_update = timestamp

        is_peak, dff, baseline = self._peak_detector.update(roi_mean)
        self._intensity_history.append((timestamp, roi_mean))

        if is_peak:
            self._peak_count += 1
            if self._config.enable_feedback:
                self._power_coeff = self._pid.step(roi_mean, dt)
                logger.info(
                    "Target #%d: peak=%.2f, ΔF/F=%.1f%%, power_coeff=%.3f",
                    self.target_id,
                    roi_mean,
                    dff,
                    self._power_coeff,
                )

        return self._power_coeff, is_peak, dff

    @property
    def power_coeff(self) -> float:
        return self._power_coeff

    @property
    def peak_count(self) -> int:
        return self._peak_count

    @property
    def intensity_history(self) -> list[tuple[float, float]]:
        return list(self._intensity_history)

    def reset(self) -> None:
        self._peak_detector._baseline = None
        self._peak_detector._history.clear()
        self._peak_detector._peak_indices.clear()
        self._peak_detector._peak_values.clear()
        self._peak_detector._sample_count = 0
        self._peak_detector._last_peak_idx = -1
        self._pid.reset()
        self._power_coeff = self._config.initial_power_coeff
        self._intensity_history.clear()
        self._peak_count = 0
        self._last_update = 0.0


class FeedbackController:
    def __init__(self, config: FeedbackConfig | None = None) -> None:
        self._config = config or FeedbackConfig()
        self._trackers: dict[int, TargetFluorescenceTracker] = {}
        self._global_power_coeff: float = config.initial_power_coeff if config else 0.5
        self._global_peak_count = 0

    @property
    def config(self) -> FeedbackConfig:
        return self._config

    @config.setter
    def config(self, cfg: FeedbackConfig) -> None:
        self._config = cfg
        self._global_power_coeff = min(
            max(cfg.initial_power_coeff, cfg.min_power_coeff),
            cfg.max_power_coeff,
        )
        for tracker in self._trackers.values():
            tracker._config = cfg

    @property
    def global_power_coeff(self) -> float:
        return self._global_power_coeff

    @property
    def global_peak_count(self) -> int:
        return self._global_peak_count

    def get_tracker(self, target_id: int) -> Optional[TargetFluorescenceTracker]:
        return self._trackers.get(target_id)

    def get_all_trackers(self) -> dict[int, TargetFluorescenceTracker]:
        return dict(self._trackers)

    def update(
        self,
        frame: np.ndarray,
        targets: list[dict],
        timestamp: float,
    ) -> tuple[dict[int, float], dict[int, float], dict[int, float]]:
        gray = frame if frame.ndim == 2 else frame.mean(axis=2)

        power_coeffs: dict[int, float] = {}
        dff_values: dict[int, float] = {}
        peak_flags: dict[int, float] = {}

        current_ids = {t["id"] for t in targets}
        for tid in list(self._trackers.keys()):
            if tid not in current_ids:
                del self._trackers[tid]

        for t in targets:
            tid = t["id"]
            if tid not in self._trackers:
                self._trackers[tid] = TargetFluorescenceTracker(tid, self._config)

            mask = t.get("mask")
            if mask is None:
                ymin, ymax = t["bbox_ymin"], t["bbox_ymax"]
                xmin, xmax = t["bbox_xmin"], t["bbox_xmax"]
                h, w = gray.shape
                roi = gray[
                    max(0, ymin) : min(h, ymax + 1),
                    max(0, xmin) : min(w, xmax + 1),
                ]
                roi_mean = float(roi.mean()) if roi.size > 0 else 0.0
            else:
                roi = gray[mask]
                roi_mean = float(roi.mean()) if roi.size > 0 else 0.0

            tracker = self._trackers[tid]
            coeff, is_peak, dff = tracker.update(roi_mean, timestamp)

            if is_peak:
                self._global_peak_count += 1

            power_coeffs[tid] = coeff
            dff_values[tid] = dff
            peak_flags[tid] = 1.0 if is_peak else 0.0

        if self._trackers and self._config.enable_feedback:
            self._global_power_coeff = float(
                np.mean(list(power_coeffs.values()))
            )
        else:
            self._global_power_coeff = self._config.initial_power_coeff

        return power_coeffs, dff_values, peak_flags

    def get_power_coeff_for_targets(
        self,
        targets: list[dict],
    ) -> list[float]:
        coeffs = []
        for t in targets:
            tracker = self._trackers.get(t["id"])
            coeff = tracker.power_coeff if tracker else self._config.initial_power_coeff
            coeffs.append(coeff)
        return coeffs

    def apply_power_coeff(
        self,
        phase: np.ndarray,
        power_coeff: float,
    ) -> np.ndarray:
        if not self._config.enable_power_modulation:
            return phase

        clipped_coeff = float(
            np.clip(power_coeff, self._config.min_power_coeff, self._config.max_power_coeff)
        )

        modulation = np.sin(phase / 2.0) ** 2 * clipped_coeff + (1.0 - clipped_coeff) * 0.5
        modulated_phase = 2.0 * np.arcsin(np.clip(np.sqrt(modulation), -1.0, 1.0))

        return modulated_phase.astype(np.float64)

    def check_phototoxicity(self, targets: list[dict]) -> list[int]:
        toxic_targets: list[int] = []
        for t in targets:
            tracker = self._trackers.get(t["id"])
            if tracker is None:
                continue

            if tracker.peak_count >= self._config.max_peaks_before_reduction:
                toxic_targets.append(t["id"])
                logger.warning(
                    "Target #%d has fired %d times, reducing power to prevent phototoxicity",
                    t["id"],
                    tracker.peak_count,
                )

        return toxic_targets

    def reset(self) -> None:
        self._trackers.clear()
        self._global_power_coeff = self._config.initial_power_coeff
        self._global_peak_count = 0
        logger.info("Feedback controller reset")
