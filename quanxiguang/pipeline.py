from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Optional

import numpy as np

from quanxiguang import PipelineConfig
from quanxiguang.camera import Camera
from quanxiguang.feedback import FeedbackController
from quanxiguang.hologram import HologramEngine
from quanxiguang.inference import SegmentationInference
from quanxiguang.slm import SLMController

logger = logging.getLogger(__name__)


class PipelineState(Enum):
    IDLE = auto()
    RUNNING = auto()
    PAUSED = auto()
    ERROR = auto()


@dataclass
class PipelineResult:
    frame: Optional[np.ndarray] = None
    mask: Optional[np.ndarray] = None
    confidence: Optional[np.ndarray] = None
    targets: list = field(default_factory=list)
    phase: Optional[np.ndarray] = None
    camera_fps: float = 0.0
    inference_ms: float = 0.0
    hologram_ms: float = 0.0
    feedback_ms: float = 0.0
    total_ms: float = 0.0
    power_coeff: float = 0.0
    dff_values: dict = field(default_factory=dict)
    peak_flags: dict = field(default_factory=dict)
    error: Optional[str] = None


class Pipeline:
    def __init__(self, cfg: PipelineConfig | None = None) -> None:
        self._cfg = cfg or PipelineConfig()
        self._state = PipelineState.IDLE
        self._camera = Camera(self._cfg.camera)
        self._inference = SegmentationInference(self._cfg.model)
        self._hologram = HologramEngine(self._cfg.hologram)
        self._slm = SLMController(self._cfg.slm)
        self._feedback = FeedbackController(self._cfg.feedback)
        self._result_callbacks: list[Callable[[PipelineResult], None]] = []
        self._last_result: Optional[PipelineResult] = None
        self._frame_count = 0
        self._propagation_distance = 0.3
        self._start_time = 0.0

    @property
    def state(self) -> PipelineState:
        return self._state

    @property
    def camera(self) -> Camera:
        return self._camera

    @property
    def inference_engine(self) -> SegmentationInference:
        return self._inference

    @property
    def hologram_engine(self) -> HologramEngine:
        return self._hologram

    @property
    def slm(self) -> SLMController:
        return self._slm

    @property
    def feedback(self) -> FeedbackController:
        return self._feedback

    @property
    def last_result(self) -> Optional[PipelineResult]:
        return self._last_result

    @property
    def frame_count(self) -> int:
        return self._frame_count

    def add_callback(self, fn: Callable[[PipelineResult], None]) -> None:
        self._result_callbacks.append(fn)

    def remove_callback(self, fn: Callable[[PipelineResult], None]) -> None:
        self._result_callbacks.remove(fn)

    def initialize(self, app=None) -> None:
        logger.info("Initializing pipeline...")
        self._camera.open()
        self._inference.load_model()
        self._slm.initialize(app)
        logger.info("Pipeline initialized successfully")

    def shutdown(self) -> None:
        logger.info("Shutting down pipeline...")
        self._state = PipelineState.IDLE
        self._camera.close()
        self._slm.close()
        logger.info("Pipeline shut down")

    def start(self) -> None:
        if self._state == PipelineState.RUNNING:
            return
        self._state = PipelineState.RUNNING
        self._start_time = time.perf_counter()
        logger.info("Pipeline started")

    def pause(self) -> None:
        if self._state == PipelineState.RUNNING:
            self._state = PipelineState.PAUSED
            logger.info("Pipeline paused")

    def resume(self) -> None:
        if self._state == PipelineState.PAUSED:
            self._state = PipelineState.RUNNING
            logger.info("Pipeline resumed")

    def stop(self) -> None:
        self._state = PipelineState.IDLE
        self._slm.display_blank()
        self._feedback.reset()
        logger.info("Pipeline stopped")

    def step(self) -> PipelineResult:
        t_start = time.perf_counter()
        result = PipelineResult()

        try:
            frame = self._camera.read_frame()
            if frame is None:
                result.error = "Failed to read frame from camera"
                self._notify(result)
                return result
            result.frame = frame
            result.camera_fps = self._camera.current_fps

            mask, confidence = self._inference.predict(frame)
            result.mask = mask
            result.confidence = confidence
            result.inference_ms = self._inference.inference_time_ms

            targets = self._inference.extract_targets(mask, confidence)
            result.targets = targets

            t_feedback = time.perf_counter()
            timestamp = t_start - self._start_time if self._start_time > 0 else 0.0
            power_coeffs, dff_values, peak_flags = self._feedback.update(
                frame, targets, timestamp
            )
            result.feedback_ms = (time.perf_counter() - t_feedback) * 1000
            result.power_coeff = self._feedback.global_power_coeff
            result.dff_values = dff_values
            result.peak_flags = peak_flags

            toxic_ids = self._feedback.check_phototoxicity(targets)
            for tid in toxic_ids:
                for t in targets:
                    if t["id"] == tid:
                        t["phototoxicity_risk"] = True

            if targets:
                phase = self._hologram.compute_targets(
                    targets,
                    frame.shape[:2],
                    self._propagation_distance,
                    power_coeffs=power_coeffs,
                )
                result.phase = phase
                result.hologram_ms = self._hologram.compute_time_ms
                self._slm.display_phase(phase)
            else:
                self._slm.display_blank()

            self._frame_count += 1

        except Exception as e:
            result.error = str(e)
            self._state = PipelineState.ERROR
            logger.exception("Pipeline step error")

        result.total_ms = (time.perf_counter() - t_start) * 1000
        self._last_result = result
        self._notify(result)
        return result

    def _notify(self, result: PipelineResult) -> None:
        for fn in self._result_callbacks:
            try:
                fn(result)
            except Exception:
                logger.exception("Callback error")

    def set_propagation_distance(self, d: float) -> None:
        self._propagation_distance = d

    def run_single_target(self, target: dict, frame_shape: tuple[int, int]) -> PipelineResult:
        result = PipelineResult()
        t_start = time.perf_counter()

        try:
            phase = self._hologram.compute_targets(
                [target], frame_shape, self._propagation_distance
            )
            result.phase = phase
            result.hologram_ms = self._hologram.compute_time_ms
            self._slm.display_phase(phase)
        except Exception as e:
            result.error = str(e)
            logger.exception("Single target error")

        result.total_ms = (time.perf_counter() - t_start) * 1000
        return result
