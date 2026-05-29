from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

from quanxiguang import CameraConfig

logger = logging.getLogger(__name__)


class CameraBackend(ABC):
    @abstractmethod
    def open(self) -> None: ...
    @abstractmethod
    def close(self) -> None: ...
    @abstractmethod
    def read_frame(self) -> Optional[np.ndarray]: ...
    @abstractmethod
    def is_opened(self) -> bool: ...


class OpenCVBackend(CameraBackend):
    def __init__(self, cfg: CameraConfig) -> None:
        self._cfg = cfg
        self._cap = None

    def open(self) -> None:
        import cv2

        self._cap = cv2.VideoCapture(self._cfg.device_index, cv2.CAP_DSHOW)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._cfg.frame_width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._cfg.frame_height)
        self._cap.set(cv2.CAP_PROP_FPS, self._cfg.fps)
        self._cap.set(cv2.CAP_PROP_EXPOSURE, self._cfg.exposure_us)
        self._cap.set(cv2.CAP_PROP_GAIN, self._cfg.gain)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera device {self._cfg.device_index}")
        logger.info("OpenCV camera opened (device=%d)", self._cfg.device_index)

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            logger.info("OpenCV camera closed")

    def read_frame(self) -> Optional[np.ndarray]:
        if self._cap is None or not self._cap.isOpened():
            return None
        ok, frame = self._cap.read()
        return frame if ok else None

    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()


class BaslerBackend(CameraBackend):
    def __init__(self, cfg: CameraConfig) -> None:
        self._cfg = cfg
        self._camera = None

    def open(self) -> None:
        from pypylon import pylon

        tl_factory = pylon.TlFactory.GetInstance()
        devices = tl_factory.EnumerateDevices()
        if not devices:
            raise RuntimeError("No Basler camera found")
        self._camera = pylon.InstantCamera()
        self._camera.Attach(tl_factory.CreateDevice(devices[0]))
        self._camera.Open()
        self._camera.ExposureTime.SetValue(self._cfg.exposure_us)
        self._camera.Gain.SetValue(self._cfg.gain)
        self._camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
        logger.info("Basler camera opened (%s)", devices[0].GetFriendlyName())

    def close(self) -> None:
        if self._camera is not None:
            self._camera.StopGrabbing()
            self._camera.Close()
            self._camera = None
            logger.info("Basler camera closed")

    def read_frame(self) -> Optional[np.ndarray]:
        if self._camera is None or not self._camera.IsGrabbing():
            return None
        from pypylon import pylon

        result = self._camera.RetrieveResult(1000, pylon.TimeoutHandling_ThrowException)
        if result.GrabSucceeded():
            frame = result.GetArray()
            result.Release()
            return frame
        result.Release()
        return None

    def is_opened(self) -> bool:
        return self._camera is not None and self._camera.IsOpen()


class SimulatedBackend(CameraBackend):
    def __init__(self, cfg: CameraConfig) -> None:
        self._cfg = cfg
        self._opened = False
        self._rng = np.random.default_rng(42)
        self._frame_count = 0

    def open(self) -> None:
        self._opened = True
        self._frame_count = 0
        logger.info("Simulated camera opened")

    def close(self) -> None:
        self._opened = False
        logger.info("Simulated camera closed")

    def read_frame(self) -> Optional[np.ndarray]:
        if not self._opened:
            return None
        h, w = self._cfg.frame_height, self._cfg.frame_width
        base = self._rng.integers(40, 80, size=(h, w), dtype=np.uint8)
        num_cells = self._rng.integers(3, 8)
        for _ in range(num_cells):
            cx = self._rng.integers(100, w - 100)
            cy = self._rng.integers(100, h - 100)
            rx = self._rng.integers(20, 60)
            ry = self._rng.integers(15, 50)
            yy, xx = np.ogrid[:h, :w]
            mask = ((xx - cx) ** 2) / rx**2 + ((yy - cy) ** 2) / ry**2 <= 1.0
            intensity = self._rng.integers(120, 220, dtype=np.uint8)
            base[mask] = intensity
        self._frame_count += 1
        return base

    def is_opened(self) -> bool:
        return self._opened


_BACKENDS = {
    "opencv": OpenCVBackend,
    "basler": BaslerBackend,
    "simulated": SimulatedBackend,
}


class Camera:
    def __init__(self, cfg: CameraConfig | None = None) -> None:
        self._cfg = cfg or CameraConfig()
        self._backend: CameraBackend | None = None
        self._fps_counter = 0
        self._fps_time = time.monotonic()
        self._current_fps = 0.0

    @property
    def config(self) -> CameraConfig:
        return self._cfg

    @property
    def current_fps(self) -> float:
        return self._current_fps

    def open(self) -> None:
        backend_cls = _BACKENDS.get(self._cfg.backend)
        if backend_cls is None:
            raise ValueError(
                f"Unknown backend '{self._cfg.backend}'. "
                f"Available: {list(_BACKENDS.keys())}"
            )
        self._backend = backend_cls(self._cfg)
        self._backend.open()

    def close(self) -> None:
        if self._backend is not None:
            self._backend.close()
            self._backend = None

    def read_frame(self) -> Optional[np.ndarray]:
        if self._backend is None:
            return None
        frame = self._backend.read_frame()
        if frame is not None:
            self._update_fps()
        return frame

    def is_opened(self) -> bool:
        return self._backend is not None and self._backend.is_opened()

    def _update_fps(self) -> None:
        self._fps_counter += 1
        now = time.monotonic()
        elapsed = now - self._fps_time
        if elapsed >= 1.0:
            self._current_fps = self._fps_counter / elapsed
            self._fps_counter = 0
            self._fps_time = now
