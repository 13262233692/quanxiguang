from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np

from quanxiguang import SLMConfig

logger = logging.getLogger(__name__)


class SLMController:
    def __init__(self, cfg: SLMConfig | None = None) -> None:
        self._cfg = cfg or SLMConfig()
        self._window = None
        self._screen = None
        self._geometry = None
        self._lut: Optional[np.ndarray] = None
        self._active = False

    @property
    def config(self) -> SLMConfig:
        return self._cfg

    @property
    def is_active(self) -> bool:
        return self._active

    def initialize(self, app=None) -> None:
        from PyQt6.QtWidgets import QApplication

        qapp = app or QApplication.instance()
        if qapp is None:
            raise RuntimeError("QApplication must exist before initializing SLM")

        screens = qapp.screens()
        if self._cfg.display_index >= len(screens):
            logger.warning(
                "Display index %d not found (available: %d). Using primary screen.",
                self._cfg.display_index,
                len(screens),
            )
            self._screen = qapp.primaryScreen()
        else:
            self._screen = screens[self._cfg.display_index]

        self._geometry = self._screen.geometry()
        logger.info(
            "SLM initialized: display %d, %dx%d at (%d,%d)",
            self._cfg.display_index,
            self._geometry.width(),
            self._geometry.height(),
            self._geometry.x(),
            self._geometry.y(),
        )

        if self._cfg.lut_path:
            self._load_lut(self._cfg.lut_path)

        self._active = True

    def _load_lut(self, path: str) -> None:
        p = Path(path)
        if not p.exists():
            logger.warning("LUT file not found: %s", p)
            return
        lut_data = np.loadtxt(p, dtype=np.uint8)
        if lut_data.shape == (256,):
            self._lut = lut_data
            logger.info("LUT loaded from %s", p)
        else:
            logger.warning("LUT must be 256 entries, got shape %s", lut_data.shape)

    def display_phase(self, phase: np.ndarray) -> None:
        if not self._active:
            logger.warning("SLM not initialized; skipping display")
            return

        from PyQt6.QtGui import QImage

        phase_uint8 = self._phase_to_display(phase)

        h, w = phase_uint8.shape
        qimg = QImage(phase_uint8.data, w, h, w, QImage.Format.Format_Grayscale8)
        self._show_on_screen(qimg)

    def display_blank(self) -> None:
        if not self._active:
            return

        from PyQt6.QtGui import QImage

        blank = np.zeros((self._geometry.height(), self._geometry.width()), dtype=np.uint8)
        h, w = blank.shape
        qimg = QImage(blank.data, w, h, w, QImage.Format.Format_Grayscale8)
        self._show_on_screen(qimg)

    def display_pattern(self, pattern: np.ndarray) -> None:
        if not self._active:
            return

        from PyQt6.QtGui import QImage

        if pattern.dtype != np.uint8:
            pattern = pattern.clip(0, 255).astype(np.uint8)

        if pattern.ndim == 2:
            h, w = pattern.shape
            qimg = QImage(pattern.data, w, h, w, QImage.Format.Format_Grayscale8)
        elif pattern.ndim == 3 and pattern.shape[2] == 3:
            h, w = pattern.shape[:2]
            qimg = QImage(pattern.data, w, h, 3 * w, QImage.Format.Format_RGB888)
        else:
            raise ValueError(f"Unsupported pattern shape: {pattern.shape}")

        self._show_on_screen(qimg)

    def _phase_to_display(self, phase: np.ndarray) -> np.ndarray:
        normalized = (phase + np.pi) / (2.0 * np.pi)
        display = (normalized * 255).clip(0, 255).astype(np.uint8)

        if self._lut is not None:
            display = self._lut[display]

        return display

    def _show_on_screen(self, qimg) -> None:
        from PyQt6.QtWidgets import QApplication

        if self._window is None:
            from PyQt6.QtWidgets import QLabel, QVBoxLayout, QWidget

            self._window = QWidget()
            self._window.setWindowTitle("SLM Output")
            self._window.setWindowFlags(
                self._window.windowFlags()
                | Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.WindowStaysOnTopHint
            )
            layout = QVBoxLayout(self._window)
            layout.setContentsMargins(0, 0, 0, 0)
            self._label = QLabel()
            self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(self._label)

            if self._geometry is not None:
                self._window.setGeometry(self._geometry)

        from PyQt6.QtCore import Qt

        pixmap = qimg.scaled(
            self._geometry.width(),
            self._geometry.height(),
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        self._label.setPixmap(pixmap)
        self._window.show()

    def close(self) -> None:
        if self._window is not None:
            self._window.close()
            self._window = None
        self._active = False
        logger.info("SLM controller closed")
