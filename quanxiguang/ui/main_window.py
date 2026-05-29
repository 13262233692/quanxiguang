from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from quanxiguang import (
    CameraConfig,
    FeedbackConfig,
    HologramConfig,
    ModelConfig,
    PipelineConfig,
    SLMConfig,
)
from quanxiguang.pipeline import Pipeline, PipelineResult, PipelineState

logger = logging.getLogger(__name__)


class VideoWidget(QWidget):
    clicked = pyqtSignal(int, int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._pixmap = QPixmap()
        self._overlay: Optional[np.ndarray] = None
        self._targets: list = []
        self.setMinimumSize(640, 480)

    def set_frame(self, frame: np.ndarray) -> None:
        if frame is None:
            return
        if frame.ndim == 2:
            h, w = frame.shape
            qimg = QImage(frame.data, w, h, w, QImage.Format.Format_Grayscale8)
        else:
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
        self._pixmap = QPixmap.fromImage(qimg)
        self.update()

    def set_overlay(self, mask: np.ndarray, targets: list) -> None:
        self._overlay = mask
        self._targets = targets
        self.update()

    def paintEvent(self, event) -> None:
        from PyQt6.QtGui import QPainter, QPen

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        if not self._pixmap.isNull():
            scaled = self._pixmap.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.FastTransformation,
            )
            x = (self.width() - scaled.width()) // 2
            y = (self.height() - scaled.height()) // 2
            painter.drawPixmap(x, y, scaled)

            if self._overlay is not None and self._overlay.any():
                overlay_img = np.zeros(
                    (*self._overlay.shape, 4), dtype=np.uint8
                )
                overlay_img[self._overlay > 0] = [0, 255, 0, 80]
                h, w = overlay_img.shape[:2]
                qimg = QImage(
                    overlay_img.data, w, h, 4 * w, QImage.Format.Format_RGBA8888
                )
                overlay_pm = QPixmap.fromImage(qimg).scaled(
                    scaled.size(),
                    Qt.AspectRatioMode.IgnoreAspectRatio,
                    Qt.TransformationMode.FastTransformation,
                )
                painter.drawPixmap(x, y, overlay_pm)

            scale_x = scaled.width() / self._pixmap.width() if not self._pixmap.isNull() else 1
            scale_y = scaled.height() / self._pixmap.height() if not self._pixmap.isNull() else 1

            pen = QPen(Qt.GlobalColor.red, 2)
            painter.setPen(pen)
            for t in self._targets:
                cx = int(x + t["center_x"] * scale_x)
                cy = int(y + t["center_y"] * scale_y)
                r = max(4, int(np.sqrt(t["pixel_count"] / np.pi) * min(scale_x, scale_y) * 0.5))
                painter.drawEllipse(cx - r, cy - r, 2 * r, 2 * r)
                painter.drawText(cx + r + 4, cy, f"#{t['id']} ({t['confidence']:.2f})")

        painter.end()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and not self._pixmap.isNull():
            scaled = self._pixmap.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.FastTransformation,
            )
            x_off = (self.width() - scaled.width()) // 2
            y_off = (self.height() - scaled.height()) // 2
            img_x = int((event.position().x() - x_off) / scaled.width() * self._pixmap.width())
            img_y = int((event.position().y() - y_off) / scaled.height() * self._pixmap.height())
            self.clicked.emit(img_x, img_y)


class PhaseWidget(pg.ImageView):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Phase Hologram")
        self.ui.histogram.hide()
        self.ui.roiBtn.hide()
        self.ui.menuBtn.hide()

    def set_phase(self, phase: np.ndarray) -> None:
        if phase is None:
            return
        display = (phase + np.pi) / (2.0 * np.pi)
        self.setImage(display)


class MainWindow(QWidget):
    def __init__(self, cfg: PipelineConfig | None = None, parent=None) -> None:
        super().__init__(parent)
        self._cfg = cfg or PipelineConfig()
        self._pipeline = Pipeline(self._cfg)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._on_timer)

        self._fluorescence_history: list[float] = []
        self._dff_history: list[float] = []
        self._power_history: list[float] = []
        self._time_history: list[float] = []
        self._max_history = 500
        self._peak_markers: list[float] = []

        self._init_ui()
        self._connect_signals()

    def _init_ui(self) -> None:
        self.setWindowTitle("全息光刺激系统 - QuanXiGuang")
        self.setMinimumSize(1600, 1000)

        main_layout = QHBoxLayout(self)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(splitter)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(4, 4, 4, 4)

        video_group = QGroupBox("显微镜实时影像")
        video_layout = QVBoxLayout(video_group)
        self._video_widget = VideoWidget()
        video_layout.addWidget(self._video_widget)
        left_layout.addWidget(video_group, stretch=3)

        phase_group = QGroupBox("全息相位图")
        phase_layout = QVBoxLayout(phase_group)
        self._phase_widget = PhaseWidget()
        phase_layout.addWidget(self._phase_widget)
        left_layout.addWidget(phase_group, stretch=2)

        traces_group = QGroupBox("荧光信号监控")
        traces_layout = QVBoxLayout(traces_group)
        self._fluorescence_plot = pg.PlotWidget(title="钙荧光强度")
        self._fluorescence_plot.setLabel("left", "强度")
        self._fluorescence_plot.setLabel("bottom", "时间 (s)")
        self._fluorescence_plot.addLegend()
        self._fluorescence_curve = self._fluorescence_plot.plot(
            pen=pg.mkPen(color=(70, 130, 255)), name="Fluorescence"
        )
        self._dff_curve = self._fluorescence_plot.plot(
            pen=pg.mkPen(color=(255, 140, 0)), name="ΔF/F (%)"
        )
        self._peak_scatter = pg.ScatterPlotItem(
            pen=pg.mkPen(None), brush=pg.mkBrush(color=(255, 0, 0)), size=10, name="Spike"
        )
        self._fluorescence_plot.addItem(self._peak_scatter)
        traces_layout.addWidget(self._fluorescence_plot)

        self._power_plot = pg.PlotWidget(title="激光功率系数")
        self._power_plot.setLabel("left", "功率系数")
        self._power_plot.setLabel("bottom", "时间 (s)")
        self._power_curve = self._power_plot.plot(
            pen=pg.mkPen(color=(50, 200, 75)), name="Power Coeff"
        )
        self._power_plot.setYRange(0, 1.05)
        traces_layout.addWidget(self._power_plot)

        left_layout.addWidget(traces_group, stretch=3)

        splitter.addWidget(left_panel)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(4, 4, 4, 4)

        ctrl_group = QGroupBox("控制面板")
        ctrl_layout = QVBoxLayout(ctrl_group)

        btn_row = QHBoxLayout()
        self._btn_init = QPushButton("初始化")
        self._btn_start = QPushButton("启动")
        self._btn_pause = QPushButton("暂停")
        self._btn_stop = QPushButton("停止")
        self._btn_single = QPushButton("单步执行")
        for btn in [self._btn_init, self._btn_start, self._btn_pause, self._btn_stop, self._btn_single]:
            btn.setMinimumHeight(36)
            btn_row.addWidget(btn)
        ctrl_layout.addLayout(btn_row)

        self._btn_start.setEnabled(False)
        self._btn_pause.setEnabled(False)
        self._btn_stop.setEnabled(False)
        self._btn_single.setEnabled(False)

        ctrl_layout.addWidget(self._create_camera_controls())
        ctrl_layout.addWidget(self._create_model_controls())
        ctrl_layout.addWidget(self._create_hologram_controls())
        ctrl_layout.addWidget(self._create_slm_controls())
        ctrl_layout.addWidget(self._create_feedback_controls())

        right_layout.addWidget(ctrl_group, stretch=4)

        status_group = QGroupBox("状态监控")
        status_layout = QVBoxLayout(status_group)
        self._lbl_fps = QLabel("相机 FPS: --")
        self._lbl_inference = QLabel("推理耗时: -- ms")
        self._lbl_hologram = QLabel("全息耗时: -- ms")
        self._lbl_feedback = QLabel("反馈耗时: -- ms")
        self._lbl_total = QLabel("总耗时: -- ms")
        self._lbl_targets = QLabel("目标神经元: 0")
        self._lbl_power = QLabel("激光功率系数: --")
        self._lbl_peaks = QLabel("累计峰数: 0")
        self._lbl_state = QLabel("状态: IDLE")
        for lbl in [
            self._lbl_fps, self._lbl_inference, self._lbl_hologram,
            self._lbl_feedback, self._lbl_total, self._lbl_targets,
            self._lbl_power, self._lbl_peaks, self._lbl_state,
        ]:
            status_layout.addWidget(lbl)
        right_layout.addWidget(status_group, stretch=2)

        splitter.addWidget(right_panel)
        splitter.setSizes([1000, 600])

    def _create_camera_controls(self) -> QGroupBox:
        group = QGroupBox("相机设置")
        layout = QVBoxLayout(group)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("后端:"))
        self._combo_backend = QComboBox()
        self._combo_backend.addItems(["opencv", "basler", "simulated"])
        self._combo_backend.setCurrentText(self._cfg.camera.backend)
        row1.addWidget(self._combo_backend)
        layout.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("设备号:"))
        self._spin_device = QSpinBox()
        self._spin_device.setRange(0, 99)
        self._spin_device.setValue(self._cfg.camera.device_index)
        row2.addWidget(self._spin_device)
        layout.addLayout(row2)

        row3 = QHBoxLayout()
        row3.addWidget(QLabel("曝光(μs):"))
        self._spin_exposure = QSpinBox()
        self._spin_exposure.setRange(10, 1000000)
        self._spin_exposure.setValue(self._cfg.camera.exposure_us)
        self._spin_exposure.setSingleStep(1000)
        row3.addWidget(self._spin_exposure)
        layout.addLayout(row3)

        row4 = QHBoxLayout()
        row4.addWidget(QLabel("增益:"))
        self._spin_gain = QDoubleSpinBox()
        self._spin_gain.setRange(0.0, 100.0)
        self._spin_gain.setValue(self._cfg.camera.gain)
        self._spin_gain.setSingleStep(0.5)
        row4.addWidget(self._spin_gain)
        layout.addLayout(row4)

        return group

    def _create_model_controls(self) -> QGroupBox:
        group = QGroupBox("模型设置")
        layout = QVBoxLayout(group)

        row1 = QHBoxLayout()
        self._btn_load_model = QPushButton("加载模型...")
        self._lbl_model_path = QLabel("未加载")
        row1.addWidget(self._btn_load_model)
        row1.addWidget(self._lbl_model_path, stretch=1)
        layout.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("置信度阈值:"))
        self._spin_threshold = QDoubleSpinBox()
        self._spin_threshold.setRange(0.0, 1.0)
        self._spin_threshold.setValue(self._cfg.model.score_threshold)
        self._spin_threshold.setSingleStep(0.05)
        self._spin_threshold.setDecimals(2)
        row2.addWidget(self._spin_threshold)
        layout.addLayout(row2)

        row3 = QHBoxLayout()
        row3.addWidget(QLabel("计算设备:"))
        self._combo_device = QComboBox()
        self._combo_device.addItems(["cuda", "cpu"])
        self._combo_device.setCurrentText(self._cfg.model.device)
        row3.addWidget(self._combo_device)
        layout.addLayout(row3)

        return group

    def _create_hologram_controls(self) -> QGroupBox:
        group = QGroupBox("全息设置")
        layout = QVBoxLayout(group)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("GS迭代次数:"))
        self._spin_gs_iter = QSpinBox()
        self._spin_gs_iter.setRange(1, 500)
        self._spin_gs_iter.setValue(self._cfg.hologram.gs_iterations)
        row1.addWidget(self._spin_gs_iter)
        layout.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("传播距离(m):"))
        self._spin_prop_dist = QDoubleSpinBox()
        self._spin_prop_dist.setRange(0.01, 10.0)
        self._spin_prop_dist.setValue(0.3)
        self._spin_prop_dist.setSingleStep(0.05)
        self._spin_prop_dist.setDecimals(3)
        row2.addWidget(self._spin_prop_dist)
        layout.addLayout(row2)

        row3 = QHBoxLayout()
        row3.addWidget(QLabel("波长(μm):"))
        self._spin_wavelength = QDoubleSpinBox()
        self._spin_wavelength.setRange(0.3, 1.1)
        self._spin_wavelength.setValue(self._cfg.hologram.wavelength_um)
        self._spin_wavelength.setSingleStep(0.01)
        self._spin_wavelength.setDecimals(3)
        row3.addWidget(self._spin_wavelength)
        layout.addLayout(row3)

        row4 = QHBoxLayout()
        row4.addWidget(QLabel("像元间距(μm):"))
        self._spin_pixel_pitch = QDoubleSpinBox()
        self._spin_pixel_pitch.setRange(1.0, 50.0)
        self._spin_pixel_pitch.setValue(self._cfg.hologram.pixel_pitch_um)
        self._spin_pixel_pitch.setSingleStep(0.5)
        self._spin_pixel_pitch.setDecimals(1)
        row4.addWidget(self._spin_pixel_pitch)
        layout.addLayout(row4)

        return group

    def _create_slm_controls(self) -> QGroupBox:
        group = QGroupBox("SLM 设置")
        layout = QVBoxLayout(group)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("显示器序号:"))
        self._spin_display = QSpinBox()
        self._spin_display.setRange(0, 9)
        self._spin_display.setValue(self._cfg.slm.display_index)
        row1.addWidget(self._spin_display)
        layout.addLayout(row1)

        row2 = QHBoxLayout()
        self._btn_blank = QPushButton("清空SLM")
        self._btn_load_lut = QPushButton("加载LUT...")
        row2.addWidget(self._btn_blank)
        row2.addWidget(self._btn_load_lut)
        layout.addLayout(row2)

        return group

    def _create_feedback_controls(self) -> QGroupBox:
        group = QGroupBox("闭环反馈控制")
        layout = QVBoxLayout(group)

        row0 = QHBoxLayout()
        self._chk_enable_feedback = QCheckBox("启用荧光反馈")
        self._chk_enable_feedback.setChecked(self._cfg.feedback.enable_feedback)
        row0.addWidget(self._chk_enable_feedback)
        layout.addLayout(row0)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("目标峰值强度:"))
        self._spin_target_intensity = QDoubleSpinBox()
        self._spin_target_intensity.setRange(10.0, 500.0)
        self._spin_target_intensity.setValue(self._cfg.feedback.target_peak_intensity)
        self._spin_target_intensity.setSingleStep(5.0)
        row1.addWidget(self._spin_target_intensity)
        layout.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Kp:"))
        self._spin_kp = QDoubleSpinBox()
        self._spin_kp.setRange(0.0, 2.0)
        self._spin_kp.setValue(self._cfg.feedback.kp)
        self._spin_kp.setSingleStep(0.05)
        self._spin_kp.setDecimals(3)
        row2.addWidget(self._spin_kp)
        row2.addWidget(QLabel("Ki:"))
        self._spin_ki = QDoubleSpinBox()
        self._spin_ki.setRange(0.0, 0.5)
        self._spin_ki.setValue(self._cfg.feedback.ki)
        self._spin_ki.setSingleStep(0.01)
        self._spin_ki.setDecimals(3)
        row2.addWidget(self._spin_ki)
        layout.addLayout(row2)

        row3 = QHBoxLayout()
        row3.addWidget(QLabel("Kd:"))
        self._spin_kd = QDoubleSpinBox()
        self._spin_kd.setRange(0.0, 0.5)
        self._spin_kd.setValue(self._cfg.feedback.kd)
        self._spin_kd.setSingleStep(0.01)
        self._spin_kd.setDecimals(3)
        row3.addWidget(self._spin_kd)
        row3.addWidget(QLabel("功率系数:"))
        self._spin_initial_power = QDoubleSpinBox()
        self._spin_initial_power.setRange(0.05, 1.0)
        self._spin_initial_power.setValue(self._cfg.feedback.initial_power_coeff)
        self._spin_initial_power.setSingleStep(0.05)
        self._spin_initial_power.setDecimals(2)
        row3.addWidget(self._spin_initial_power)
        layout.addLayout(row3)

        row4 = QHBoxLayout()
        row4.addWidget(QLabel("最小功率:"))
        self._spin_min_power = QDoubleSpinBox()
        self._spin_min_power.setRange(0.01, 1.0)
        self._spin_min_power.setValue(self._cfg.feedback.min_power_coeff)
        self._spin_min_power.setSingleStep(0.05)
        self._spin_min_power.setDecimals(2)
        row4.addWidget(self._spin_min_power)
        row4.addWidget(QLabel("最大功率:"))
        self._spin_max_power = QDoubleSpinBox()
        self._spin_max_power.setRange(0.01, 1.0)
        self._spin_max_power.setValue(self._cfg.feedback.max_power_coeff)
        self._spin_max_power.setSingleStep(0.05)
        self._spin_max_power.setDecimals(2)
        row4.addWidget(self._spin_max_power)
        layout.addLayout(row4)

        row5 = QHBoxLayout()
        self._btn_reset_feedback = QPushButton("重置反馈控制器")
        self._btn_reset_feedback.clicked.connect(self._on_reset_feedback)
        row5.addWidget(self._btn_reset_feedback)
        layout.addLayout(row5)

        return group

    def _connect_signals(self) -> None:
        self._btn_init.clicked.connect(self._on_init)
        self._btn_start.clicked.connect(self._on_start)
        self._btn_pause.clicked.connect(self._on_pause)
        self._btn_stop.clicked.connect(self._on_stop)
        self._btn_single.clicked.connect(self._on_single_step)
        self._btn_load_model.clicked.connect(self._on_load_model)
        self._btn_blank.clicked.connect(self._on_blank_slm)
        self._btn_load_lut.clicked.connect(self._on_load_lut)
        self._spin_threshold.valueChanged.connect(self._on_threshold_changed)
        self._spin_gs_iter.valueChanged.connect(self._on_gs_iter_changed)
        self._spin_prop_dist.valueChanged.connect(self._on_prop_dist_changed)
        self._combo_device.currentTextChanged.connect(self._on_device_changed)
        self._video_widget.clicked.connect(self._on_video_clicked)
        self._chk_enable_feedback.stateChanged.connect(self._on_feedback_enabled_changed)
        self._spin_target_intensity.valueChanged.connect(self._on_target_intensity_changed)
        self._spin_kp.valueChanged.connect(self._on_pid_params_changed)
        self._spin_ki.valueChanged.connect(self._on_pid_params_changed)
        self._spin_kd.valueChanged.connect(self._on_pid_params_changed)
        self._spin_initial_power.valueChanged.connect(self._on_power_bounds_changed)
        self._spin_min_power.valueChanged.connect(self._on_power_bounds_changed)
        self._spin_max_power.valueChanged.connect(self._on_power_bounds_changed)

    def _on_init(self) -> None:
        try:
            self._apply_config()
            self._pipeline.initialize(app=None)
            self._btn_init.setEnabled(False)
            self._btn_start.setEnabled(True)
            self._btn_single.setEnabled(True)
            self._update_state_label(PipelineState.IDLE)
        except Exception as e:
            logger.exception("Initialization failed")
            self._lbl_state.setText(f"状态: ERROR - {e}")

    def _on_start(self) -> None:
        self._pipeline.start()
        interval = self._cfg.loop_interval_ms
        self._timer.start(interval)
        self._btn_start.setEnabled(False)
        self._btn_pause.setEnabled(True)
        self._btn_stop.setEnabled(True)
        self._btn_single.setEnabled(False)
        self._update_state_label(PipelineState.RUNNING)

    def _on_pause(self) -> None:
        self._pipeline.pause()
        self._timer.stop()
        self._btn_start.setEnabled(True)
        self._btn_pause.setEnabled(False)
        self._btn_single.setEnabled(True)
        self._update_state_label(PipelineState.PAUSED)

    def _on_stop(self) -> None:
        self._pipeline.stop()
        self._timer.stop()
        self._btn_start.setEnabled(True)
        self._btn_pause.setEnabled(False)
        self._btn_stop.setEnabled(False)
        self._btn_single.setEnabled(True)
        self._update_state_label(PipelineState.IDLE)

    def _on_single_step(self) -> None:
        result = self._pipeline.step()
        self._display_result(result)

    def _on_timer(self) -> None:
        if self._pipeline.state == PipelineState.RUNNING:
            result = self._pipeline.step()
            self._display_result(result)

    def _on_load_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择模型文件", "", "PyTorch模型 (*.pt *.pth);;所有文件 (*)"
        )
        if path:
            try:
                self._pipeline.inference_engine.load_model(path)
                self._lbl_model_path.setText(path.split("/")[-1])
                self._cfg.model.model_path = path
            except Exception as e:
                logger.exception("Failed to load model")
                self._lbl_model_path.setText(f"加载失败: {e}")

    def _on_blank_slm(self) -> None:
        self._pipeline.slm.display_blank()

    def _on_load_lut(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择LUT文件", "", "LUT文件 (*.txt *.csv);;所有文件 (*)"
        )
        if path:
            self._pipeline.slm._load_lut(path)

    def _on_threshold_changed(self, val: float) -> None:
        self._pipeline.inference_engine.config.score_threshold = val

    def _on_gs_iter_changed(self, val: int) -> None:
        self._pipeline.hologram_engine.config.gs_iterations = val

    def _on_prop_dist_changed(self, val: float) -> None:
        self._pipeline.set_propagation_distance(val)

    def _on_device_changed(self, text: str) -> None:
        self._pipeline.inference_engine._device = __import__("torch").device(text)

    def _on_video_clicked(self, x: int, y: int) -> None:
        logger.info("Clicked at (%d, %d)", x, y)
        result = self._pipeline.last_result
        if result and result.targets:
            for t in result.targets:
                dist = np.sqrt((t["center_x"] - x) ** 2 + (t["center_y"] - y) ** 2)
                if dist < 30:
                    logger.info("Selected target #%d", t["id"])
                    if result.frame is not None:
                        self._pipeline.run_single_target(t, result.frame.shape[:2])
                    break

    def _apply_config(self) -> None:
        self._cfg.camera.backend = self._combo_backend.currentText()
        self._cfg.camera.device_index = self._spin_device.value()
        self._cfg.camera.exposure_us = self._spin_exposure.value()
        self._cfg.camera.gain = self._spin_gain.value()
        self._cfg.model.score_threshold = self._spin_threshold.value()
        self._cfg.model.device = self._combo_device.currentText()
        self._cfg.hologram.gs_iterations = self._spin_gs_iter.value()
        self._cfg.hologram.wavelength_um = self._spin_wavelength.value()
        self._cfg.hologram.pixel_pitch_um = self._spin_pixel_pitch.value()
        self._cfg.slm.display_index = self._spin_display.value()
        self._cfg.feedback.enable_feedback = self._chk_enable_feedback.isChecked()
        self._cfg.feedback.target_peak_intensity = self._spin_target_intensity.value()
        self._cfg.feedback.kp = self._spin_kp.value()
        self._cfg.feedback.ki = self._spin_ki.value()
        self._cfg.feedback.kd = self._spin_kd.value()
        self._cfg.feedback.initial_power_coeff = self._spin_initial_power.value()
        self._cfg.feedback.min_power_coeff = self._spin_min_power.value()
        self._cfg.feedback.max_power_coeff = self._spin_max_power.value()

    def _display_result(self, result: PipelineResult) -> None:
        if result.frame is not None:
            self._video_widget.set_frame(result.frame)
        if result.mask is not None:
            self._video_widget.set_overlay(result.mask, result.targets)
        if result.phase is not None:
            self._phase_widget.set_phase(result.phase)
        self._lbl_fps.setText(f"相机 FPS: {result.camera_fps:.1f}")
        self._lbl_inference.setText(f"推理耗时: {result.inference_ms:.1f} ms")
        self._lbl_hologram.setText(f"全息耗时: {result.hologram_ms:.1f} ms")
        self._lbl_feedback.setText(f"反馈耗时: {result.feedback_ms:.1f} ms")
        self._lbl_total.setText(f"总耗时: {result.total_ms:.1f} ms")
        self._lbl_targets.setText(f"目标神经元: {len(result.targets)}")
        self._lbl_power.setText(f"激光功率系数: {result.power_coeff:.3f}")
        self._lbl_peaks.setText(f"累计峰数: {self._pipeline.feedback.global_peak_count}")
        if result.error:
            self._lbl_state.setText(f"状态: ERROR - {result.error}")

        t = len(self._time_history) * 0.033
        self._time_history.append(t)

        if result.targets:
            mean_intensity = 0.0
            mean_dff = 0.0
            for tid, dff in result.dff_values.items():
                tracker = self._pipeline.feedback.get_tracker(tid)
                if tracker is not None and tracker.intensity_history:
                    mean_intensity += tracker.intensity_history[-1][1]
                    mean_dff += dff
            mean_intensity /= max(1, len(result.dff_values))
            mean_dff /= max(1, len(result.dff_values))
            self._fluorescence_history.append(mean_intensity)
            self._dff_history.append(mean_dff)

            for tid, peak in result.peak_flags.items():
                if peak > 0.5:
                    self._peak_markers.append(t)
        else:
            self._fluorescence_history.append(0.0)
            self._dff_history.append(0.0)

        self._power_history.append(result.power_coeff)

        if len(self._time_history) > self._max_history:
            self._time_history.pop(0)
            self._fluorescence_history.pop(0)
            self._dff_history.pop(0)
            self._power_history.pop(0)
            self._peak_markers = [p for p in self._peak_markers if p >= self._time_history[0]]

        if len(self._time_history) > 2:
            self._fluorescence_curve.setData(self._time_history, self._fluorescence_history)
            self._dff_curve.setData(self._time_history, self._dff_history)
            if self._peak_markers:
                peak_heights = [
                    self._fluorescence_history[min(len(self._fluorescence_history) - 1, int(p / 0.033))]
                    for p in self._peak_markers
                ]
                self._peak_scatter.setData(pos=list(zip(self._peak_markers, peak_heights)))
            self._power_curve.setData(self._time_history, self._power_history)

    def _on_feedback_enabled_changed(self, state: int) -> None:
        enabled = state == Qt.CheckState.Checked.value
        self._cfg.feedback.enable_feedback = enabled
        self._pipeline.feedback.config = self._cfg.feedback
        logger.info("Feedback control %s", "enabled" if enabled else "disabled")

    def _on_target_intensity_changed(self, val: float) -> None:
        self._cfg.feedback.target_peak_intensity = val
        self._pipeline.feedback.config = self._cfg.feedback

    def _on_pid_params_changed(self) -> None:
        self._cfg.feedback.kp = self._spin_kp.value()
        self._cfg.feedback.ki = self._spin_ki.value()
        self._cfg.feedback.kd = self._spin_kd.value()
        self._pipeline.feedback.config = self._cfg.feedback

    def _on_power_bounds_changed(self) -> None:
        self._cfg.feedback.initial_power_coeff = self._spin_initial_power.value()
        self._cfg.feedback.min_power_coeff = self._spin_min_power.value()
        self._cfg.feedback.max_power_coeff = self._spin_max_power.value()
        self._pipeline.feedback.config = self._cfg.feedback

    def _on_reset_feedback(self) -> None:
        self._pipeline.feedback.reset()
        self._fluorescence_history.clear()
        self._dff_history.clear()
        self._power_history.clear()
        self._time_history.clear()
        self._peak_markers.clear()
        logger.info("Feedback controller reset from UI")

    def _update_state_label(self, state: PipelineState) -> None:
        names = {
            PipelineState.IDLE: "IDLE",
            PipelineState.RUNNING: "运行中",
            PipelineState.PAUSED: "已暂停",
            PipelineState.ERROR: "错误",
        }
        self._lbl_state.setText(f"状态: {names.get(state, state.name)}")

    def closeEvent(self, event) -> None:
        self._timer.stop()
        self._pipeline.shutdown()
        super().closeEvent(event)
