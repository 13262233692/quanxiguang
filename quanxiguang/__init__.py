from dataclasses import dataclass, field


@dataclass
class CameraConfig:
    backend: str = "opencv"
    device_index: int = 0
    frame_width: int = 1920
    frame_height: int = 1200
    fps: int = 30
    exposure_us: int = 10000
    gain: float = 1.0


@dataclass
class ModelConfig:
    model_path: str = ""
    num_classes: int = 2
    input_size: tuple = (512, 512)
    device: str = "cuda"
    score_threshold: float = 0.5


@dataclass
class HologramConfig:
    slm_width: int = 1920
    slm_height: int = 1080
    wavelength_um: float = 0.473
    pixel_pitch_um: float = 8.0
    gs_iterations: int = 50
    target_power_mw: float = 5.0


@dataclass
class SLMConfig:
    display_index: int = 1
    fullscreen: bool = True
    phase_wrap: bool = True
    lut_path: str = ""


@dataclass
class FeedbackConfig:
    enable_feedback: bool = True
    enable_power_modulation: bool = True
    kp: float = 0.6
    ki: float = 0.02
    kd: float = 0.05
    target_peak_intensity: float = 150.0
    initial_power_coeff: float = 0.5
    min_power_coeff: float = 0.05
    max_power_coeff: float = 1.0
    peak_window_size: int = 30
    min_peak_height: float = 8.0
    min_peak_distance: int = 10
    baseline_alpha: float = 0.98
    history_length: int = 500
    max_peaks_before_reduction: int = 100


@dataclass
class PipelineConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    hologram: HologramConfig = field(default_factory=HologramConfig)
    slm: SLMConfig = field(default_factory=SLMConfig)
    feedback: FeedbackConfig = field(default_factory=FeedbackConfig)
    auto_run: bool = False
    loop_interval_ms: int = 33

