"""Модуль конфигурации и моделей данных для СТЗ автоматизированного овоскопирования."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import numpy as np


@dataclass
class ThresholdsConfig:
    """Централизованные пороговые и калибровочные параметры конвейера."""

    # Целевое разрешение кадра (ТЗ: не менее 1280x720)
    target_width: int = 1280
    target_height: int = 720

    # Критерии валидности кадра и подсветки
    min_frame_p99_v: float = 35.0
    max_frame_mean_v: float = 240.0

    # Геометрические ограничения области интереса (ROI) яйца
    min_egg_area_frac: float = 0.04
    max_egg_area_frac: float = 0.75
    min_egg_aspect: float = 1.05
    max_egg_aspect: float = 1.85
    min_egg_solidity: float = 0.85

    # Пороги оценки условий съёмки (пониженная яркость, шум, смещение)
    low_light_raw_l_thresh: float = 105.0
    high_noise_sigma_thresh: float = 4.5
    offset_warn_frac: float = 0.08
    tilt_warn_deg: float = 12.0

    # Параметры адаптивной нормализации яркости и CLAHE
    target_roi_p75_l: float = 185.0
    min_norm_gain: float = 0.5
    max_norm_gain: float = 3.5
    clahe_clip_limit: float = 2.2
    clahe_grid_size: tuple[int, int] = (8, 8)

    # Пороги сегментации тени эмбриона и анализа градиента
    embryo_absorption_thresh: float = 0.34
    min_embryo_area_ratio: float = 0.004
    embryo_min_edge_grad: float = 8.0

    # Параметры детектора сосудистой сетки (Black-Hat по зелёному каналу)
    vessel_blackhat_ksize: int = 9
    vessel_min_thresh: float = 13.0
    vessel_mad_multiplier: float = 4.5
    vessel_min_comp_area: int = 22
    vessel_min_aspect: float = 2.2
    vessel_min_isoperimetric: float = 2.5

    # Параметры детектора дефектов скорлупы (трещины и непрозрачные загрязнения)
    crack_tophat_ksize: int = 13
    crack_tophat_thresh: float = 22.0
    crack_min_l_norm: float = 205.0
    crack_l_excess_over_ref: float = 20.0
    crack_min_b_norm: float = 95.0
    crack_min_comp_area: int = 35
    crack_min_aspect: float = 2.6
    crack_min_isoperimetric: float = 3.0
    crack_length_norm_thresh: float = 0.05

    dirt_r_norm_thresh: float = 38.0
    dirt_l_ratio_thresh: float = 0.28
    dirt_min_area_ratio: float = 0.004

    # Нормировочные коэффициенты для расчёта итоговой оценки
    core_area_ref: float = 0.06
    core_contrast_ref: float = 0.48
    core_grad_ref: float = 16.0
    vessel_density_ref: float = 1.2
    vessel_length_ref: float = 0.9


@dataclass
class PipelineConfig:
    """Конфигурация путей и режимов работы программного конвейера."""

    dataset_dir: Path = Path("dataset")
    results_dir: Path = Path("results")
    save_visualizations: bool = True
    thresholds: ThresholdsConfig = field(default_factory=ThresholdsConfig)


@dataclass
class FrameData:
    """Контейнер исходного кадра, поступающего с камеры или из файла."""

    frame_id: int
    filename: str
    source_path: str
    image_bgr: Optional[np.ndarray]
    width: int = 0
    height: int = 0
    load_error: Optional[str] = None


@dataclass
class PreprocessResult:
    """Результат этапа предобработки и сегментации области яйца (ROI)."""

    roi_valid: bool
    error_code: Optional[str] = None
    warnings: list[str] = field(default_factory=list)
    bgr_denoised: Optional[np.ndarray] = None
    lab_raw: Optional[np.ndarray] = None
    l_norm: Optional[np.ndarray] = None
    l_clahe: Optional[np.ndarray] = None
    g_norm: Optional[np.ndarray] = None
    g_clahe: Optional[np.ndarray] = None
    b_norm: Optional[np.ndarray] = None
    r_norm: Optional[np.ndarray] = None
    egg_mask: Optional[np.ndarray] = None
    egg_contour: Optional[np.ndarray] = None
    egg_bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    egg_ellipse: tuple[tuple[float, float], tuple[float, float], float] = (
        (0.0, 0.0),
        (0.0, 0.0),
        0.0,
    )
    egg_area: float = 0.0
    raw_frame_mean_v: float = 0.0
    raw_frame_p99_v: float = 0.0
    raw_egg_mean_l: float = 0.0
    noise_sigma: float = 0.0
    illumination_gain: float = 1.0


@dataclass
class EggFeatures:
    """Извлечённые морфологические и фотометрические признаки внутри ROI."""

    egg_area_px: float = 0.0
    egg_aspect_ratio: float = 0.0
    egg_angle_deg: float = 0.0
    mean_brightness_raw: float = 0.0
    min_brightness_inner: float = 0.0
    optical_density_index: float = 0.0
    soft_yolk_absorption: float = 0.0
    air_cell_area_ratio: float = 0.0

    embryo_area_ratio: float = 0.0
    embryo_contrast: float = 0.0
    embryo_peak_contrast: float = 0.0
    embryo_edge_gradient: float = 0.0
    embryo_eccentricity: float = 0.0
    embryo_solidity: float = 0.0
    embryo_centrality: float = 0.0
    embryo_red_green_ratio: float = 1.0

    vessel_density_pct: float = 0.0
    vessel_segment_count: int = 0
    vessel_length_norm: float = 0.0

    crack_length_norm: float = 0.0
    crack_peak_tophat: float = 0.0
    has_crack: bool = False

    dirt_area_ratio: float = 0.0
    has_dirt_defect: bool = False
    has_shell_defect: bool = False

    # Служебные маски и контуры для наглядной визуализации
    embryo_mask: Optional[np.ndarray] = None
    embryo_contour: Optional[np.ndarray] = None
    vessel_mask: Optional[np.ndarray] = None
    crack_mask: Optional[np.ndarray] = None
    dirt_mask: Optional[np.ndarray] = None
    air_cell_mask: Optional[np.ndarray] = None


@dataclass
class InspectionDecision:
    """Итоговое классификационное решение и управляющая команда для ПЛК/МКУ."""

    status: str
    sub_status: str
    verdict_ru: str
    confidence: float
    control_signal: int
    actuator_command: str
    embryo_score: float = 0.0
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
