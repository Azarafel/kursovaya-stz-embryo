"""Пакет системы технического зрения для автоматизированного овоскопирования яиц."""

from .analyzer import EggAnalyzer
from .capture import FrameCapture, read_image_unicode, write_image_unicode
from .config import (
    EggFeatures,
    FrameData,
    InspectionDecision,
    PipelineConfig,
    PreprocessResult,
    ThresholdsConfig,
)
from .dataset_generator import generate_synthetic_dataset
from .decision import DecisionEngine
from .logger import InspectionLogger, setup_logging
from .preprocess import ImagePreprocessor
from .visualizer import ResultVisualizer

__version__ = "1.0.0"

__all__ = [
    "EggAnalyzer",
    "EggFeatures",
    "DecisionEngine",
    "FrameCapture",
    "FrameData",
    "ImagePreprocessor",
    "InspectionDecision",
    "InspectionLogger",
    "PipelineConfig",
    "PreprocessResult",
    "ResultVisualizer",
    "ThresholdsConfig",
    "generate_synthetic_dataset",
    "read_image_unicode",
    "setup_logging",
    "write_image_unicode",
]
