"""Точка входа системы технического зрения автоматизированного овоскопирования яиц."""

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Iterable

from src.analyzer import EggAnalyzer
from src.capture import SUPPORTED_EXTENSIONS, FrameCapture, write_image_unicode
from src.config import (
    EggFeatures,
    FrameData,
    InspectionDecision,
    PipelineConfig,
    PreprocessResult,
)
from src.dataset_generator import generate_synthetic_dataset
from src.decision import DecisionEngine
from src.logger import InspectionLogger, setup_logging
from src.preprocess import ImagePreprocessor
from src.visualizer import ResultVisualizer

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class InspectionPipeline:
    """Объединяет модули захвата, предобработки, анализа и принятия решений."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig()
        self.preprocessor = ImagePreprocessor(self.config.thresholds)
        self.analyzer = EggAnalyzer(self.config.thresholds)
        self.decision_engine = DecisionEngine(self.config.thresholds)
        self.visualizer = ResultVisualizer()
        self._warmup_opencv()

    @staticmethod
    def _warmup_opencv() -> None:
        """Однократный прогрев внутренних пулов OpenCV до начала замеров времени кадра."""
        dummy_bgr = np.full((64, 64, 3), 128, dtype=np.uint8)
        dummy_u8 = np.full((64, 64), 128, dtype=np.uint8)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        _ = cv2.medianBlur(dummy_bgr, 3)
        _ = cv2.GaussianBlur(dummy_bgr, (5, 5), 1.0)
        _ = cv2.cvtColor(dummy_bgr, cv2.COLOR_BGR2LAB)
        _ = cv2.cvtColor(dummy_bgr, cv2.COLOR_BGR2HSV)
        _ = cv2.morphologyEx(dummy_u8, cv2.MORPH_BLACKHAT, k)
        _ = cv2.distanceTransform(dummy_u8, cv2.DIST_L2, 3)
        _ = cv2.Sobel(dummy_u8, cv2.CV_32F, 1, 0, ksize=3)

    def inspect_frame(
        self, frame: FrameData
    ) -> tuple[PreprocessResult, EggFeatures, InspectionDecision, float]:
        """Обрабатывает один кадр и возвращает результаты с временем CV-этапа (мс)."""
        t0 = time.perf_counter()
        prep = self.preprocessor.process(frame)
        features = self.analyzer.analyze(prep)
        decision = self.decision_engine.decide(prep, features)
        cv_time_ms = (time.perf_counter() - t0) * 1000.0
        return prep, features, decision, cv_time_ms


def _has_dataset_images(dataset_dir: Path) -> bool:
    if not dataset_dir.is_dir():
        return False
    return any(
        p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        for p in dataset_dir.iterdir()
    )


def _print_summary_table(records: list[dict], summary: dict) -> None:
    """Выводит в консоль сводную таблицу результатов тестирования."""
    print("\n" + "=" * 108)
    print("РЕЗУЛЬТАТЫ ИНСПЕКЦИИ СИСТЕМЫ ТЕХНИЧЕСКОГО ЗРЕНИЯ ОВОСКОПИРОВАНИЯ")
    print("=" * 108)
    header = (
        f"{'Файл':<28} | {'Ожидалось':<15} | {'Факт':<15} | "
        f"{'Подтип':<21} | {'Увер.':>5} | {'CV мс':>6} | {'ПЛК':<3}"
    )
    print(header)
    print("-" * 108)
    for rec in records:
        exp = rec["expected_status"] or "-"
        match_mark = ""
        if rec["match_ground_truth"] is True:
            match_mark = "OK"
        elif rec["match_ground_truth"] is False:
            match_mark = "ERR"
        print(
            f"{rec['filename']:<28} | {exp:<15} | {rec['actual_status']:<15} | "
            f"{rec['sub_status']:<21} | {rec['confidence']*100:4.1f}% | "
            f"{rec['cv_time_ms']:6.2f} | {rec['control_signal']} {match_mark}"
        )
    print("-" * 108)
    acc_str = f"{summary['accuracy_pct']:.1f}%" if summary["accuracy_pct"] is not None else "н/д"
    print(
        f"Всего кадров: {summary['total_frames']} | Совпадений с эталоном: "
        f"{summary['correct_predictions']}/{summary['evaluated_frames']} ({acc_str}) | "
        f"Среднее CV: {summary['avg_cv_time_ms']:.2f} мс | Макс CV: {summary['max_cv_time_ms']:.2f} мс"
    )
    print("=" * 108 + "\n")


def run_pipeline(args: argparse.Namespace) -> int:
    """Основной сценарий выполнения программы."""
    dataset_dir = Path(args.dataset)
    results_dir = Path(args.results)
    setup_logging(results_dir)

    if args.generate_dataset or (
        args.image is None and args.camera is None and not _has_dataset_images(dataset_dir)
    ):
        logger.info("Генерация тестового набора изображений в %s ...", dataset_dir)
        generate_synthetic_dataset(dataset_dir)

    config = PipelineConfig(dataset_dir=dataset_dir, results_dir=results_dir)
    pipeline = InspectionPipeline(config)
    capture = FrameCapture()

    gt_path = dataset_dir / "ground_truth.json"
    insp_logger = InspectionLogger(results_dir=results_dir, ground_truth_path=gt_path)

    frames: Iterable[FrameData]
    if args.image is not None:
        frames = [capture.load_single_image(Path(args.image), frame_id=1)]
    elif args.camera is not None:
        frames = capture.capture_from_camera(
            camera_index=args.camera, max_frames=args.max_frames
        )
    else:
        frames = capture.iter_directory(dataset_dir)

    frame_list = list(frames)
    if not frame_list:
        logger.error("Не найдено ни одного кадра для обработки.")
        return 1

    for frame in frame_list:
        t_total_start = time.perf_counter()
        prep, features, decision, cv_time_ms = pipeline.inspect_frame(frame)

        out_img_path_str = None
        if config.save_visualizations:
            annotated = pipeline.visualizer.render(
                frame=frame,
                prep=prep,
                features=features,
                decision=decision,
                cv_time_ms=cv_time_ms,
            )
            out_img_path = results_dir / f"res_{Path(frame.filename).stem}.png"
            if write_image_unicode(out_img_path, annotated):
                out_img_path_str = str(out_img_path)

        total_time_ms = (time.perf_counter() - t_total_start) * 1000.0
        insp_logger.add_record(
            frame=frame,
            prep=prep,
            features=features,
            decision=decision,
            cv_time_ms=cv_time_ms,
            total_time_ms=total_time_ms,
            output_image_path=out_img_path_str,
        )
        logger.info(
            "Кадр %s -> %s (%s), увер.=%.2f, CV=%.2f мс, ПЛК=%d (%s)",
            frame.filename,
            decision.status,
            decision.sub_status,
            decision.confidence,
            cv_time_ms,
            decision.control_signal,
            decision.actuator_command,
        )

    summary = insp_logger.export_reports()
    _print_summary_table(insp_logger.records, summary)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Система технического зрения для автоматического овоскопирования яиц."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="dataset",
        help="Путь к директории с тестовыми изображениями (по умолчанию: dataset).",
    )
    parser.add_argument(
        "--results",
        type=str,
        default="results",
        help="Путь к директории для сохранения результатов и логов (по умолчанию: results).",
    )
    parser.add_argument(
        "--generate-dataset",
        action="store_true",
        help="Принудительно пересоздать синтетический датасет в --dataset.",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Обработать одно указанное изображение.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="Индекс камеры OpenCV для захвата кадров в реальном времени.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=5,
        help="Количество кадров при захвате с камеры (по умолчанию: 5).",
    )
    return parser.parse_args()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    return run_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())
