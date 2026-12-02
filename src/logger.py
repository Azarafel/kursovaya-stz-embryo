"""Модуль журналирования событий инспекции и экспорта отчётов в JSON, CSV и LOG."""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from .config import EggFeatures, FrameData, InspectionDecision, PreprocessResult

logger = logging.getLogger(__name__)


def setup_logging(results_dir: Path) -> None:
    """Настраивает потоковое и файловое логирование в кодировке UTF-8."""
    target_dir = Path(results_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    log_path = target_dir / "system.log"

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    # Очищаем старые обработчики при повторной инициализации в тестах или CLI
    root_logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    root_logger.addHandler(stream_handler)


class InspectionLogger:
    """Агрегирует метрики каждого кадра, сверяет с эталоном и сохраняет отчёты."""

    def __init__(
        self,
        results_dir: Path,
        ground_truth_path: Optional[Path] = None,
    ) -> None:
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.records: list[dict[str, Any]] = []
        self.ground_truth_map: dict[str, dict[str, Any]] = {}

        if ground_truth_path and Path(ground_truth_path).is_file():
            try:
                raw = json.loads(Path(ground_truth_path).read_text(encoding="utf-8"))
                self.ground_truth_map = {item["filename"]: item for item in raw}
            except (OSError, ValueError, KeyError) as exc:
                logger.warning("Не удалось загрузить разметку %s: %s", ground_truth_path, exc)

    def add_record(
        self,
        frame: FrameData,
        prep: PreprocessResult,
        features: EggFeatures,
        decision: InspectionDecision,
        cv_time_ms: float,
        total_time_ms: float,
        output_image_path: Optional[str] = None,
    ) -> dict[str, Any]:
        """Фиксирует результаты обработки одного кадра."""
        gt = self.ground_truth_map.get(frame.filename, {})
        expected_status = gt.get("expected_status")
        is_match = (decision.status == expected_status) if expected_status else None

        record: dict[str, Any] = {
            "frame_id": frame.frame_id,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "filename": frame.filename,
            "expected_status": expected_status,
            "actual_status": decision.status,
            "sub_status": decision.sub_status,
            "verdict_ru": decision.verdict_ru,
            "match_ground_truth": is_match,
            "confidence": round(decision.confidence, 4),
            "embryo_score": round(decision.embryo_score, 4),
            "control_signal": decision.control_signal,
            "actuator_command": decision.actuator_command,
            "cv_time_ms": round(cv_time_ms, 2),
            "total_time_ms": round(total_time_ms, 2),
            "roi_valid": prep.roi_valid,
            "egg_area_px": round(features.egg_area_px, 1),
            "optical_density_index": round(features.optical_density_index, 4),
            "soft_yolk_absorption": round(features.soft_yolk_absorption, 4),
            "mean_brightness_raw": round(features.mean_brightness_raw, 2),
            "min_brightness_inner": round(features.min_brightness_inner, 2),
            "embryo_area_ratio": round(features.embryo_area_ratio, 5),
            "embryo_contrast": round(features.embryo_contrast, 4),
            "embryo_edge_gradient": round(features.embryo_edge_gradient, 2),
            "vessel_density_pct": round(features.vessel_density_pct, 3),
            "vessel_segment_count": features.vessel_segment_count,
            "vessel_length_norm": round(features.vessel_length_norm, 3),
            "crack_length_norm": round(features.crack_length_norm, 3),
            "has_crack": features.has_crack,
            "dirt_area_ratio": round(features.dirt_area_ratio, 5),
            "has_dirt_defect": features.has_dirt_defect,
            "has_shell_defect": features.has_shell_defect,
            "illumination_gain": round(prep.illumination_gain, 3),
            "noise_sigma": round(prep.noise_sigma, 2),
            "warnings": decision.warnings,
            "reasons": decision.reasons,
            "output_image": output_image_path,
        }
        self.records.append(record)
        return record

    def export_reports(self) -> dict[str, Any]:
        """Вычисляет итоговую статистику и сохраняет JSON и CSV отчёты."""
        evaluated = [r for r in self.records if r["match_ground_truth"] is not None]
        correct = sum(1 for r in evaluated if r["match_ground_truth"])
        accuracy_pct = (100.0 * correct / len(evaluated)) if evaluated else None

        cv_times = [r["cv_time_ms"] for r in self.records]
        summary = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "total_frames": len(self.records),
            "evaluated_frames": len(evaluated),
            "correct_predictions": correct,
            "accuracy_pct": round(accuracy_pct, 2) if accuracy_pct is not None else None,
            "avg_cv_time_ms": round(sum(cv_times) / len(cv_times), 2) if cv_times else 0.0,
            "max_cv_time_ms": round(max(cv_times), 2) if cv_times else 0.0,
            "status_counts": {
                "EMBRYO_DETECTED": sum(1 for r in self.records if r["actual_status"] == "EMBRYO_DETECTED"),
                "NO_EMBRYO": sum(1 for r in self.records if r["actual_status"] == "NO_EMBRYO"),
                "ERROR_FRAME": sum(1 for r in self.records if r["actual_status"] == "ERROR_FRAME"),
            },
        }

        json_payload = {"summary": summary, "frames": self.records}
        json_path = self.results_dir / "inspection_log.json"
        json_path.write_text(
            json.dumps(json_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        # Для табличного CSV сериализуем списки предупреждений/причин в компактные строки
        csv_rows = []
        for rec in self.records:
            row = dict(rec)
            row["warnings"] = "; ".join(rec["warnings"])
            row["reasons"] = " | ".join(rec["reasons"])
            csv_rows.append(row)

        df = pd.DataFrame(csv_rows)
        csv_path = self.results_dir / "metrics_summary.csv"
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")

        logger.info("Сохранены отчёты: %s и %s", json_path, csv_path)
        return summary
