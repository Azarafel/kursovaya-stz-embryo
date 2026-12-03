"""Автоматические интеграционные и модульные тесты конвейера СТЗ овоскопирования."""

import json
import unittest
from pathlib import Path

import numpy as np

from main import InspectionPipeline
from src.capture import FrameCapture
from src.config import FrameData, PipelineConfig

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
RESULTS_DIR = PROJECT_ROOT / "results"


class TestEggInspectionPipeline(unittest.TestCase):
    """Проверяет точность классификации, обработку сбоев и требования ТЗ к быстродействию."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.pipeline = InspectionPipeline(
            PipelineConfig(dataset_dir=DATASET_DIR, results_dir=RESULTS_DIR)
        )
        cls.capture = FrameCapture()
        gt_file = DATASET_DIR / "ground_truth.json"
        assert gt_file.is_file(), f"Не найден файл разметки: {gt_file}"
        cls.ground_truth = json.loads(gt_file.read_text(encoding="utf-8"))

    def test_dataset_complete(self) -> None:
        """В датасете присутствуют все 8 тестовых кадров."""
        self.assertGreaterEqual(len(self.ground_truth), 8)
        for item in self.ground_truth:
            img_path = DATASET_DIR / item["filename"]
            self.assertTrue(img_path.is_file(), f"Отсутствует кадр {img_path}")

    def test_classification_accuracy_and_timing(self) -> None:
        """Все кадры классифицируются на 100% точно и укладываются в 100 мс (требование ТЗ)."""
        for item in self.ground_truth:
            img_path = DATASET_DIR / item["filename"]
            frame = self.capture.load_single_image(img_path)
            self.assertIsNone(frame.load_error)

            prep, features, decision, cv_time_ms = self.pipeline.inspect_frame(frame)
            self.assertEqual(
                decision.status,
                item["expected_status"],
                msg=f"Неверный статус для {item['filename']}: {decision.reasons}",
            )
            self.assertEqual(
                decision.sub_status,
                item["expected_sub_status"],
                msg=f"Неверный подтип для {item['filename']}: {decision.reasons}",
            )
            self.assertLess(
                cv_time_ms,
                100.0,
                msg=f"Превышен лимит 100 мс на кадре {item['filename']}: {cv_time_ms:.2f} мс",
            )

            # Дополнительная проверка предупреждений на сложном кадре
            if item["filename"] == "egg_06_low_light_noise.png":
                self.assertIn("LOW_LIGHT_COMPENSATED", decision.warnings)
                self.assertIn("HIGH_NOISE_FILTERED", decision.warnings)
            if item["filename"] == "egg_05_defect_crack.png":
                self.assertTrue(features.has_crack)
                self.assertTrue(features.has_dirt_defect)

    def test_error_handling_missing_black_white_frames(self) -> None:
        """Корректная обработка отсутствующего файла, чёрного и пересвеченного кадра."""
        missing = self.capture.load_single_image(DATASET_DIR / "non_existent_egg.png")
        _, _, dec_missing, _ = self.pipeline.inspect_frame(missing)
        self.assertEqual(dec_missing.status, "ERROR_FRAME")
        self.assertEqual(dec_missing.control_signal, 2)

        black_frame = FrameData(
            frame_id=99,
            filename="black.png",
            source_path="mem://black",
            image_bgr=np.zeros((720, 1280, 3), dtype=np.uint8),
            width=1280,
            height=720,
        )
        _, _, dec_black, _ = self.pipeline.inspect_frame(black_frame)
        self.assertEqual(dec_black.status, "ERROR_FRAME")

        white_frame = FrameData(
            frame_id=100,
            filename="white.png",
            source_path="mem://white",
            image_bgr=np.full((720, 1280, 3), 255, dtype=np.uint8),
            width=1280,
            height=720,
        )
        _, _, dec_white, _ = self.pipeline.inspect_frame(white_frame)
        self.assertEqual(dec_white.status, "ERROR_FRAME")

    def test_exported_artifacts_exist(self) -> None:
        """Проверяет наличие выходных визуализаций и журналов в results/."""
        self.assertTrue((RESULTS_DIR / "inspection_log.json").is_file())
        self.assertTrue((RESULTS_DIR / "metrics_summary.csv").is_file())
        self.assertTrue((RESULTS_DIR / "system.log").is_file())
        for item in self.ground_truth:
            res_img = RESULTS_DIR / f"res_{Path(item['filename']).stem}.png"
            self.assertTrue(res_img.is_file(), f"Не найдена визуализация {res_img}")
            self.assertGreater(res_img.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
