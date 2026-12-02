"""Модуль принятия решений и формирования команд управления для контроллера."""

import logging
from typing import Optional

import numpy as np

from .config import EggFeatures, InspectionDecision, PreprocessResult, ThresholdsConfig

logger = logging.getLogger(__name__)


class DecisionEngine:
    """Классифицирует состояние яйца по комплексу признаков и выдаёт сигнал управления."""

    def __init__(self, thresholds: Optional[ThresholdsConfig] = None) -> None:
        self.cfg = thresholds or ThresholdsConfig()

    def decide(self, prep: PreprocessResult, features: EggFeatures) -> InspectionDecision:
        """Формирует итоговый вердикт, уверенность и сигнал для исполнительного механизма."""
        warnings = list(prep.warnings)

        # 1. Аварийный или некорректный кадр
        if not prep.roi_valid:
            err_code = prep.error_code or "INVALID_FRAME"
            reasons = [
                f"Сбой захвата/сегментации: {err_code}",
                f"Пиковая яркость кадра V_p99={prep.raw_frame_p99_v:.1f}, средняя={prep.raw_frame_mean_v:.1f}",
            ]
            return InspectionDecision(
                status="ERROR_FRAME",
                sub_status=err_code,
                verdict_ru="Ошибка кадра / Повтор захвата",
                confidence=0.98,
                control_signal=2,
                actuator_command="CMD_ERROR_RETRY",
                embryo_score=0.0,
                reasons=reasons,
                warnings=warnings,
            )

        # 2. Дефект скорлупы (трещина или непрозрачное загрязнение)
        if features.has_shell_defect:
            reasons = []
            if features.has_crack:
                reasons.append(
                    f"Обнаружена трещина скорлупы (норм. длина={features.crack_length_norm:.2f}, пик={features.crack_peak_tophat:.1f})"
                )
            if features.has_dirt_defect:
                reasons.append(
                    f"Обнаружено непрозрачное загрязнение скорлупы (доля площади={features.dirt_area_ratio * 100:.2f}%)"
                )
            conf = float(
                np.clip(
                    0.82
                    + 0.12 * min(1.0, features.crack_length_norm / 0.25)
                    + 0.12 * min(1.0, features.dirt_area_ratio / 0.02),
                    0.80,
                    0.99,
                )
            )
            return InspectionDecision(
                status="NO_EMBRYO",
                sub_status="SHELL_DEFECT",
                verdict_ru="Эмбрион отсутствует / Отбраковка (дефект скорлупы)",
                confidence=conf,
                control_signal=1,
                actuator_command="CMD_REJECT",
                embryo_score=0.0,
                reasons=reasons,
                warnings=warnings,
            )

        # 3. Оценка выраженности ядра эмбриона и сосудистой сетки
        area_s = float(np.clip(features.embryo_area_ratio / self.cfg.core_area_ref, 0.0, 1.0))
        cont_s = float(np.clip(features.embryo_contrast / self.cfg.core_contrast_ref, 0.0, 1.0))
        grad_s = float(
            np.clip(
                (features.embryo_edge_gradient - 3.5) / max(self.cfg.core_grad_ref - 3.5, 1.0),
                0.0,
                1.0,
            )
        )
        s_core = 0.35 * area_s + 0.35 * cont_s + 0.30 * grad_s

        dens_s = float(np.clip(features.vessel_density_pct / self.cfg.vessel_density_ref, 0.0, 1.0))
        len_s = float(np.clip(features.vessel_length_norm / self.cfg.vessel_length_ref, 0.0, 1.0))
        s_vessel = 0.50 * dens_s + 0.50 * len_s

        embryo_score = 0.55 * s_core + 0.45 * s_vessel

        is_fertile = (
            (s_core >= 0.45 and s_vessel >= 0.28)
            or (s_core >= 0.72 and features.embryo_edge_gradient >= self.cfg.embryo_min_edge_grad)
            or (s_vessel >= 0.58 and s_core >= 0.22)
        )

        if is_fertile:
            sub_status = (
                "FERTILE_NORMAL"
                if (features.embryo_area_ratio >= 0.020 and embryo_score >= 0.85)
                else "FERTILE_EARLY"
            )
            conf = float(np.clip(0.65 + 0.34 * embryo_score, 0.65, 0.99))
            reasons = [
                f"Выраженная тень эмбриона: S_ядра={features.embryo_area_ratio * 100:.2f}%, контраст={features.embryo_contrast:.2f}, градиент={features.embryo_edge_gradient:.1f}",
                f"Сосудистая сетка: плотность={features.vessel_density_pct:.2f}%, сегментов={features.vessel_segment_count}, нормированная длина={features.vessel_length_norm:.2f}",
                f"Интегральный индекс оплодотворённости: {embryo_score:.2f} (ядро={s_core:.2f}, сосуды={s_vessel:.2f})",
            ]
            return InspectionDecision(
                status="EMBRYO_DETECTED",
                sub_status=sub_status,
                verdict_ru="Эмбрион обнаружен / Годен",
                confidence=conf,
                control_signal=0,
                actuator_command="CMD_PASS",
                embryo_score=embryo_score,
                reasons=reasons,
                warnings=warnings,
            )

        # 4. Неоплодотворённое яйцо (светлое или с размытым желтком)
        if features.soft_yolk_absorption >= 0.09 and features.embryo_edge_gradient < 8.0 and s_vessel < 0.15:
            sub_status = "INFERTILE_YOLK_SHIFT"
            reasons = [
                f"Локальный хроматический сдвиг R/G без чёткой границы (разброс R/G={features.soft_yolk_absorption:.3f}, градиент={features.embryo_edge_gradient:.1f}) — соответствует тени желтка",
                f"Сосудистая сетка отсутствует (плотность={features.vessel_density_pct:.2f}%, сегментов={features.vessel_segment_count})",
            ]
        else:
            sub_status = "INFERTILE_CLEAR"
            reasons = [
                f"Высокое равномерное светопропускание без плотного ядра (S_ядра={features.embryo_area_ratio * 100:.2f}%)",
                f"Сосудистая сетка отсутствует (плотность={features.vessel_density_pct:.2f}%, сегментов={features.vessel_segment_count})",
            ]

        conf = float(np.clip(0.97 - 0.35 * embryo_score, 0.65, 0.99))
        return InspectionDecision(
            status="NO_EMBRYO",
            sub_status=sub_status,
            verdict_ru="Эмбрион отсутствует / Отбраковка",
            confidence=conf,
            control_signal=1,
            actuator_command="CMD_REJECT",
            embryo_score=embryo_score,
            reasons=reasons,
            warnings=warnings,
        )
