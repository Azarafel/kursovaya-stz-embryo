"""Модуль визуализации результатов анализа с выводом кириллических подписей."""

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import EggFeatures, FrameData, InspectionDecision, PreprocessResult

logger = logging.getLogger(__name__)

# Цвета в формате BGR для OpenCV
STATUS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "EMBRYO_DETECTED": (70, 215, 75),
    "NO_EMBRYO": (65, 65, 235),
    "ERROR_FRAME": (35, 165, 255),
}

# Цвета в формате RGB для Pillow
STATUS_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "EMBRYO_DETECTED": (75, 225, 85),
    "NO_EMBRYO": (245, 75, 75),
    "ERROR_FRAME": (255, 175, 45),
}


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Загружает системный шрифт с поддержкой кириллицы (Arial / DejaVu)."""
    candidates = (
        [
            Path(r"C:\Windows\Fonts\arialbd.ttf"),
            Path(r"C:\Windows\Fonts\calibrib.ttf"),
            Path(r"C:\Windows\Fonts\segoeui.ttf"),
        ]
        if bold
        else [
            Path(r"C:\Windows\Fonts\arial.ttf"),
            Path(r"C:\Windows\Fonts\calibri.ttf"),
            Path(r"C:\Windows\Fonts\segoeui.ttf"),
        ]
    )
    for font_path in candidates:
        if font_path.is_file():
            try:
                return ImageFont.truetype(str(font_path), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


class ResultVisualizer:
    """Отрисовывает контуры, маски, мини-вставку CLAHE и информационную панель."""

    def __init__(self) -> None:
        self._font_title = _load_font(16, bold=True)
        self._font_text = _load_font(13, bold=False)
        self._font_small = _load_font(11, bold=False)

    def render(
        self,
        frame: FrameData,
        prep: PreprocessResult,
        features: EggFeatures,
        decision: InspectionDecision,
        cv_time_ms: float,
    ) -> np.ndarray:
        """Создаёт аннотированное изображение для оператора и отчёта."""
        if frame.image_bgr is not None and frame.image_bgr.size > 0:
            canvas = frame.image_bgr.copy()
            if canvas.shape[1] != 1280 or canvas.shape[0] != 720:
                canvas = cv2.resize(canvas, (1280, 720), interpolation=cv2.INTER_LINEAR)
        else:
            canvas = np.full((720, 1280, 3), 18, dtype=np.uint8)

        h, w = canvas.shape[:2]
        accent_bgr = STATUS_COLORS_BGR.get(decision.status, (200, 200, 200))
        accent_rgb = STATUS_COLORS_RGB.get(decision.status, (220, 220, 220))

        # 1. Наложение масок и контуров при валидном ROI
        if prep.roi_valid and prep.egg_contour is not None:
            overlay = canvas.copy()

            if features.air_cell_mask is not None and cv2.countNonZero(features.air_cell_mask) > 0:
                air_cnts, _ = cv2.findContours(
                    features.air_cell_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                cv2.drawContours(canvas, air_cnts, -1, (190, 240, 255), 1, cv2.LINE_AA)

            if features.embryo_mask is not None and cv2.countNonZero(features.embryo_mask) > 0:
                overlay[features.embryo_mask > 0] = (55, 210, 120)
                emb_cnts, _ = cv2.findContours(
                    features.embryo_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                cv2.drawContours(canvas, emb_cnts, -1, (60, 240, 150), 2, cv2.LINE_AA)

            if features.vessel_mask is not None and cv2.countNonZero(features.vessel_mask) > 0:
                overlay[features.vessel_mask > 0] = (255, 210, 40)

            if features.crack_mask is not None and cv2.countNonZero(features.crack_mask) > 0:
                dil_crack = cv2.dilate(
                    features.crack_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                )
                overlay[dil_crack > 0] = (235, 55, 245)

            if features.dirt_mask is not None and cv2.countNonZero(features.dirt_mask) > 0:
                overlay[features.dirt_mask > 0] = (30, 115, 255)
                dirt_cnts, _ = cv2.findContours(
                    features.dirt_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                cv2.drawContours(canvas, dirt_cnts, -1, (40, 130, 255), 2, cv2.LINE_AA)

            canvas = cv2.addWeighted(overlay, 0.34, canvas, 0.66, 0.0)

            # Контур яйца и его габаритный прямоугольник (Bounding Box)
            cv2.drawContours(canvas, [prep.egg_contour], -1, accent_bgr, 2, cv2.LINE_AA)
            bx, by, bw, bh = prep.egg_bbox
            cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), accent_bgr, 1, cv2.LINE_AA)

        # 2. Диагностическая мини-вставка CLAHE + маски в правом нижнем углу
        if prep.roi_valid and prep.l_clahe is not None:
            mini_w, mini_h = 264, 148
            clahe_bgr = cv2.cvtColor(prep.l_clahe, cv2.COLOR_GRAY2BGR)
            if features.embryo_mask is not None:
                clahe_bgr[features.embryo_mask > 0] = (50, 195, 110)
            if features.vessel_mask is not None:
                clahe_bgr[features.vessel_mask > 0] = (255, 200, 35)
            if features.crack_mask is not None:
                clahe_bgr[features.crack_mask > 0] = (230, 50, 240)
            if features.dirt_mask is not None:
                clahe_bgr[features.dirt_mask > 0] = (30, 115, 255)
            mini = cv2.resize(clahe_bgr, (mini_w, mini_h), interpolation=cv2.INTER_AREA)
            mx, my = w - mini_w - 16, h - mini_h - 16
            cv2.rectangle(canvas, (mx - 2, my - 22), (mx + mini_w + 2, my + mini_h + 2), (24, 28, 36), -1)
            cv2.rectangle(canvas, (mx - 2, my - 22), (mx + mini_w + 2, my + mini_h + 2), (95, 105, 120), 1)
            canvas[my : my + mini_h, mx : mx + mini_w] = mini

        # 3. Определяем сторону панели (слева или справа, чтобы не перекрывать смещённое яйцо)
        hud_w, hud_h = 418, 224
        bx, _, bw, _ = prep.egg_bbox if prep.roi_valid else (w // 2, 0, 0, 0)
        left_clear = bx > (hud_w + 18) if prep.roi_valid else True
        right_clear = (bx + bw) < (w - hud_w - 18) if prep.roi_valid else False
        hud_x = 14 if (left_clear or not right_clear) else (w - hud_w - 14)
        hud_y = 14

        # Полупрозрачная тёмная подложка под информационную панель и нижнюю легенду
        hud_bg = canvas.copy()
        cv2.rectangle(hud_bg, (hud_x, hud_y), (hud_x + hud_w, hud_y + hud_h), (16, 20, 28), -1)
        cv2.rectangle(hud_bg, (14, h - 40), (705, h - 14), (16, 20, 28), -1)
        canvas = cv2.addWeighted(hud_bg, 0.80, canvas, 0.20, 0.0)
        cv2.rectangle(canvas, (hud_x, hud_y), (hud_x + 5, hud_y + hud_h), accent_bgr, -1)
        cv2.rectangle(canvas, (hud_x, hud_y), (hud_x + hud_w, hud_y + hud_h), (80, 90, 105), 1)

        # 4. Кириллический текст через Pillow
        pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)

        tx = hud_x + 14
        ty = hud_y + 10
        draw.text((tx, ty), decision.verdict_ru, font=self._font_title, fill=accent_rgb)

        defect_parts = []
        if features.has_crack:
            defect_parts.append("трещина")
        if features.has_dirt_defect:
            defect_parts.append("загрязнение")
        defect_str = ", ".join(defect_parts) if defect_parts else "не обнаружены"

        lines = [
            f"Кадр: {frame.filename}  |  CV: {cv_time_ms:.1f} мс",
            f"Статус: {decision.status} ({decision.sub_status})",
            f"Уверенность: {decision.confidence * 100:.1f}%  |  ПЛК: {decision.control_signal} ({decision.actuator_command})",
            f"Опт. плотность: {features.optical_density_index:.2f}  |  Яркость L_raw: {features.mean_brightness_raw:.1f}",
            f"Тень эмбриона: S={features.embryo_area_ratio * 100:.2f}%, контр.={features.embryo_contrast:.2f}, градиент={features.embryo_edge_gradient:.1f}",
            f"Сосуды: {features.vessel_density_pct:.2f}% (сегм.: {features.vessel_segment_count}, L_norm={features.vessel_length_norm:.2f})",
            f"Дефекты скорлупы: {defect_str}  |  Скор: {decision.embryo_score:.2f}",
        ]
        for idx, line in enumerate(lines):
            draw.text((tx, ty + 28 + idx * 22), line, font=self._font_text, fill=(235, 240, 248))

        if decision.warnings:
            warn_txt = "Предупр.: " + ", ".join(decision.warnings)
            draw.text((tx, ty + 28 + len(lines) * 22 + 2), warn_txt, font=self._font_small, fill=(255, 210, 80))

        # Подпись над мини-вставкой CLAHE
        if prep.roi_valid and prep.l_clahe is not None:
            mx = w - 264 - 16
            my = h - 148 - 16
            draw.text((mx + 4, my - 18), "CLAHE (канал L) + маски", font=self._font_small, fill=(215, 225, 240))

        # Легенда цветов в левом нижнем углу
        legend_items = [
            ("ROI яйца", accent_rgb),
            ("Эмбрион", (75, 240, 145)),
            ("Сосуды", (40, 210, 255)),
            ("Трещина", (245, 75, 240)),
            ("Загрязнение", (255, 130, 40)),
            ("Воздушная камера", (255, 240, 190)),
        ]
        lx = 22
        ly = h - 33
        for label, rgb_col in legend_items:
            draw.rectangle([lx, ly + 3, lx + 10, ly + 13], fill=rgb_col)
            draw.text((lx + 15, ly), label, font=self._font_small, fill=(225, 232, 242))
            lx += 16 + len(label) * 7 + 16

        return cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
