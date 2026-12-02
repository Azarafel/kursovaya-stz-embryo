"""Модуль предобработки изображений, фильтрации шумов и сегментации области яйца (ROI)."""

import logging
from typing import Optional

import cv2
import numpy as np

from .config import FrameData, PreprocessResult, ThresholdsConfig

logger = logging.getLogger(__name__)


def fast_percentile_u8(values: np.ndarray, q: float) -> float:
    """Вычисляет квантиль массива uint8 по 256-биновой гистограмме (O(N) без сортировки)."""
    if values.size == 0:
        return 0.0
    hist = np.bincount(values.ravel(), minlength=256)
    cdf = np.cumsum(hist)
    target = (q / 100.0) * float(cdf[-1])
    return float(np.searchsorted(cdf, target, side="left"))


class ImagePreprocessor:
    """Выполняет валидацию кадра, шумоподавление, сегментацию ROI и нормализацию."""

    def __init__(self, thresholds: Optional[ThresholdsConfig] = None) -> None:
        self.cfg = thresholds or ThresholdsConfig()
        self._clahe = cv2.createCLAHE(
            clipLimit=self.cfg.clahe_clip_limit,
            tileGridSize=self.cfg.clahe_grid_size,
        )

    def process(self, frame: FrameData) -> PreprocessResult:
        """Запускает полный цикл предобработки одного кадра."""
        if frame.load_error or frame.image_bgr is None or frame.image_bgr.size == 0:
            return PreprocessResult(
                roi_valid=False,
                error_code="LOAD_OR_EMPTY_FRAME",
                warnings=[frame.load_error or "Пустой кадр"],
            )

        img = frame.image_bgr
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

        h, w = img.shape[:2]
        if h < 100 or w < 100:
            return PreprocessResult(
                roi_valid=False,
                error_code="INVALID_FRAME_DIMENSIONS",
                warnings=[f"Слишком малое разрешение кадра: {w}x{h}"],
            )

        if (w, h) != (self.cfg.target_width, self.cfg.target_height):
            interp = (
                cv2.INTER_AREA
                if (w > self.cfg.target_width or h > self.cfg.target_height)
                else cv2.INTER_LINEAR
            )
            img = cv2.resize(
                img, (self.cfg.target_width, self.cfg.target_height), interpolation=interp
            )
            h, w = img.shape[:2]

        warnings: list[str] = []

        # Быстрая оценка глобальной яркости в пространстве HSV до фильтрации
        v_raw = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2]
        raw_frame_mean_v = float(cv2.mean(v_raw)[0])
        raw_frame_p99_v = fast_percentile_u8(v_raw[::2, ::2], 99.0)

        if raw_frame_p99_v < self.cfg.min_frame_p99_v:
            return PreprocessResult(
                roi_valid=False,
                error_code="NO_OBJECT_OR_BACKLIGHT_OFF",
                warnings=["Подсветка отключена или объект отсутствует в зоне контроля"],
                bgr_denoised=img,
                raw_frame_mean_v=raw_frame_mean_v,
                raw_frame_p99_v=raw_frame_p99_v,
            )

        if raw_frame_mean_v > self.cfg.max_frame_mean_v:
            return PreprocessResult(
                roi_valid=False,
                error_code="OVEREXPOSED_FRAME",
                warnings=["Критическая засветка кадра"],
                bgr_denoised=img,
                raw_frame_mean_v=raw_frame_mean_v,
                raw_frame_p99_v=raw_frame_p99_v,
            )

        # Оценка уровня шума матрицы (разность с медианным фильтром 3x3)
        gray_raw = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray_med = cv2.medianBlur(gray_raw, 3)
        diff_sub = gray_raw[::2, ::2].astype(np.float32) - gray_med[::2, ::2].astype(np.float32)
        noise_sigma = float(np.std(diff_sub))

        # Медианная фильтрация убирает импульсный шум и сохраняет тонкие сосуды
        bgr_med = cv2.medianBlur(img, 3)
        if noise_sigma > self.cfg.high_noise_sigma_thresh:
            warnings.append("HIGH_NOISE_FILTERED")
            bgr_denoised = cv2.GaussianBlur(bgr_med, (5, 5), sigmaX=1.25, sigmaY=1.25)
        else:
            bgr_denoised = cv2.GaussianBlur(bgr_med, (5, 5), sigmaX=0.75, sigmaY=0.75)

        # Сегментация области яйца на 2x уменьшенной карте V для ускорения морфологии
        v_clean = cv2.cvtColor(bgr_denoised, cv2.COLOR_BGR2HSV)[:, :, 2]
        v_small = cv2.resize(v_clean, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        otsu_thresh, _ = cv2.threshold(v_small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        seg_thresh = max(float(otsu_thresh), 22.0)
        _, binary_small = cv2.threshold(v_small, seg_thresh, 255, cv2.THRESH_BINARY)

        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask_small = cv2.morphologyEx(binary_small, cv2.MORPH_CLOSE, k_close)
        mask_small = cv2.morphologyEx(mask_small, cv2.MORPH_OPEN, k_open)

        contours, _ = cv2.findContours(mask_small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return PreprocessResult(
                roi_valid=False,
                error_code="INVALID_EGG_CONTOUR",
                warnings=["Не обнаружен замкнутый контур яйца"],
                bgr_denoised=bgr_denoised,
                raw_frame_mean_v=raw_frame_mean_v,
                raw_frame_p99_v=raw_frame_p99_v,
                noise_sigma=noise_sigma,
            )

        best_cnt_small = max(contours, key=cv2.contourArea)
        raw_area_small = float(cv2.contourArea(best_cnt_small))
        area_frac = raw_area_small / float((w // 2) * (h // 2))

        if not (self.cfg.min_egg_area_frac <= area_frac <= self.cfg.max_egg_area_frac):
            return PreprocessResult(
                roi_valid=False,
                error_code="INVALID_EGG_CONTOUR",
                warnings=[f"Площадь объекта вне допуска: {area_frac:.3f}"],
                bgr_denoised=bgr_denoised,
                raw_frame_mean_v=raw_frame_mean_v,
                raw_frame_p99_v=raw_frame_p99_v,
                noise_sigma=noise_sigma,
            )

        hull_small = cv2.convexHull(best_cnt_small)
        solidity = raw_area_small / max(float(cv2.contourArea(hull_small)), 1.0)
        if solidity < self.cfg.min_egg_solidity:
            return PreprocessResult(
                roi_valid=False,
                error_code="INVALID_EGG_CONTOUR",
                warnings=[f"Нарушена цельность контура яйца (solidity={solidity:.2f})"],
                bgr_denoised=bgr_denoised,
                raw_frame_mean_v=raw_frame_mean_v,
                raw_frame_p99_v=raw_frame_p99_v,
                noise_sigma=noise_sigma,
            )

        # Перевод выпуклого контура в масштаб исходного кадра 1280x720
        hull = (hull_small * 2).astype(np.int32)
        egg_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(egg_mask, [hull], -1, 255, thickness=-1)
        egg_area = float(cv2.countNonZero(egg_mask))
        egg_bbox = cv2.boundingRect(hull)

        if len(hull) >= 5:
            ellipse = cv2.fitEllipse(hull)
        else:
            rect = cv2.minAreaRect(hull)
            ellipse = (rect[0], rect[1], rect[2])

        (cx, cy), (axis_1, axis_2), angle = ellipse
        minor_d = float(min(axis_1, axis_2))
        major_d = float(max(axis_1, axis_2))
        aspect_ratio = major_d / max(minor_d, 1.0)

        if not (self.cfg.min_egg_aspect <= aspect_ratio <= self.cfg.max_egg_aspect):
            return PreprocessResult(
                roi_valid=False,
                error_code="INVALID_EGG_CONTOUR",
                warnings=[f"Некорректная форма объекта (aspect={aspect_ratio:.2f})"],
                bgr_denoised=bgr_denoised,
                raw_frame_mean_v=raw_frame_mean_v,
                raw_frame_p99_v=raw_frame_p99_v,
                noise_sigma=noise_sigma,
            )

        # Диагностика смещения и угла наклона яйца
        offset_x_frac = abs(cx - w * 0.5) / w
        offset_y_frac = abs(cy - h * 0.5) / h
        tilt_deg = min(float(angle), 180.0 - float(angle))
        if (
            offset_x_frac > self.cfg.offset_warn_frac
            or offset_y_frac > self.cfg.offset_warn_frac
            or tilt_deg > self.cfg.tilt_warn_deg
        ):
            warnings.append("EGG_OFFSET_TILT_COMPENSATED")

        # Преобразование в LAB и быстрая оценка фотометрии внутри bounding box ROI
        lab_raw = cv2.cvtColor(bgr_denoised, cv2.COLOR_BGR2LAB)
        l_raw = lab_raw[:, :, 0]
        bx, by, bw, bh = egg_bbox
        l_roi_crop = l_raw[by : by + bh, bx : bx + bw]
        mask_crop = egg_mask[by : by + bh, bx : bx + bw]

        raw_egg_mean_l = float(cv2.mean(l_roi_crop, mask=mask_crop)[0])
        p75_l = fast_percentile_u8(l_roi_crop[mask_crop > 0], 75.0)

        if raw_egg_mean_l < self.cfg.low_light_raw_l_thresh:
            warnings.append("LOW_LIGHT_COMPENSATED")

        gain = float(
            np.clip(
                self.cfg.target_roi_p75_l / max(p75_l, 1.0),
                self.cfg.min_norm_gain,
                self.cfg.max_norm_gain,
            )
        )

        # Векторизованное масштабирование каналов через OpenCV SIMD
        b_raw, g_raw, r_raw = cv2.split(bgr_denoised)
        l_norm = cv2.convertScaleAbs(l_raw, alpha=gain, beta=0)
        b_norm = cv2.convertScaleAbs(b_raw, alpha=gain, beta=0)
        g_norm = cv2.convertScaleAbs(g_raw, alpha=gain, beta=0)
        r_norm = cv2.convertScaleAbs(r_raw, alpha=gain, beta=0)

        l_clahe = self._clahe.apply(l_norm)
        g_clahe = self._clahe.apply(g_norm)

        return PreprocessResult(
            roi_valid=True,
            error_code=None,
            warnings=warnings,
            bgr_denoised=bgr_denoised,
            lab_raw=lab_raw,
            l_norm=l_norm,
            l_clahe=l_clahe,
            g_norm=g_norm,
            g_clahe=g_clahe,
            b_norm=b_norm,
            r_norm=r_norm,
            egg_mask=egg_mask,
            egg_contour=hull,
            egg_bbox=egg_bbox,
            egg_ellipse=((float(cx), float(cy)), (minor_d, major_d), float(angle)),
            egg_area=egg_area,
            raw_frame_mean_v=raw_frame_mean_v,
            raw_frame_p99_v=raw_frame_p99_v,
            raw_egg_mean_l=raw_egg_mean_l,
            noise_sigma=noise_sigma,
            illumination_gain=gain,
        )
