"""Модуль извлечения фотометрических и морфологических признаков внутри ROI яйца."""

import logging
from typing import Optional

import cv2
import numpy as np

from .config import EggFeatures, PreprocessResult, ThresholdsConfig
from .preprocess import fast_percentile_u8

logger = logging.getLogger(__name__)


def _extract_elongated_components(
    binary_mask: np.ndarray,
    min_area: int,
    min_aspect: float,
    min_isoperimetric: float,
    score_map: Optional[np.ndarray] = None,
    min_peak_score: float = 0.0,
) -> tuple[np.ndarray, int, float]:
    """Фильтрует связные компоненты, оставляя только вытянутые или разветвлённые структуры."""
    filtered = np.zeros_like(binary_mask)
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_count = 0
    total_length = 0.0

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area:
            continue
        perimeter = float(cv2.arcLength(cnt, True))
        if perimeter <= 1.0:
            continue

        rect = cv2.minAreaRect(cnt)
        w_r, h_r = rect[1]
        major_dim = float(max(w_r, h_r))
        minor_dim = float(min(w_r, h_r))
        aspect = major_dim / max(minor_dim, 1.0)
        isoperimetric = (perimeter * perimeter) / (4.0 * np.pi * max(area, 1.0))

        if aspect < min_aspect and isoperimetric < min_isoperimetric:
            continue

        if score_map is not None and min_peak_score > 0.0:
            x, y, w, h = cv2.boundingRect(cnt)
            roi_patch = score_map[y : y + h, x : x + w]
            comp_patch = np.zeros((h, w), dtype=np.uint8)
            shifted_cnt = cnt - np.array([[[x, y]]])
            cv2.drawContours(comp_patch, [shifted_cnt], -1, 255, -1)
            peak = float(np.max(roi_patch[comp_patch > 0]))
            if peak < min_peak_score:
                continue

        cv2.drawContours(filtered, [cnt], -1, 255, -1)
        valid_count += 1
        total_length += 0.5 * perimeter

    return filtered, valid_count, total_length


class EggAnalyzer:
    """Анализирует оптическую плотность, тень эмбриона, сосуды и дефекты скорлупы."""

    def __init__(self, thresholds: Optional[ThresholdsConfig] = None) -> None:
        self.cfg = thresholds or ThresholdsConfig()

    def analyze(self, prep: PreprocessResult) -> EggFeatures:
        """Вычисляет набор признаков в пределах ограничивающего прямоугольника яйца."""
        if not prep.roi_valid or prep.egg_mask is None or prep.l_norm is None:
            return EggFeatures()

        h_full, w_full = prep.egg_mask.shape[:2]
        bx, by, bw, bh = prep.egg_bbox
        pad = 16
        x0 = max(0, bx - pad)
        y0 = max(0, by - pad)
        x1 = min(w_full, bx + bw + pad)
        y1 = min(h_full, by + bh + pad)

        egg_crop = prep.egg_mask[y0:y1, x0:x1]
        l_crop = prep.l_norm[y0:y1, x0:x1]
        g_crop = prep.g_norm[y0:y1, x0:x1]
        b_crop = prep.b_norm[y0:y1, x0:x1]
        r_crop = prep.r_norm[y0:y1, x0:x1]
        l_raw_crop = prep.lab_raw[y0:y1, x0:x1, 0]

        (cx, cy), (minor_d, major_d), angle_deg = prep.egg_ellipse
        minor_r = max(minor_d * 0.5, 20.0)
        major_r = max(major_d * 0.5, 25.0)
        egg_area = max(prep.egg_area, 1.0)

        # Направление главной оси по моментам маски (инвариантно к углу поворота)
        moments = cv2.moments(egg_crop, binaryImage=True)
        theta = 0.5 * np.arctan2(2.0 * moments["mu11"], moments["mu20"] - moments["mu02"])
        ux, uy = float(np.cos(theta)), float(np.sin(theta))

        # Маска внутренней области через быстрый Distance Transform вместо тяжёлой эрозии
        erosion_px = max(12, int(round(0.14 * minor_r)))
        dist_map = cv2.distanceTransform(egg_crop, cv2.DIST_L2, 3)
        inner_crop = (dist_map > float(erosion_px)).astype(np.uint8) * 255
        if cv2.countNonZero(inner_crop) < 500:
            inner_crop = egg_crop.copy()
        safe_shell_crop = (dist_map > 5.0).astype(np.uint8) * 255

        # Воздушная камера в полярной области яйца (broadcast вместо np.mgrid)
        xs = np.arange(x0, x1, dtype=np.float32)[None, :] - cx
        ys = np.arange(y0, y1, dtype=np.float32)[:, None] - cy
        proj_major = xs * ux + ys * uy
        polar_inner = ((np.abs(proj_major) > 0.42 * major_r) & (inner_crop > 0)).astype(
            np.uint8
        ) * 255

        air_crop = np.zeros_like(egg_crop)
        if cv2.countNonZero(polar_inner) > 50:
            p88 = fast_percentile_u8(l_crop[inner_crop > 0], 88.0)
            air_thresh = max(202.0, p88)
            bright_polar = ((l_crop >= air_thresh) & (polar_inner > 0)).astype(np.uint8) * 255
            k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            bright_polar = cv2.morphologyEx(bright_polar, cv2.MORPH_OPEN, k7)
            bright_polar = cv2.morphologyEx(bright_polar, cv2.MORPH_CLOSE, k7)
            air_cnts, _ = cv2.findContours(
                bright_polar, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if air_cnts:
                top_air = max(air_cnts, key=cv2.contourArea)
                if cv2.contourArea(top_air) >= 0.005 * egg_area:
                    cv2.drawContours(air_crop, [top_air], -1, 255, -1)

        air_cell_area_ratio = float(cv2.countNonZero(air_crop)) / egg_area

        # 1. Детекция непрозрачного загрязнения скорлупы (резкий провал во всех каналах, в т.ч. R)
        inner_no_air = cv2.bitwise_and(inner_crop, cv2.bitwise_not(air_crop))
        ref_l_tmp = (
            fast_percentile_u8(l_crop[inner_no_air > 0], 70.0)
            if cv2.countNonZero(inner_no_air) > 50
            else fast_percentile_u8(l_crop[egg_crop > 0], 70.0)
        )
        dirt_raw = (
            (safe_shell_crop > 0)
            & (r_crop < self.cfg.dirt_r_norm_thresh)
            & (l_crop < self.cfg.dirt_l_ratio_thresh * max(ref_l_tmp, 1.0))
        ).astype(np.uint8) * 255

        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        k19 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
        dirt_clean = cv2.morphologyEx(dirt_raw, cv2.MORPH_OPEN, k5)
        dirt_clean = cv2.morphologyEx(dirt_clean, cv2.MORPH_CLOSE, k9)

        dirt_crop = np.zeros_like(egg_crop)
        dirt_cnts, _ = cv2.findContours(dirt_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in dirt_cnts:
            if cv2.contourArea(cnt) >= self.cfg.dirt_min_area_ratio * egg_area:
                cv2.drawContours(dirt_crop, [cnt], -1, 255, -1)

        dirt_area_ratio = float(cv2.countNonZero(dirt_crop)) / egg_area
        has_dirt_defect = dirt_area_ratio >= self.cfg.dirt_min_area_ratio

        # 2. Детекция трещин скорлупы: пик Top-Hat + яркость выше чистой скорлупы + синий просвет
        k_tophat = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self.cfg.crack_tophat_ksize, self.cfg.crack_tophat_ksize)
        )
        tophat = cv2.morphologyEx(l_crop, cv2.MORPH_TOPHAT, k_tophat)
        air_dilated = cv2.dilate(
            air_crop, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        )
        crack_roi = cv2.bitwise_and(safe_shell_crop, cv2.bitwise_not(air_dilated))
        crack_l_floor = max(
            self.cfg.crack_min_l_norm, ref_l_tmp + self.cfg.crack_l_excess_over_ref
        )
        crack_cand = (
            (tophat >= self.cfg.crack_tophat_thresh)
            & (l_crop >= crack_l_floor)
            & (b_crop >= self.cfg.crack_min_b_norm)
            & (crack_roi > 0)
        ).astype(np.uint8) * 255
        crack_cand = cv2.morphologyEx(crack_cand, cv2.MORPH_CLOSE, k5)
        crack_crop, crack_cnt, crack_length_px = _extract_elongated_components(
            crack_cand,
            min_area=self.cfg.crack_min_comp_area,
            min_aspect=self.cfg.crack_min_aspect,
            min_isoperimetric=self.cfg.crack_min_isoperimetric,
            score_map=tophat,
            min_peak_score=self.cfg.crack_tophat_thresh + 6.0,
        )
        crack_length_norm = crack_length_px / max(minor_d, 1.0)
        crack_peak_tophat = (
            float(np.max(tophat[crack_crop > 0])) if cv2.countNonZero(crack_crop) > 0 else 0.0
        )
        has_crack = crack_cnt > 0 and crack_length_norm >= self.cfg.crack_length_norm_thresh
        has_shell_defect = has_crack or has_dirt_defect

        # 3. Оптическая плотность и поиск тени эмбриона (с исключением полутени загрязнения)
        if has_dirt_defect:
            inv_dirt = cv2.bitwise_not(dirt_crop)
            dist_from_dirt = cv2.distanceTransform(inv_dirt, cv2.DIST_L2, 3)
            dirt_free = (dist_from_dirt >= 24.0).astype(np.uint8) * 255
            body_crop = cv2.bitwise_and(inner_no_air, dirt_free)
        else:
            body_crop = inner_no_air
        if cv2.countNonZero(body_crop) < 300:
            body_crop = inner_crop

        body_bool = body_crop > 0
        mean_brightness_raw = float(cv2.mean(l_raw_crop, mask=egg_crop)[0])
        min_brightness_inner = fast_percentile_u8(l_crop[body_bool], 2.0)
        optical_density_index = float(np.clip(1.0 - mean_brightness_raw / 255.0, 0.0, 1.0))

        ref_l = fast_percentile_u8(l_crop[body_bool], 70.0)
        ref_g = fast_percentile_u8(g_crop[body_bool], 70.0)
        # Хроматическая неоднородность R/G внутри тела яйца (каротиноидное поглощение желтка)
        r_sub = r_crop[body_bool][::4].astype(np.float32)
        g_sub = g_crop[body_bool][::4].astype(np.float32)
        if r_sub.size > 20:
            rg_ratio = r_sub / np.maximum(g_sub, 1.0)
            q10, q95 = np.percentile(rg_ratio, [10.0, 95.0])
            soft_yolk_absorption = float(max(0.0, q95 - q10))
        else:
            soft_yolk_absorption = 0.0

        abs_l = np.clip((ref_l - l_crop.astype(np.float32)) / max(ref_l, 1.0), 0.0, 1.0)
        abs_g = np.clip((ref_g - g_crop.astype(np.float32)) / max(ref_g, 1.0), 0.0, 1.0)
        absorption = 0.45 * abs_l + 0.55 * abs_g

        embryo_cand = (
            (absorption >= self.cfg.embryo_absorption_thresh) & body_bool
        ).astype(np.uint8) * 255
        embryo_cand = cv2.morphologyEx(embryo_cand, cv2.MORPH_OPEN, k5)
        k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        embryo_cand = cv2.morphologyEx(embryo_cand, cv2.MORPH_CLOSE, k7)

        gx = cv2.Sobel(g_crop, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g_crop, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = cv2.magnitude(gx, gy)

        embryo_crop = np.zeros_like(egg_crop)
        embryo_contour = None
        embryo_area_ratio = 0.0
        embryo_contrast = 0.0
        embryo_peak_contrast = 0.0
        embryo_edge_gradient = 0.0
        embryo_eccentricity = 0.0
        embryo_solidity = 0.0
        embryo_centrality = 0.0
        embryo_red_green_ratio = 1.0

        emb_cnts, _ = cv2.findContours(embryo_cand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_emb = [
            c for c in emb_cnts if cv2.contourArea(c) >= self.cfg.min_embryo_area_ratio * egg_area
        ]
        if valid_emb:
            best_emb = max(valid_emb, key=cv2.contourArea)
            cv2.drawContours(embryo_crop, [best_emb], -1, 255, -1)
            embryo_contour = best_emb + np.array([[[x0, y0]]], dtype=np.int32)
            emb_bool = embryo_crop > 0

            emb_area = float(cv2.countNonZero(embryo_crop))
            embryo_area_ratio = emb_area / egg_area
            emb_abs_vals = absorption[emb_bool]
            embryo_contrast = float(np.mean(emb_abs_vals))
            embryo_peak_contrast = float(np.percentile(emb_abs_vals, 95))

            border_ring = cv2.subtract(
                cv2.dilate(embryo_crop, k5), cv2.erode(embryo_crop, k5)
            )
            if cv2.countNonZero(border_ring) > 0:
                embryo_edge_gradient = float(cv2.mean(grad_mag, mask=border_ring)[0])

            emb_hull = cv2.convexHull(best_emb)
            embryo_solidity = emb_area / max(float(cv2.contourArea(emb_hull)), 1.0)

            if len(best_emb) >= 5:
                (ecx, ecy), (ea1, ea2), _ = cv2.fitEllipse(best_emb)
                e_major = max(ea1, ea2, 1.0)
                e_minor = min(ea1, ea2)
                embryo_eccentricity = float(np.sqrt(max(0.0, 1.0 - (e_minor / e_major) ** 2)))
            else:
                m_e = cv2.moments(best_emb)
                ecx = m_e["m10"] / max(m_e["m00"], 1.0)
                ecy = m_e["m01"] / max(m_e["m00"], 1.0)

            dist_center = float(np.hypot((ecx + x0) - cx, (ecy + y0) - cy))
            embryo_centrality = float(np.clip(1.0 - dist_center / minor_r, 0.0, 1.0))

            mean_r_emb = float(cv2.mean(r_crop, mask=embryo_crop)[0])
            mean_g_emb = float(cv2.mean(g_crop, mask=embryo_crop)[0])
            embryo_red_green_ratio = mean_r_emb / max(mean_g_emb, 1.0)

        # 4. Детекция кровеносной сосудистой сетки через Black-Hat по зелёному каналу
        high_noise = "HIGH_NOISE_FILTERED" in prep.warnings
        g_smooth = cv2.GaussianBlur(
            g_crop, (5, 5) if high_noise else (3, 3), sigmaX=1.0 if high_noise else 0.6
        )
        k_bh = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self.cfg.vessel_blackhat_ksize, self.cfg.vessel_blackhat_ksize)
        )
        blackhat = cv2.morphologyEx(g_smooth, cv2.MORPH_BLACKHAT, k_bh)

        crack_dilated = cv2.dilate(crack_crop, k9)
        embryo_core_dil = cv2.dilate(embryo_crop, k5)
        vessel_roi = cv2.bitwise_and(body_crop, cv2.bitwise_not(crack_dilated))
        vessel_roi = cv2.bitwise_and(vessel_roi, cv2.bitwise_not(embryo_core_dil))

        vessel_crop = np.zeros_like(egg_crop)
        vessel_segment_count = 0
        vessel_length_norm = 0.0
        vessel_density_pct = 0.0

        roi_px = cv2.countNonZero(vessel_roi)
        if roi_px > 200:
            bh_vals = blackhat[vessel_roi > 0]
            med = fast_percentile_u8(bh_vals, 50.0)
            mad_arr = np.abs(bh_vals.astype(np.int16) - int(med)).astype(np.uint8)
            mad = fast_percentile_u8(mad_arr, 50.0)
            sigma_rob = max(1.4826 * mad, 1.0)
            v_thresh = max(
                self.cfg.vessel_min_thresh, med + self.cfg.vessel_mad_multiplier * sigma_rob
            )

            v_cand = ((blackhat >= v_thresh) & (vessel_roi > 0)).astype(np.uint8) * 255
            v_cand = cv2.morphologyEx(
                v_cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            )
            vessel_crop, vessel_segment_count, vessel_len_px = _extract_elongated_components(
                v_cand,
                min_area=self.cfg.vessel_min_comp_area,
                min_aspect=self.cfg.vessel_min_aspect,
                min_isoperimetric=self.cfg.vessel_min_isoperimetric,
            )
            vessel_density_pct = 100.0 * float(cv2.countNonZero(vessel_crop)) / float(roi_px)
            vessel_length_norm = vessel_len_px / max(minor_d, 1.0)

        # Возвращаем маски в координаты полного кадра для визуализатора
        def _to_full(crop_mask: np.ndarray) -> np.ndarray:
            full = np.zeros((h_full, w_full), dtype=np.uint8)
            full[y0:y1, x0:x1] = crop_mask
            return full

        return EggFeatures(
            egg_area_px=egg_area,
            egg_aspect_ratio=major_d / max(minor_d, 1.0),
            egg_angle_deg=angle_deg,
            mean_brightness_raw=mean_brightness_raw,
            min_brightness_inner=min_brightness_inner,
            optical_density_index=optical_density_index,
            soft_yolk_absorption=soft_yolk_absorption,
            air_cell_area_ratio=air_cell_area_ratio,
            embryo_area_ratio=embryo_area_ratio,
            embryo_contrast=embryo_contrast,
            embryo_peak_contrast=embryo_peak_contrast,
            embryo_edge_gradient=embryo_edge_gradient,
            embryo_eccentricity=embryo_eccentricity,
            embryo_solidity=embryo_solidity,
            embryo_centrality=embryo_centrality,
            embryo_red_green_ratio=embryo_red_green_ratio,
            vessel_density_pct=vessel_density_pct,
            vessel_segment_count=vessel_segment_count,
            vessel_length_norm=vessel_length_norm,
            crack_length_norm=crack_length_norm,
            crack_peak_tophat=crack_peak_tophat,
            has_crack=has_crack,
            dirt_area_ratio=dirt_area_ratio,
            has_dirt_defect=has_dirt_defect,
            has_shell_defect=has_shell_defect,
            embryo_mask=_to_full(embryo_crop),
            embryo_contour=embryo_contour,
            vessel_mask=_to_full(vessel_crop),
            crack_mask=_to_full(crack_crop),
            dirt_mask=_to_full(dirt_crop),
            air_cell_mask=_to_full(air_crop),
        )
