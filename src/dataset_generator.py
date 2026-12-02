"""Генерация тестового набора изображений овоскопирования (1280x720)."""

import json
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .capture import write_image_unicode

logger = logging.getLogger(__name__)


def _create_smooth_noise(
    rng: np.random.Generator, height: int, width: int, sigma: float
) -> np.ndarray:
    """Генерирует пространственно-коррелированный гауссов шум в диапазоне [-1, 1]."""
    raw = rng.normal(0.0, 1.0, size=(height, width)).astype(np.float32)
    smoothed = cv2.GaussianBlur(raw, (0, 0), sigmaX=sigma, sigmaY=sigma)
    std = float(np.std(smoothed))
    if std > 1e-6:
        smoothed /= std
    return smoothed


def _draw_vascular_tree(
    vessel_layer: np.ndarray,
    rng: np.random.Generator,
    origin: tuple[float, float],
    angle_rad: float,
    length: float,
    thickness: float,
    intensity: float,
    depth: int,
) -> None:
    """Построение ветвящейся сетки сосудов на карте поглощения."""
    if depth <= 0 or length < 8.0 or thickness < 0.7:
        return

    steps = max(4, int(length / 9))
    step_len = length / steps
    x, y = origin
    cur_angle = angle_rad

    for i in range(steps):
        cur_angle += float(rng.uniform(-0.24, 0.24))
        nx = x + np.cos(cur_angle) * step_len
        ny = y + np.sin(cur_angle) * step_len
        cv2.line(
            vessel_layer,
            (int(round(x)), int(round(y))),
            (int(round(nx)), int(round(ny))),
            float(intensity),
            thickness=max(1, int(round(thickness))),
            lineType=cv2.LINE_AA,
        )
        # Боковые капиллярные ответвления вдоль ветки
        if depth >= 2 and i in (steps // 3, (2 * steps) // 3) and rng.random() < 0.85:
            side = 1.0 if rng.random() < 0.5 else -1.0
            _draw_vascular_tree(
                vessel_layer,
                rng,
                (nx, ny),
                cur_angle + side * float(rng.uniform(0.45, 0.95)),
                length * float(rng.uniform(0.48, 0.68)),
                thickness * 0.68,
                intensity * 0.82,
                depth - 1,
            )
        x, y = nx, ny

    # Продолжение бифуркации на конце сегмента
    if depth > 1:
        spread = float(rng.uniform(0.32, 0.62))
        for sign in (-1.0, 1.0):
            if rng.random() < 0.9:
                _draw_vascular_tree(
                    vessel_layer,
                    rng,
                    (x, y),
                    cur_angle + sign * spread + float(rng.uniform(-0.15, 0.15)),
                    length * float(rng.uniform(0.60, 0.78)),
                    thickness * 0.72,
                    intensity * 0.88,
                    depth - 1,
                )


def _render_candled_egg(
    rng: np.random.Generator,
    width: int = 1280,
    height: int = 720,
    center: tuple[float, float] = (640.0, 360.0),
    scale: float = 1.0,
    angle_deg: float = 0.0,
    backlight_gain: float = 1.0,
    embryo_cfg: dict[str, Any] | None = None,
    yolk_cfg: dict[str, Any] | None = None,
    vessel_cfg: dict[str, Any] | None = None,
    crack_cfg: dict[str, Any] | None = None,
    dirt_cfg: dict[str, Any] | None = None,
    sensor_noise_sigma: float = 1.8,
    salt_pepper_prob: float = 0.0,
) -> np.ndarray:
    """Отрисовка модели яйца на просвет (BGR uint8)."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

    # Тёмный фон камеры овоскопа с лёгкой радиальной виньеткой
    cx_frame, cy_frame = width * 0.5, height * 0.5
    frame_r = np.sqrt(((xx - cx_frame) / (width * 0.6)) ** 2 + ((yy - cy_frame) / (height * 0.6)) ** 2)
    bg_b = np.clip(14.0 - 4.5 * frame_r, 5.0, 16.0)
    bg_g = np.clip(11.0 - 3.5 * frame_r, 4.0, 13.0)
    bg_r = np.clip(10.0 - 3.0 * frame_r, 4.0, 12.0)

    # Переход в локальную систему координат яйца с учётом смещения и поворота
    dx = xx - float(center[0])
    dy = yy - float(center[1])
    rad = np.deg2rad(angle_deg)
    cos_a, sin_a = float(np.cos(rad)), float(np.sin(rad))
    lx = dx * cos_a + dy * sin_a
    ly = -dx * sin_a + dy * cos_a

    major_r = 250.0 * scale
    minor_r = 182.0 * scale
    u = ly / major_r
    taper = np.clip(1.0 - 0.16 * u, 0.78, 1.22)
    rho = np.sqrt((lx / (minor_r * taper)) ** 2 + u**2)
    egg_mask_f = np.clip((1.012 - rho) * 42.0, 0.0, 1.0)

    # Слабый тёплый ореол рассеяния вокруг скорлупы на тёмном фоне
    halo = np.exp(-np.maximum(rho - 0.98, 0.0) ** 2 / 0.015) * (1.0 - egg_mask_f)
    bg_r += halo * 24.0 * backlight_gain
    bg_g += halo * 11.0 * backlight_gain
    bg_b += halo * 3.0 * backlight_gain

    # Базовое подповерхностное просвечивание скорлупы (янтарно-оранжевое свечение)
    limb = np.clip(1.0 - 0.30 * (rho**2.1), 0.52, 1.0)
    pore_coarse = _create_smooth_noise(rng, height, width, sigma=18.0)
    pore_fine = _create_smooth_noise(rng, height, width, sigma=2.6)
    shell_tex = 1.0 + 0.035 * pore_coarse + 0.022 * pore_fine

    egg_r = 236.0 * limb * shell_tex
    egg_g = 158.0 * limb * shell_tex
    egg_b = 52.0 * limb * shell_tex

    # Воздушная камера (пуга) в верхней тупой части яйца (u < -0.66)
    air_u = (u + 0.85) / 0.24
    air_x = lx / (minor_r * 0.72)
    air_dist = np.sqrt(air_x**2 + air_u**2)
    air_zone = np.clip((1.0 - air_dist) * 3.0, 0.0, 1.0) * (u < -0.58).astype(np.float32)
    air_zone = cv2.GaussianBlur(air_zone, (0, 0), sigmaX=7.0, sigmaY=7.0)
    egg_r = egg_r * (1.0 - 0.25 * air_zone) + 252.0 * (0.25 * air_zone)
    egg_g = egg_g * (1.0 - 0.45 * air_zone) + 232.0 * (0.45 * air_zone)
    egg_b = egg_b * (1.0 - 0.55 * air_zone) + 150.0 * (0.55 * air_zone)

    # Смещённый желток в неоплодотворённом яйце (крупная размытая тень без резкой границы)
    if yolk_cfg:
        yx = float(yolk_cfg.get("dx", 42.0)) * scale
        yy_off = float(yolk_cfg.get("dy", -15.0)) * scale
        y_rad = float(yolk_cfg.get("radius", 88.0)) * scale
        y_strength = float(yolk_cfg.get("strength", 0.26))
        yd = np.sqrt((lx - yx) ** 2 + (ly - yy_off) ** 2) / y_rad
        yolk_blob = np.clip(1.0 - yd**2, 0.0, 1.0) ** 1.4
        yolk_blob = cv2.GaussianBlur(yolk_blob, (0, 0), sigmaX=24.0 * scale, sigmaY=24.0 * scale)
        egg_r *= 1.0 - 0.06 * y_strength * yolk_blob
        egg_g *= 1.0 - 0.44 * y_strength * yolk_blob
        egg_b *= 1.0 - 0.70 * y_strength * yolk_blob

    # Плотная тень эмбриона (голова + тело + оптическая полутень)
    if embryo_cfg:
        ex = float(embryo_cfg.get("dx", -10.0)) * scale
        ey = float(embryo_cfg.get("dy", -12.0)) * scale
        esize = float(embryo_cfg.get("size", 1.0)) * scale
        estrength = float(embryo_cfg.get("strength", 0.85))

        # С-образная форма зародыша из двух перекрывающихся эллипсоидов (голова и туловище)
        d_head = np.sqrt(((lx - (ex - 16 * esize)) / (32 * esize)) ** 2 + ((ly - (ey - 18 * esize)) / (27 * esize)) ** 2)
        d_body = np.sqrt(((lx - (ex + 14 * esize)) / (28 * esize)) ** 2 + ((ly - (ey + 20 * esize)) / (42 * esize)) ** 2)
        d_core = np.minimum(d_head, d_body)

        core_sharp = np.clip((1.05 - d_core) * 2.2, 0.0, 1.0)
        core_sharp = cv2.GaussianBlur(core_sharp, (0, 0), sigmaX=4.5 * scale, sigmaY=4.5 * scale)
        halo_soft = np.exp(-np.maximum(d_core - 0.4, 0.0) ** 2 / 0.75)
        halo_soft = cv2.GaussianBlur(halo_soft, (0, 0), sigmaX=12.0 * scale, sigmaY=12.0 * scale)

        absorb = np.clip(estrength * (0.76 * core_sharp + 0.28 * halo_soft), 0.0, 0.94)
        # Эмбрион сильнее поглощает зелёный и синий свет, оставляя бордово-красный оттенок
        egg_r *= 1.0 - 0.62 * absorb
        egg_g *= 1.0 - 0.88 * absorb
        egg_b *= 1.0 - 0.94 * absorb

    # Ветвящаяся кровеносная сосудистая сетка
    if vessel_cfg:
        v_layer = np.zeros((height, width), dtype=np.float32)
        cx_egg, cy_egg = float(center[0]), float(center[1])
        vx_off = float(vessel_cfg.get("dx", -6.0)) * scale
        vy_off = float(vessel_cfg.get("dy", -10.0)) * scale
        # Переводим смещение из локальных координат яйца в мировые
        ox = cx_egg + vx_off * cos_a - vy_off * sin_a
        oy = cy_egg + vx_off * sin_a + vy_off * cos_a

        branches = int(vessel_cfg.get("branches", 6))
        v_len = float(vessel_cfg.get("length", 68.0)) * scale
        v_strength = float(vessel_cfg.get("strength", 0.78))
        base_angles = np.linspace(0, 2 * np.pi, branches, endpoint=False) + np.deg2rad(angle_deg)
        for ba in base_angles:
            _draw_vascular_tree(
                v_layer,
                rng,
                (ox, oy),
                float(ba + rng.uniform(-0.22, 0.22)),
                v_len * float(rng.uniform(0.85, 1.15)),
                thickness=2.5 * scale,
                intensity=1.0,
                depth=int(vessel_cfg.get("depth", 3)),
            )
        # Ограничиваем сосуды внутренней областью яйца и имитируем рассеяние скорлупой
        v_layer *= np.clip((0.92 - rho) * 10.0, 0.0, 1.0)
        v_layer = cv2.GaussianBlur(v_layer, (3, 3), sigmaX=0.9)
        v_abs = np.clip(v_layer * v_strength, 0.0, 0.85)
        egg_r *= 1.0 - 0.24 * v_abs
        egg_g *= 1.0 - 0.72 * v_abs
        egg_b *= 1.0 - 0.78 * v_abs

    # Дефект скорлупы 1: яркая трещина-просвет
    if crack_cfg:
        c_layer = np.zeros((height, width), dtype=np.float32)
        pts = np.array(crack_cfg.get("points"), dtype=np.float32)
        pts_world = []
        for px_loc, py_loc in pts:
            px_s, py_s = px_loc * scale, py_loc * scale
            wx = center[0] + px_s * cos_a - py_s * sin_a
            wy = center[1] + px_s * sin_a + py_s * cos_a
            pts_world.append((int(round(wx)), int(round(wy))))
        for i in range(len(pts_world) - 1):
            cv2.line(c_layer, pts_world[i], pts_world[i + 1], 1.0, thickness=2, lineType=cv2.LINE_AA)
        c_layer *= np.clip((0.96 - rho) * 16.0, 0.0, 1.0)
        c_layer = cv2.GaussianBlur(c_layer, (3, 3), sigmaX=0.65)
        egg_r = np.clip(egg_r + c_layer * 95.0, 0.0, 255.0)
        egg_g = np.clip(egg_g + c_layer * 135.0, 0.0, 255.0)
        egg_b = np.clip(egg_b + c_layer * 185.0, 0.0, 255.0)

    # Дефект скорлупы 2: непрозрачное краевое пятно загрязнения
    if dirt_cfg:
        d_layer = np.zeros((height, width), dtype=np.float32)
        dc_loc = dirt_cfg.get("center", (105.0, 95.0))
        wx = center[0] + dc_loc[0] * scale * cos_a - dc_loc[1] * scale * sin_a
        wy = center[1] + dc_loc[0] * scale * sin_a + dc_loc[1] * scale * cos_a
        rad_dirt = float(dirt_cfg.get("radius", 34.0)) * scale
        cv2.ellipse(
            d_layer,
            (int(round(wx)), int(round(wy))),
            (int(rad_dirt * 1.15), int(rad_dirt * 0.78)),
            angle_deg + 28.0,
            0,
            360,
            1.0,
            -1,
        )
        # Неровный край загрязнения
        blob_noise = _create_smooth_noise(rng, height, width, sigma=8.0)
        d_layer = np.clip(d_layer + 0.16 * blob_noise * (d_layer > 0.1), 0.0, 1.0)
        d_layer = cv2.GaussianBlur(d_layer, (5, 5), sigmaX=1.4)
        d_layer *= np.clip((0.995 - rho) * 18.0, 0.0, 1.0)
        # Непрозрачная грязь полностью гасит просвет во всех каналах, включая красный
        egg_r *= 1.0 - 0.93 * d_layer
        egg_g *= 1.0 - 0.94 * d_layer
        egg_b *= 1.0 - 0.92 * d_layer

    # Масштабируем интенсивность яйца по уровню подсветки и смешиваем с фоном
    egg_r *= backlight_gain
    egg_g *= backlight_gain
    egg_b *= backlight_gain

    out_r = bg_r * (1.0 - egg_mask_f) + egg_r * egg_mask_f
    out_g = bg_g * (1.0 - egg_mask_f) + egg_g * egg_mask_f
    out_b = bg_b * (1.0 - egg_mask_f) + egg_b * egg_mask_f

    img_bgr = np.stack([out_b, out_g, out_r], axis=-1).astype(np.float32)

    # Шум матрицы камеры
    if sensor_noise_sigma > 0:
        img_bgr += rng.normal(0.0, sensor_noise_sigma, size=img_bgr.shape).astype(np.float32)

    img_u8 = np.clip(img_bgr, 0.0, 255.0).astype(np.uint8)

    # Импульсный шум для проверки медианного фильтра
    if salt_pepper_prob > 0:
        sp_mask = rng.random((height, width))
        img_u8[sp_mask < (salt_pepper_prob * 0.5)] = 245
        img_u8[(sp_mask >= (salt_pepper_prob * 0.5)) & (sp_mask < salt_pepper_prob)] = 4

    return img_u8


def _render_empty_dark_frame(
    rng: np.random.Generator, width: int = 1280, height: int = 720
) -> np.ndarray:
    """Генерирует аварийный тёмный кадр без объекта / с отключённой подсветкой."""
    base = np.full((height, width, 3), fill_value=8.0, dtype=np.float32)
    noise = rng.normal(0.0, 3.2, size=(height, width, 3)).astype(np.float32)
    return np.clip(base + noise, 0.0, 255.0).astype(np.uint8)


def generate_synthetic_dataset(dataset_dir: Path, seed: int = 42) -> list[dict[str, Any]]:
    """Создаёт набор из 8 тестовых кадров овоскопирования и файл эталонной разметки."""
    target_dir = Path(dataset_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    scenarios: list[dict[str, Any]] = [
        {
            "filename": "egg_01_embryo_norm.png",
            "expected_status": "EMBRYO_DETECTED",
            "expected_sub_status": "FERTILE_NORMAL",
            "description": "Нормальное оплодотворённое яйцо (6–7 сутки): плотный эмбрион, развитая сосудистая сеть, воздушная камера сверху.",
            "render_fn": lambda: _render_candled_egg(
                rng,
                center=(640.0, 360.0),
                scale=1.0,
                angle_deg=0.0,
                backlight_gain=1.0,
                embryo_cfg={"dx": -8.0, "dy": -8.0, "size": 1.05, "strength": 0.90},
                vessel_cfg={"dx": -4.0, "dy": -6.0, "branches": 7, "length": 78.0, "strength": 0.84, "depth": 3},
            ),
        },
        {
            "filename": "egg_02_embryo_early.png",
            "expected_status": "EMBRYO_DETECTED",
            "expected_sub_status": "FERTILE_EARLY",
            "description": "Ранняя стадия развития (4–5 сутки): компактная умеренная тень зародыша и тонкая радиальная сосудистая сетка.",
            "render_fn": lambda: _render_candled_egg(
                rng,
                center=(640.0, 360.0),
                scale=1.0,
                angle_deg=3.0,
                backlight_gain=1.02,
                embryo_cfg={"dx": 14.0, "dy": -22.0, "size": 0.64, "strength": 0.68},
                vessel_cfg={"dx": 14.0, "dy": -20.0, "branches": 6, "length": 64.0, "strength": 0.72, "depth": 3},
            ),
        },
        {
            "filename": "egg_03_infertile_clear.png",
            "expected_status": "NO_EMBRYO",
            "expected_sub_status": "INFERTILE_CLEAR",
            "description": "Неоплодотворённое «светлое» яйцо: равномерное жёлто-оранжевое свечение, воздушная камера сверху, ядро и сосуды отсутствуют.",
            "render_fn": lambda: _render_candled_egg(
                rng,
                center=(640.0, 360.0),
                scale=1.0,
                angle_deg=0.0,
                backlight_gain=1.04,
            ),
        },
        {
            "filename": "egg_04_infertile_yolk.png",
            "expected_status": "NO_EMBRYO",
            "expected_sub_status": "INFERTILE_YOLK_SHIFT",
            "description": "Неоплодотворённое яйцо со смещённым желтком (пограничный случай): размытое тёплое пятно без резкой границы и без сосудов.",
            "render_fn": lambda: _render_candled_egg(
                rng,
                center=(640.0, 360.0),
                scale=1.0,
                angle_deg=-4.0,
                backlight_gain=0.98,
                yolk_cfg={"dx": 45.0, "dy": 18.0, "radius": 92.0, "strength": 0.34},
            ),
        },
        {
            "filename": "egg_05_defect_crack.png",
            "expected_status": "NO_EMBRYO",
            "expected_sub_status": "SHELL_DEFECT",
            "description": "Дефект скорлупы: яркая зигзагообразная трещина на просвет и непрозрачное пятно загрязнения на краю скорлупы.",
            "render_fn": lambda: _render_candled_egg(
                rng,
                center=(640.0, 360.0),
                scale=1.0,
                angle_deg=0.0,
                backlight_gain=1.0,
                crack_cfg={
                    "points": [
                        (-95, -52),
                        (-52, -30),
                        (-12, -38),
                        (28, -14),
                        (68, -22),
                        (108, 4),
                    ]
                },
                dirt_cfg={"center": (92.0, 125.0), "radius": 38.0},
            ),
        },
        {
            "filename": "egg_06_low_light_noise.png",
            "expected_status": "EMBRYO_DETECTED",
            "expected_sub_status": "FERTILE_NORMAL",
            "description": "Пограничный случай: оплодотворённое яйцо при заниженной яркости подсветки (42%), гауссовом и импульсном шуме матрицы.",
            "render_fn": lambda: _render_candled_egg(
                rng,
                center=(685.0, 378.0),
                scale=0.97,
                angle_deg=-7.0,
                backlight_gain=0.42,
                embryo_cfg={"dx": -12.0, "dy": -5.0, "size": 1.0, "strength": 0.88},
                vessel_cfg={"dx": -8.0, "dy": -4.0, "branches": 6, "length": 72.0, "strength": 0.82, "depth": 3},
                sensor_noise_sigma=9.0,
                salt_pepper_prob=0.0035,
            ),
        },
        {
            "filename": "egg_07_embryo_shifted.png",
            "expected_status": "EMBRYO_DETECTED",
            "expected_sub_status": "FERTILE_NORMAL",
            "description": "Оплодотворённое яйцо со смещением позиции, наклоном на +22 градуса и уменьшенным масштабом (0.86x).",
            "render_fn": lambda: _render_candled_egg(
                rng,
                center=(510.0, 325.0),
                scale=0.86,
                angle_deg=22.0,
                backlight_gain=0.96,
                embryo_cfg={"dx": 6.0, "dy": -10.0, "size": 1.0, "strength": 0.86},
                vessel_cfg={"dx": 6.0, "dy": -8.0, "branches": 6, "length": 70.0, "strength": 0.80, "depth": 3},
            ),
        },
        {
            "filename": "egg_08_error_empty_dark.png",
            "expected_status": "ERROR_FRAME",
            "expected_sub_status": "NO_OBJECT_OR_BACKLIGHT_OFF",
            "description": "Аварийный кадр: отсутствие объекта в зоне контроля или отказ светодиодной подсветки овоскопа.",
            "render_fn": lambda: _render_empty_dark_frame(rng),
        },
    ]

    ground_truth: list[dict[str, Any]] = []
    for item in scenarios:
        img = item["render_fn"]()
        out_path = target_dir / item["filename"]
        if not write_image_unicode(out_path, img):
            raise RuntimeError(f"Не удалось сохранить тестовое изображение: {out_path}")
        ground_truth.append(
            {
                "filename": item["filename"],
                "expected_status": item["expected_status"],
                "expected_sub_status": item["expected_sub_status"],
                "description": item["description"],
            }
        )
        logger.info("Сгенерирован тестовый кадр: %s", out_path.name)

    gt_path = target_dir / "ground_truth.json"
    gt_path.write_text(
        json.dumps(ground_truth, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return ground_truth
