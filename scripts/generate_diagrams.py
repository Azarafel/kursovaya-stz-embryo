"""Генератор инженерных схем для курсовой работы СТЗ овоскопирования (Pillow 2x LANCZOS, 300 DPI)."""

from pathlib import Path
from typing import Iterable, Sequence

from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DIAGRAMS_DIR = PROJECT_ROOT / "diagrams"

# Палитра: чистый белый фон и сдержанная инженерная цветовая система
BG_WHITE = (255, 255, 255)
INK_DARK = (26, 32, 44)
INK_MUTED = (74, 85, 104)
GRID_LIGHT = (226, 232, 240)

BLUE_FILL = (235, 244, 255)
BLUE_HDR = (37, 99, 235)
BLUE_LINE = (30, 64, 175)

GREEN_FILL = (236, 253, 245)
GREEN_HDR = (22, 163, 74)
GREEN_LINE = (21, 128, 61)

RED_FILL = (254, 242, 242)
RED_HDR = (220, 38, 38)
RED_LINE = (185, 28, 28)

AMBER_FILL = (255, 247, 237)
AMBER_HDR = (217, 119, 6)
AMBER_LINE = (180, 83, 9)

PURPLE_FILL = (245, 243, 255)
PURPLE_HDR = (124, 58, 237)
PURPLE_LINE = (109, 40, 217)

SLATE_FILL = (248, 250, 252)
SLATE_HDR = (51, 65, 85)
SLATE_LINE = (71, 85, 105)

TEAL_FILL = (240, 253, 250)
TEAL_HDR = (13, 148, 136)
TEAL_LINE = (15, 118, 110)


class DiagramCanvas:
    """Холст с 2x-суперсэмплингом и точным размещением кириллических подписей."""

    def __init__(self, width: int, height: int, scale: int = 2) -> None:
        self.width = width
        self.height = height
        self.scale = scale
        self.img = Image.new("RGB", (width * scale, height * scale), BG_WHITE)
        self.draw = ImageDraw.Draw(self.img)
        self._fonts: dict[tuple[int, bool, bool], ImageFont.FreeTypeFont] = {}

    def font(self, size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
        key = (size, bold, mono)
        if key in self._fonts:
            return self._fonts[key]
        if mono:
            candidates = [r"C:\Windows\Fonts\consolab.ttf" if bold else r"C:\Windows\Fonts\consola.ttf"]
        elif bold:
            candidates = [r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\calibrib.ttf"]
        else:
            candidates = [r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\calibri.ttf"]
        loaded = None
        for path in candidates:
            if Path(path).is_file():
                try:
                    loaded = ImageFont.truetype(path, size=size * self.scale)
                    break
                except OSError:
                    continue
        if loaded is None:
            loaded = ImageFont.load_default()
        self._fonts[key] = loaded
        return loaded

    def _s(self, val: float) -> int:
        return int(round(val * self.scale))

    def _pts(self, pts: Sequence[tuple[float, float]]) -> list[tuple[int, int]]:
        return [(self._s(x), self._s(y)) for x, y in pts]

    def _measure_line(self, text: str, fnt: ImageFont.FreeTypeFont) -> tuple[int, int]:
        if not text:
            return 0, int(fnt.size * 1.1)
        box = self.draw.textbbox((0, 0), text, font=fnt)
        return box[2] - box[0], box[3] - box[1]

    def wrap_text(self, text: str, max_w: float, fnt: ImageFont.FreeTypeFont) -> list[str]:
        max_px = self._s(max_w)
        lines: list[str] = []
        for para in text.split("\n"):
            words = para.split(" ")
            cur = ""
            for w in words:
                cand = f"{cur} {w}".strip()
                cw, _ = self._measure_line(cand, fnt)
                if cw <= max_px or not cur:
                    cur = cand
                else:
                    lines.append(cur)
                    cur = w
            if cur or not para:
                lines.append(cur)
        return lines

    def draw_text_block(
        self,
        cx: float,
        cy: float,
        text: str,
        size: int = 16,
        bold: bool = False,
        color: tuple[int, int, int] = INK_DARK,
        max_w: float = 500,
        align: str = "center",
        valign: str = "center",
        line_gap: int = 5,
        mono: bool = False,
    ) -> tuple[float, float]:
        fnt = self.font(size, bold=bold, mono=mono)
        lines = self.wrap_text(text, max_w, fnt)
        line_h = int(size * self.scale * 1.24)
        gap_s = self._s(line_gap)
        widths = [self._measure_line(ln, fnt)[0] for ln in lines]
        total_h = len(lines) * line_h + max(0, len(lines) - 1) * gap_s
        max_line_w = max(widths) if widths else 0

        y_start = self._s(cy)
        if valign == "center":
            y_start -= total_h // 2
        elif valign == "bottom":
            y_start -= total_h

        for i, ln in enumerate(lines):
            lw = widths[i]
            if align == "center":
                lx = self._s(cx) - lw // 2
            elif align == "right":
                lx = self._s(cx) - lw
            else:
                lx = self._s(cx)
            ly = y_start + i * (line_h + gap_s)
            self.draw.text((lx, ly), ln, font=fnt, fill=color)

        return max_line_w / self.scale, total_h / self.scale

    def draw_title(self, title: str, subtitle: str = "") -> None:
        self.draw_text_block(
            self.width / 2,
            34,
            title,
            size=24,
            bold=True,
            color=INK_DARK,
            max_w=self.width - 80,
        )
        if subtitle:
            self.draw_text_block(
                self.width / 2,
                64,
                subtitle,
                size=15,
                bold=False,
                color=INK_MUTED,
                max_w=self.width - 100,
            )
        y_line = 86 if subtitle else 62
        self.draw.line(
            [(self._s(50), self._s(y_line)), (self._s(self.width - 50), self._s(y_line))],
            fill=GRID_LIGHT,
            width=self._s(2),
        )

    def draw_group_frame(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        border: tuple[int, int, int] = SLATE_LINE,
        fill: tuple[int, int, int] = SLATE_FILL,
        title_fill: tuple[int, int, int] = SLATE_HDR,
    ) -> None:
        x0, y0, x1, y1 = self._s(x), self._s(y), self._s(x + w), self._s(y + h)
        r = self._s(12)
        self.draw.rounded_rectangle([x0, y0, x1, y1], radius=r, fill=fill, outline=border, width=self._s(2))
        fnt = self.font(15, bold=True)
        tw, _ = self._measure_line(title, fnt)
        pw = tw / self.scale + 28
        self.draw.rounded_rectangle(
            [self._s(x + 18), self._s(y - 16), self._s(x + 18 + pw), self._s(y + 14)],
            radius=self._s(6),
            fill=title_fill,
        )
        self.draw_text_block(
            x + 18 + pw / 2, y - 1, title, size=15, bold=True, color=BG_WHITE, max_w=pw - 8
        )

    def draw_card(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        body: str = "",
        fill: tuple[int, int, int] = BLUE_FILL,
        border: tuple[int, int, int] = BLUE_LINE,
        header_fill: tuple[int, int, int] | None = None,
        radius: int = 10,
        title_size: int = 17,
        body_size: int = 14,
    ) -> None:
        x0, y0, x1, y1 = self._s(x), self._s(y), self._s(x + w), self._s(y + h)
        r = self._s(radius)
        self.draw.rounded_rectangle([x0, y0, x1, y1], radius=r, fill=fill, outline=border, width=self._s(2.2))

        if header_fill is not None:
            hdr_h = min(44, h * 0.34)
            yh = self._s(y + hdr_h)
            self.draw.rounded_rectangle([x0, y0, x1, yh], radius=r, fill=header_fill)
            # Сглаживаем нижние углы шапки
            self.draw.rectangle([x0, yh - r, x1, yh], fill=header_fill)
            self.draw.rounded_rectangle([x0, y0, x1, y1], radius=r, outline=border, width=self._s(2.2))
            self.draw_text_block(
                x + w / 2, y + hdr_h / 2, title, size=title_size, bold=True, color=BG_WHITE, max_w=w - 18
            )
            if body:
                self.draw_text_block(
                    x + w / 2,
                    y + hdr_h + (h - hdr_h) / 2,
                    body,
                    size=body_size,
                    bold=False,
                    color=INK_DARK,
                    max_w=w - 22,
                )
        else:
            if body:
                self.draw_text_block(
                    x + w / 2, y + h * 0.30, title, size=title_size, bold=True, color=INK_DARK, max_w=w - 20
                )
                self.draw_text_block(
                    x + w / 2, y + h * 0.67, body, size=body_size, bold=False, color=INK_MUTED, max_w=w - 20
                )
            else:
                self.draw_text_block(
                    x + w / 2, y + h / 2, title, size=title_size, bold=True, color=INK_DARK, max_w=w - 20
                )

    def draw_terminator(
        self,
        cx: float,
        cy: float,
        w: float,
        h: float,
        text: str,
        fill: tuple[int, int, int] = SLATE_FILL,
        border: tuple[int, int, int] = SLATE_LINE,
    ) -> None:
        x0, y0 = self._s(cx - w / 2), self._s(cy - h / 2)
        x1, y1 = self._s(cx + w / 2), self._s(cy + h / 2)
        self.draw.rounded_rectangle(
            [x0, y0, x1, y1], radius=self._s(h / 2), fill=fill, outline=border, width=self._s(2.5)
        )
        self.draw_text_block(cx, cy, text, size=18, bold=True, color=INK_DARK, max_w=w - 28)

    def draw_process(
        self,
        cx: float,
        cy: float,
        w: float,
        h: float,
        text: str,
        fill: tuple[int, int, int] = BLUE_FILL,
        border: tuple[int, int, int] = BLUE_LINE,
        size: int = 16,
        bold: bool = False,
    ) -> None:
        x0, y0 = self._s(cx - w / 2), self._s(cy - h / 2)
        x1, y1 = self._s(cx + w / 2), self._s(cy + h / 2)
        self.draw.rectangle([x0, y0, x1, y1], fill=fill, outline=border, width=self._s(2.2))
        self.draw_text_block(cx, cy, text, size=size, bold=bold, color=INK_DARK, max_w=w - 24)

    def draw_parallelogram(
        self,
        cx: float,
        cy: float,
        w: float,
        h: float,
        text: str,
        skew: float = 26.0,
        fill: tuple[int, int, int] = TEAL_FILL,
        border: tuple[int, int, int] = TEAL_LINE,
        size: int = 16,
    ) -> None:
        pts = [
            (cx - w / 2 + skew, cy - h / 2),
            (cx + w / 2 + skew, cy - h / 2),
            (cx + w / 2 - skew, cy + h / 2),
            (cx - w / 2 - skew, cy + h / 2),
        ]
        self.draw.polygon(self._pts(pts), fill=fill, outline=border, width=self._s(2.2))
        self.draw_text_block(cx, cy, text, size=size, bold=False, color=INK_DARK, max_w=w - 2 * skew - 14)

    def draw_diamond(
        self,
        cx: float,
        cy: float,
        w: float,
        h: float,
        text: str,
        fill: tuple[int, int, int] = AMBER_FILL,
        border: tuple[int, int, int] = AMBER_LINE,
        size: int = 16,
    ) -> None:
        pts = [
            (cx, cy - h / 2),
            (cx + w / 2, cy),
            (cx, cy + h / 2),
            (cx - w / 2, cy),
        ]
        self.draw.polygon(self._pts(pts), fill=fill, outline=border, width=self._s(2.2))
        self.draw_text_block(cx, cy, text, size=size, bold=True, color=INK_DARK, max_w=w * 0.58)

    def draw_dashed_segment(
        self,
        p1: tuple[float, float],
        p2: tuple[float, float],
        color: tuple[int, int, int] = INK_MUTED,
        width: float = 2.0,
        dash: float = 10.0,
        gap: float = 6.0,
    ) -> None:
        x0, y0 = p1
        x1, y1 = p2
        dist = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        if dist < 1e-3:
            return
        ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
        pos = 0.0
        w_s = self._s(width)
        while pos < dist:
            end = min(pos + dash, dist)
            self.draw.line(
                [(self._s(x0 + ux * pos), self._s(y0 + uy * pos)), (self._s(x0 + ux * end), self._s(y0 + uy * end))],
                fill=color,
                width=w_s,
            )
            pos += dash + gap

    def draw_dashdot_segment(
        self,
        p1: tuple[float, float],
        p2: tuple[float, float],
        color: tuple[int, int, int] = INK_MUTED,
        width: float = 1.4,
    ) -> None:
        x0, y0 = p1
        x1, y1 = p2
        dist = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        if dist < 1e-3:
            return
        ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
        pos = 0.0
        w_s = self._s(width)
        step = 0
        while pos < dist:
            seg = 16.0 if step % 2 == 0 else 3.0
            end = min(pos + seg, dist)
            self.draw.line(
                [(self._s(x0 + ux * pos), self._s(y0 + uy * pos)), (self._s(x0 + ux * end), self._s(y0 + uy * end))],
                fill=color,
                width=w_s,
            )
            pos += seg + 5.0
            step += 1

    def draw_label_pill(
        self,
        cx: float,
        cy: float,
        text: str,
        size: int = 13,
        color: tuple[int, int, int] = INK_DARK,
        border: tuple[int, int, int] | None = GRID_LIGHT,
        fill: tuple[int, int, int] = BG_WHITE,
        bold: bool = True,
        max_w: float = 360,
    ) -> None:
        fnt = self.font(size, bold=bold)
        lines = self.wrap_text(text, max_w, fnt)
        line_h = int(size * self.scale * 1.24)
        gap_s = self._s(3)
        widths = [self._measure_line(ln, fnt)[0] for ln in lines]
        bw = (max(widths) / self.scale if widths else 10) + 14
        bh = (len(lines) * line_h + max(0, len(lines) - 1) * gap_s) / self.scale + 8
        self.draw.rounded_rectangle(
            [self._s(cx - bw / 2), self._s(cy - bh / 2), self._s(cx + bw / 2), self._s(cy + bh / 2)],
            radius=self._s(5),
            fill=fill,
            outline=border,
            width=self._s(1.2) if border else 0,
        )
        self.draw_text_block(cx, cy, text, size=size, bold=bold, color=color, max_w=max_w, line_gap=3)

    def draw_arrow(
        self,
        pts: Sequence[tuple[float, float]],
        color: tuple[int, int, int] = INK_DARK,
        width: float = 2.4,
        dashed: bool = False,
        bidirectional: bool = False,
        label: str | None = None,
        label_pos: tuple[float, float] | None = None,
        label_size: int = 13,
        label_color: tuple[int, int, int] | None = None,
    ) -> None:
        if len(pts) < 2:
            return
        w_s = self._s(width)
        for i in range(len(pts) - 1):
            p1, p2 = pts[i], pts[i + 1]
            if dashed:
                self.draw_dashed_segment(p1, p2, color=color, width=width)
            else:
                self.draw.line(self._pts([p1, p2]), fill=color, width=w_s)

        self._draw_arrowhead(pts[-2], pts[-1], color=color, head_len=12.0, head_w=5.5)
        if bidirectional:
            self._draw_arrowhead(pts[1], pts[0], color=color, head_len=12.0, head_w=5.5)

        if label:
            if label_pos is None:
                mid_idx = len(pts) // 2 - 1
                lx = (pts[mid_idx][0] + pts[mid_idx + 1][0]) * 0.5
                ly = (pts[mid_idx][1] + pts[mid_idx + 1][1]) * 0.5
            else:
                lx, ly = label_pos
            self.draw_label_pill(
                lx,
                ly,
                label,
                size=label_size,
                color=label_color or color,
                border=GRID_LIGHT,
                bold=True,
            )

    def _draw_arrowhead(
        self,
        p_from: tuple[float, float],
        p_to: tuple[float, float],
        color: tuple[int, int, int],
        head_len: float = 12.0,
        head_w: float = 5.5,
    ) -> None:
        dx = p_to[0] - p_from[0]
        dy = p_to[1] - p_from[1]
        dist = (dx * dx + dy * dy) ** 0.5
        if dist < 1e-3:
            return
        ux, uy = dx / dist, dy / dist
        px, py = -uy, ux
        bx, by = p_to[0] - ux * head_len, p_to[1] - uy * head_len
        tri = [
            p_to,
            (bx + px * head_w, by + py * head_w),
            (bx - px * head_w, by - py * head_w),
        ]
        self.draw.polygon(self._pts(tri), fill=color)

    def draw_dim_line(
        self,
        p1: tuple[float, float],
        p2: tuple[float, float],
        text: str,
        ext_from: tuple[tuple[float, float], tuple[float, float]] | None = None,
        text_offset: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        col = (60, 72, 88)
        if ext_from is not None:
            e1, e2 = ext_from
            self.draw.line(self._pts([e1, p1]), fill=col, width=self._s(1.2))
            self.draw.line(self._pts([e2, p2]), fill=col, width=self._s(1.2))
        self.draw.line(self._pts([p1, p2]), fill=col, width=self._s(1.6))
        self._draw_arrowhead(p2, p1, color=col, head_len=9.0, head_w=3.5)
        self._draw_arrowhead(p1, p2, color=col, head_len=9.0, head_w=3.5)
        mx = (p1[0] + p2[0]) * 0.5 + text_offset[0]
        my = (p1[1] + p2[1]) * 0.5 + text_offset[1]
        self.draw_label_pill(mx, my, text, size=13, color=INK_DARK, border=None, fill=BG_WHITE, bold=True)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        out = self.img.resize((self.width, self.height), Image.Resampling.LANCZOS)
        out.save(str(path), format="PNG", dpi=(300, 300))


def build_fig_1_tech_process() -> None:
    """Рис. 1. Схема технологического процесса овоскопирования на линии."""
    c = DiagramCanvas(2000, 1080)
    c.draw_title(
        "Схема технологического процесса автоматизированного овоскопирования",
        "Линия оптического контроля оплодотворённости и дефектов скорлупы инкубационных яиц (6–7 сутки)",
    )

    # Зоны технологического процесса
    c.draw_group_frame(35, 110, 1930, 635, "Конвейерная линия инкубатора (производительность до 3600 яиц/ч)")

    # Основная горизонтальная цепочка
    y_main = 395
    c.draw_card(
        60, 330, 210, 130,
        "1. Подача яиц",
        "Укладка на роликовый конвейер (шаг 150 мм, V = 0.15 м/с)",
        fill=SLATE_FILL, border=SLATE_LINE, header_fill=SLATE_HDR, title_size=15, body_size=13,
    )
    c.draw_card(
        325, 330, 210, 130,
        "2. Позиционирование",
        "Фотодатчик Omron E3F\nСигнал наличия DI1 = 1",
        fill=BLUE_FILL, border=BLUE_LINE, header_fill=BLUE_HDR, title_size=15, body_size=13,
    )
    c.draw_card(
        590, 330, 225, 130,
        "3. Овоскопирование",
        "LED COB 5500K снизу +\nкамера Hikrobot 1280×1024",
        fill=BLUE_FILL, border=BLUE_LINE, header_fill=BLUE_HDR, title_size=15, body_size=13,
    )
    c.draw_card(
        870, 330, 235, 130,
        "4. Анализ СТЗ",
        "ROI, CLAHE, ядро, сосуды,\nтрещины, грязь (≤ 52 мс)",
        fill=PURPLE_FILL, border=PURPLE_LINE, header_fill=PURPLE_HDR, title_size=15, body_size=13,
    )
    c.draw_diamond(
        1290, y_main, 230, 140,
        "Классификация\nстатуса яйца",
        fill=AMBER_FILL, border=AMBER_LINE, size=15,
    )

    # Ветвь ГОДЕН (вправо)
    c.draw_card(
        1490, 330, 215, 130,
        "Пропуск (ПЛК = 0)",
        "Команда CMD_PASS\nКонвейер не прерывается",
        fill=GREEN_FILL, border=GREEN_LINE, header_fill=GREEN_HDR, title_size=15, body_size=13,
    )
    c.draw_card(
        1750, 330, 195, 130,
        "Лоток инкубации",
        "Годные яйца\n(эмбрион обнаружен)",
        fill=GREEN_FILL, border=GREEN_LINE, header_fill=GREEN_HDR, title_size=15, body_size=13,
    )

    # Ветвь ОТБРАКОВКА (вниз)
    c.draw_card(
        1165, 575, 250, 125,
        "Отбраковка (ПЛК = 1)",
        "Клапан 5/2 + пневмотолкатель\nCamozzi (задержка по энкодеру)",
        fill=RED_FILL, border=RED_LINE, header_fill=RED_HDR, title_size=15, body_size=13,
    )
    c.draw_card(
        1510, 575, 435, 125,
        "Отводящий лоток отбраковки",
        "Неоплодотворённые («светлые», смещённый желток),\nяйца с трещинами и непрозрачным загрязнением скорлупы",
        fill=RED_FILL, border=RED_LINE, header_fill=RED_HDR, title_size=15, body_size=13,
    )

    # Ветвь ОШИБКА (вверх)
    c.draw_card(
        850, 145, 330, 105,
        "Ошибка кадра (ПЛК = 2)",
        "CMD_ERROR_RETRY: повтор захвата (≤ 3 раза)\nили светозвуковой сигнал оператору",
        fill=AMBER_FILL, border=AMBER_LINE, header_fill=AMBER_HDR, title_size=15, body_size=13,
    )

    # Нижний уровень: Журналирование и HMI
    c.draw_group_frame(35, 780, 1930, 215, "Регистрация событий, визуализация и аудит качества")
    c.draw_card(
        70, 825, 560, 135,
        "Интерфейс оператора (HMI)",
        "Отображение кадра 1280×720, контуров ROI и эмбриона, сосудов, мини-карты CLAHE,\nстатуса, времени обработки и диагностических предупреждений (LOW_LIGHT / NOISE)",
        fill=TEAL_FILL, border=TEAL_LINE, header_fill=TEAL_HDR, title_size=15, body_size=13,
    )
    c.draw_card(
        690, 825, 610, 135,
        "Архив визуализации и журнал событий",
        "Сохранение аннотированных кадров (results/res_*.png) и системного журнала (system.log)\nс временными метками, уверенностью классификации и причинами решения",
        fill=BLUE_FILL, border=BLUE_LINE, header_fill=BLUE_HDR, title_size=15, body_size=13,
    )
    c.draw_card(
        1360, 825, 570, 135,
        "Аналитика партии (JSON / CSV)",
        "Автоматическая выгрузка inspection_log.json и metrics_summary.csv\nдля учёта процента оплодотворённости, брака скорлупы и контроля производительности",
        fill=SLATE_FILL, border=SLATE_LINE, header_fill=SLATE_HDR, title_size=15, body_size=13,
    )

    # Стрелки основного потока
    c.draw_arrow([(270, y_main), (325, y_main)], color=INK_DARK)
    c.draw_arrow([(535, y_main), (590, y_main)], color=INK_DARK, label="Триггер", label_pos=(562, 368), label_size=11)
    c.draw_arrow([(815, y_main), (870, y_main)], color=INK_DARK)
    c.draw_arrow([(1105, y_main), (1175, y_main)], color=INK_DARK)

    # Выходы от ромба классификации
    c.draw_arrow(
        [(1405, y_main), (1490, y_main)],
        color=GREEN_LINE,
        label="EMBRYO_DETECTED",
        label_pos=(1447, 365),
        label_size=11,
    )
    c.draw_arrow([(1705, y_main), (1750, y_main)], color=GREEN_LINE)
    c.draw_arrow(
        [(1290, 465), (1290, 575)],
        color=RED_LINE,
        label="NO_EMBRYO / SHELL_DEFECT",
        label_pos=(1290, 522),
        label_size=12,
    )
    c.draw_arrow([(1415, 637), (1510, 637)], color=RED_LINE)

    # Ветвь ошибки
    c.draw_arrow(
        [(1290, 325), (1290, 197), (1180, 197)],
        color=AMBER_LINE,
        dashed=True,
        label="ERROR_FRAME",
        label_pos=(1290, 260),
        label_size=12,
    )
    c.draw_arrow(
        [(850, 197), (702, 197), (702, 330)],
        color=AMBER_LINE,
        dashed=True,
        label="Повтор кадра",
        label_pos=(775, 197),
        label_size=12,
    )

    # Связи с нижним блоком логирования
    c.draw_arrow(
        [(987, 460), (987, 825)],
        color=BLUE_LINE,
        dashed=True,
        label="Кадры, маски, метрики",
        label_pos=(987, 650),
        label_size=12,
    )
    c.draw_arrow([(690, 892), (630, 892)], color=TEAL_LINE)
    c.draw_arrow([(1300, 892), (1360, 892)], color=SLATE_LINE)

    # Легенда внизу
    c.draw_label_pill(310, 1038, "Основной поток объекта / кадров", size=13, color=INK_DARK)
    c.draw_label_pill(735, 1038, "Пропуск годного яйца (ПЛК = 0)", size=13, color=GREEN_LINE)
    c.draw_label_pill(1170, 1038, "Отбраковка брака (ПЛК = 1)", size=13, color=RED_LINE)
    c.draw_label_pill(1615, 1038, "Ошибка захвата / логирование", size=13, color=AMBER_LINE)

    c.save(DIAGRAMS_DIR / "fig_1_tech_process.png")


def build_fig_2_functional() -> None:
    """Рис. 2. Функциональная схема системы технического зрения."""
    c = DiagramCanvas(2000, 1150)
    c.draw_title(
        "Функциональная схема системы технического зрения овоскопирования",
        "Распределение аппаратных и программных модулей, информационных и управляющих потоков",
    )

    # Верхний ряд: 4 основных блока
    c.draw_card(
        60, 170, 330, 300,
        "1. Объект контроля",
        "Роликовый конвейер линии\n\n• Инкубационные яйца (6–7 сут.)\n• Апертура просветки Ø 34 мм\n• Фотодатчик наличия объекта\n  Omron E3F-DS30C4 (24В DC)",
        fill=SLATE_FILL, border=SLATE_LINE, header_fill=SLATE_HDR, title_size=16, body_size=14,
    )
    c.draw_card(
        470, 170, 410, 300,
        "2. Модуль технического зрения",
        "Светозащитный кожух контроля\n\n• Камера Hikrobot MV-CA013-20UC\n  (1280×1024, Global Shutter, 8 мм)\n• Осветитель-овоскоп LED COB\n  10 Вт, 5500 K, CRI ≥ 90 (снизу)",
        fill=BLUE_FILL, border=BLUE_LINE, header_fill=BLUE_HDR, title_size=16, body_size=14,
    )
    c.draw_card(
        960, 170, 500, 300,
        "3. Вычислительный модуль (ПК)",
        "Мини-ПК Intel N100 (16 ГБ RAM, 512 ГБ SSD)\n\n• capture.py — захват кадра\n• preprocess.py — шумоподавление, ROI, CLAHE\n• analyzer.py — ядро, сосуды, трещины, грязь\n• decision.py — вердикт и команда для ПЛК",
        fill=PURPLE_FILL, border=PURPLE_LINE, header_fill=PURPLE_HDR, title_size=16, body_size=14,
    )
    c.draw_card(
        1540, 170, 400, 300,
        "4. Контроллер управления",
        "ПЛК ОВЕН ПЛК110-24.30.Р-М\n\n• Приём команд по Modbus TCP\n• Опрос датчика наличия (DI1)\n• Отсчёт транспортной задержки\n• Формирование импульсов DO",
        fill=AMBER_FILL, border=AMBER_LINE, header_fill=AMBER_HDR, title_size=16, body_size=14,
    )

    # Нижний ряд: Питание, HMI, Исполнительные механизмы
    c.draw_card(
        60, 640, 520, 300,
        "Подсистема электропитания",
        "Стабилизированное питание узлов СТЗ\n\n• Ввод ~220 В, 50 Гц с авт. выключателем\n• БП Mean Well NDR-120-24 (=24 В DC, 5 А)\n• DC-DC Mean Well DDR-60G-12 (=12 В DC, 5 А)\n• Драйвер постоянного тока LED без пульсаций",
        fill=SLATE_FILL, border=SLATE_LINE, header_fill=SLATE_HDR, title_size=16, body_size=14,
    )
    c.draw_card(
        670, 640, 740, 300,
        "6. Система человеко-машинного интерфейса (HMI)",
        "Сенсорный монитор 15.6\" Full HD + модуль logger.py / visualizer.py\n\n• Живая визуализация: ROI яйца, контур эмбриона, маска сосудов и дефектов\n• Отображение мини-вставки CLAHE, метрик плотности, времени CV (мс) и статуса\n• Журналирование в inspection_log.json, metrics_summary.csv и system.log\n• Настройка пороговых параметров и квитирование аварийных ошибок",
        fill=TEAL_FILL, border=TEAL_LINE, header_fill=TEAL_HDR, title_size=16, body_size=14,
    )
    c.draw_card(
        1500, 640, 440, 300,
        "5. Исполнительные механизмы",
        "Сортировка и аварийная индикация\n\n• Пневмораспределитель 5/2 (24В DC)\n• Пневмотолкатель Camozzi 24N2A20A050\n  с мягким демпфером (сброс в лоток брака)\n• Светозвуковая колонна сигнализации",
        fill=RED_FILL, border=RED_LINE, header_fill=RED_HDR, title_size=16, body_size=14,
    )

    # Стрелки информационных и управляющих потоков
    c.draw_arrow(
        [(390, 320), (470, 320)],
        color=AMBER_LINE,
        label="Просвет\nLED",
        label_pos=(430, 320),
        label_size=12,
    )
    c.draw_arrow(
        [(880, 320), (960, 320)],
        color=BLUE_LINE,
        label="USB 3.0\nВидео",
        label_pos=(920, 320),
        label_size=12,
    )
    c.draw_arrow(
        [(1460, 320), (1540, 320)],
        color=PURPLE_LINE,
        label="Modbus\nTCP",
        label_pos=(1500, 320),
        label_size=12,
    )

    # Верхний канал обратной связи датчика: Объект (1) -> ПЛК (4)
    c.draw_arrow(
        [(225, 170), (225, 118), (1740, 118), (1740, 170)],
        color=GREEN_LINE,
        label="Сигнал наличия яйца DI1 = 24В DC (синхронизация цикла)",
        label_pos=(980, 118),
        label_size=13,
    )

    # ПЛК -> Исполнительные механизмы (4 -> 5)
    c.draw_arrow(
        [(1740, 470), (1740, 640)],
        color=RED_LINE,
        label="Управляющие сигналы DO1..DO3 (=24В DC)",
        label_pos=(1740, 555),
        label_size=13,
    )

    # ПК <-> HMI (3 <-> 6)
    c.draw_arrow(
        [(1180, 470), (1180, 640)],
        color=TEAL_LINE,
        bidirectional=True,
        label="HDMI + USB Touch (HUD, логи, настройки)",
        label_pos=(1180, 555),
        label_size=13,
    )

    # Исполнительные механизмы -> Объект (физическая отбраковка) по нижнему чистому каналу
    c.draw_arrow(
        [(1720, 940), (1720, 1020), (225, 1020), (225, 470)],
        color=RED_LINE,
        dashed=True,
        label="Физическая отбраковка дефектных / неоплодотворённых яиц в лоток брака",
        label_pos=(980, 1020),
        label_size=13,
    )

    # Шина питания от БП к модулям (левый канал)
    c.draw_arrow(
        [(580, 720), (625, 720), (625, 540), (1050, 540), (1050, 470)],
        color=INK_MUTED,
        dashed=True,
        label="=12В DC",
        label_pos=(820, 540),
        label_size=12,
    )
    c.draw_arrow(
        [(625, 540), (625, 470)],
        color=INK_MUTED,
        dashed=True,
    )

    c.draw_label_pill(
        1000, 1095,
        "Шина данных (видео, команды, HMI)  |  Управляющие дискретные сигналы 24В  |  Питание и физическое воздействие (пунктир)",
        size=13, color=INK_MUTED,
    )

    c.save(DIAGRAMS_DIR / "fig_2_functional.png")


def build_fig_3_installation() -> None:
    """Рис. 3. Схема установки оборудования и геометрические параметры (2 проекции)."""
    c = DiagramCanvas(2200, 1400)
    c.draw_title(
        "Схема физического расположения оборудования (вид сбоку и вид сверху)",
        "Компоновка оптического блока овоскопирования, датчика позиции и узла пневмоотбраковки на конвейере",
    )

    # ---------------- ВИД А: СБОКУ (РАЗРЕЗ) ----------------
    c.draw_text_block(740, 118, "Вид сбоку (разрез по продольной оси конвейера)", size=18, bold=True, color=INK_DARK)

    # Кожух (поз. 2) — прозрачный корпус с тёмной рамкой
    c.draw.rectangle(
        [c._s(450), c._s(165), c._s(870), c._s(480)],
        fill=(242, 246, 252), outline=SLATE_LINE, width=c._s(2.5),
    )
    # Стенка кожуха сверху потолще
    c.draw.rectangle([c._s(450), c._s(165), c._s(870), c._s(182)], fill=(71, 85, 105))

    # Камера (поз. 1) + объектив
    c.draw.rounded_rectangle(
        [c._s(625), c._s(186), c._s(695), c._s(235)],
        radius=c._s(5), fill=BLUE_HDR, outline=INK_DARK, width=c._s(2),
    )
    c.draw.rectangle(
        [c._s(642), c._s(235), c._s(678), c._s(255)],
        fill=(30, 41, 59), outline=INK_DARK, width=c._s(1.8),
    )

    # Осевая линия камеры и осветителя
    c.draw_dashdot_segment((660, 145), (660, 625), color=INK_MUTED)

    # Конус поля зрения FOV (169x135 мм на плоскости яйца)
    c.draw_dashed_segment((660, 255), (540, 480), color=BLUE_LINE, width=1.8, dash=8, gap=5)
    c.draw_dashed_segment((660, 255), (780, 480), color=BLUE_LINE, width=1.8, dash=8, gap=5)

    # Рама конвейера и роликовая лента
    c.draw.rectangle(
        [c._s(130), c._s(480), c._s(1380), c._s(512)],
        fill=(203, 213, 225), outline=INK_DARK, width=c._s(2.2),
    )
    # Вырез (апертура Ø 34 мм) под яйцом в зоне просветки
    c.draw.rectangle([c._s(632), c._s(480), c._s(688), c._s(512)], fill=(255, 251, 235))
    # Опоры конвейера
    for leg_x in (200, 510, 810, 1300):
        c.draw.rectangle(
            [c._s(leg_x), c._s(512), c._s(leg_x + 22), c._s(625)],
            fill=(148, 163, 184), outline=INK_DARK, width=c._s(1.6),
        )
    # Линия пола
    c.draw.line([(c._s(95), c._s(625)), (c._s(1430), c._s(625))], fill=INK_DARK, width=c._s(2.5))

    # Яйца на конвейере (в т.ч. в позиции контроля x=660)
    for ex, active in [(230, False), (420, False), (660, True), (1050, False), (1250, False)]:
        fill_egg = (254, 215, 170) if active else (245, 238, 225)
        out_egg = AMBER_LINE if active else INK_MUTED
        c.draw.ellipse(
            [c._s(ex - 26), c._s(426), c._s(ex + 26), c._s(480)],
            fill=fill_egg, outline=out_egg, width=c._s(2),
        )

    # Осветитель LED снизу (поз. 4) и конус света вверх
    c.draw.rounded_rectangle(
        [c._s(618), c._s(522), c._s(702), c._s(578)],
        radius=c._s(6), fill=AMBER_HDR, outline=INK_DARK, width=c._s(2),
    )
    c.draw.polygon(
        c._pts([(636, 522), (684, 522), (676, 480), (644, 480)]),
        fill=(254, 240, 138), outline=AMBER_LINE, width=c._s(1.4),
    )

    # Датчик наличия яйца (поз. 3) перед кожухом
    c.draw.rectangle(
        [c._s(335), c._s(415), c._s(375), c._s(465)],
        fill=GREEN_HDR, outline=INK_DARK, width=c._s(1.8),
    )
    c.draw_dashed_segment((355, 465), (355, 480), color=GREEN_LINE, width=2.0, dash=4, gap=3)

    # Пневмотолкатель (поз. 5) после кожуха (у x=1050)
    c.draw.rectangle(
        [c._s(1022), c._s(345), c._s(1078), c._s(412)],
        fill=RED_HDR, outline=INK_DARK, width=c._s(2),
    )
    c.draw.line([(c._s(1050), c._s(412)), (c._s(1050), c._s(426))], fill=RED_LINE, width=c._s(3))

    # Стрелка движения конвейера
    c.draw_arrow([(145, 395), (275, 395)], color=BLUE_LINE, width=2.5, label="V = 0.15 м/с", label_pos=(210, 370), label_size=13)

    # Выносные размерные линии на виде сбоку
    c.draw_dim_line(
        (925, 255), (925, 453), "WD = 220 мм",
        ext_from=((680, 255), (686, 453)),
        text_offset=(0, 0),
    )
    c.draw_dim_line(
        (1025, 165), (1025, 480), "H = 280 мм",
        ext_from=((870, 165), (870, 480)),
        text_offset=(0, 0),
    )
    c.draw_dim_line(
        (355, 655), (660, 655), "120 мм",
        ext_from=((355, 480), (660, 625)),
        text_offset=(0, 18),
    )
    c.draw_dim_line(
        (660, 655), (1050, 655), "260 мм",
        ext_from=((660, 625), (1050, 512)),
        text_offset=(0, 18),
    )
    c.draw_dim_line(
        (130, 705), (1380, 705), "L = 1200 мм",
        ext_from=((130, 512), (1380, 512)),
        text_offset=(0, 18),
    )

    # Номера позиций в кружках на Виде сбоку
    pos_markers_side = [
        ("1", (735, 208), (695, 210)),
        ("2", (415, 200), (450, 220)),
        ("3", (310, 420), (335, 435)),
        ("4", (575, 555), (618, 555)),
        ("5", (1120, 370), (1078, 378)),
    ]
    for num, p_lbl, p_tgt in pos_markers_side:
        c.draw.line(c._pts([p_lbl, p_tgt]), fill=INK_DARK, width=c._s(1.6))
        c.draw.ellipse(
            [c._s(p_lbl[0] - 15), c._s(p_lbl[1] - 15), c._s(p_lbl[0] + 15), c._s(p_lbl[1] + 15)],
            fill=BG_WHITE, outline=INK_DARK, width=c._s(2),
        )
        c.draw_text_block(p_lbl[0], p_lbl[1], num, size=14, bold=True, color=INK_DARK)

    # ---------------- ВИД Б: СВЕРХУ (ПЛАН) ----------------
    c.draw_text_block(740, 775, "Вид сверху (план установки и зона отбраковки)", size=18, bold=True, color=INK_DARK)

    # Полотно конвейера
    c.draw.rectangle(
        [c._s(130), c._s(910), c._s(1380), c._s(1100)],
        fill=(226, 232, 240), outline=INK_DARK, width=c._s(2.2),
    )
    # Осевая конвейера
    c.draw_dashdot_segment((105, 1005), (1440, 1005), color=INK_MUTED)

    # Датчик 3 (сбоку полотна)
    c.draw.rectangle([c._s(335), c._s(870), c._s(375), c._s(910)], fill=GREEN_HDR, outline=INK_DARK, width=c._s(1.8))
    c.draw_dashed_segment((355, 910), (355, 1100), color=GREEN_LINE, width=2.0, dash=5, gap=4)

    # Кожух 2 и ось камеры 1 на плане
    c.draw.rectangle(
        [c._s(450), c._s(875), c._s(870), c._s(1135)],
        fill=(235, 244, 255), outline=BLUE_LINE, width=c._s(2.2),
    )
    c.draw.rectangle([c._s(625), c._s(970), c._s(695), c._s(1040)], fill=BLUE_HDR, outline=INK_DARK, width=c._s(1.8))
    c.draw_dashdot_segment((660, 845), (660, 1165), color=INK_MUTED)

    # Яйца на плане
    for ex in (230, 420, 660, 1050, 1250):
        c.draw.ellipse([c._s(ex - 25), c._s(985), c._s(ex + 25), c._s(1025)], fill=(254, 215, 170), outline=AMBER_LINE, width=c._s(1.8))

    # Пневмотолкатель 5 сверху полотна и лоток брака 6 снизу
    c.draw.rectangle([c._s(1022), c._s(805), c._s(1078), c._s(905)], fill=RED_HDR, outline=INK_DARK, width=c._s(2))
    c.draw_arrow([(1050, 905), (1050, 1125)], color=RED_LINE, width=2.6)
    c.draw.polygon(
        c._pts([(990, 1105), (1110, 1105), (1145, 1275), (955, 1275)]),
        fill=RED_FILL, outline=RED_LINE, width=c._s(2.2),
    )
    c.draw_text_block(1050, 1195, "Лоток отбраковки\n(поз. 6)", size=14, bold=True, color=RED_LINE, max_w=170)

    # Лоток годных яиц 7 справа
    c.draw.rectangle([c._s(1380), c._s(910), c._s(1495), c._s(1100)], fill=GREEN_FILL, outline=GREEN_LINE, width=c._s(2.2))
    c.draw_text_block(1437, 1005, "Годные\n(поз. 7)", size=14, bold=True, color=GREEN_LINE, max_w=105)

    # Шкаф управления 8 сверху слева на плане
    c.draw.rounded_rectangle(
        [c._s(145), c._s(795), c._s(310), c._s(880)],
        radius=c._s(8), fill=PURPLE_FILL, outline=PURPLE_LINE, width=c._s(2),
    )
    c.draw_text_block(227, 837, "Шкаф ПЛК+ПК\n(поз. 8)", size=13, bold=True, color=PURPLE_LINE, max_w=150)

    # Размер ширины ленты
    c.draw_dim_line(
        (82, 910), (82, 1100), "B = 300 мм",
        ext_from=((130, 910), (130, 1100)),
        text_offset=(0, 0),
    )

    # ---------------- ПРАВАЯ ПАНЕЛЬ: ЭКСПЛИКАЦИЯ ----------------
    c.draw_group_frame(1545, 130, 610, 1190, "Экспликация и параметры установки")

    spec_items = [
        ("1", "Камера Hikrobot MV-CA013-20UC", "1.3 МП (1280×1024), Global Shutter, USB 3.0, объектив f = 8 мм"),
        ("2", "Светозащитный кожух (320×360 мм)", "Исключает паразитную внешнюю засветку зоны контроля"),
        ("3", "Оптический датчик Omron E3F-DS30C4", "Диффузный фотодатчик наличия яйца, отклик ≤ 1 мс, 24В"),
        ("4", "Осветитель-овоскоп LED COB 10 Вт", "5500 K, CRI ≥ 90, апертура Ø 34 мм, питание =12В DC без ШИМ"),
        ("5", "Пневмотолкатель Camozzi 24N2A20A050", "Ход 50 мм, клапан 5/2 (24В), мягкий силиконовый демпфер"),
        ("6", "Отводящий лоток отбраковки", "Приём неоплодотворённых яиц и брака скорлупы"),
        ("7", "Выходной накопитель годных яиц", "Приём оплодотворённых яиц на дальнейшую инкубацию"),
        ("8", "Шкаф управления и HMI 15.6\"", "Мини-ПК Intel N100, ПЛК ОВЕН ПЛК110, БП 24В и DC-DC 12В"),
    ]
    y_cur = 185
    for num, title, desc in spec_items:
        c.draw.rounded_rectangle(
            [c._s(1568), c._s(y_cur), c._s(2132), c._s(y_cur + 92)],
            radius=c._s(8), fill=BG_WHITE, outline=GRID_LIGHT, width=c._s(1.8),
        )
        c.draw.ellipse(
            [c._s(1582), c._s(y_cur + 26), c._s(1622), c._s(y_cur + 66)],
            fill=BLUE_HDR,
        )
        c.draw_text_block(1602, y_cur + 46, num, size=16, bold=True, color=BG_WHITE)
        c.draw_text_block(1638, y_cur + 26, title, size=15, bold=True, color=INK_DARK, max_w=480, align="left")
        c.draw_text_block(1638, y_cur + 62, desc, size=13, bold=False, color=INK_MUTED, max_w=480, align="left")
        y_cur += 105

    # Блок расчётных параметров внизу экспликации
    c.draw_card(
        1568, 1045, 564, 245,
        "Расчётные геометрические и оптические параметры",
        "• Рабочее расстояние объектива (WD): 220 мм\n"
        "• Поле зрения (FOV) на плоскости яйца: 169 × 135 мм\n"
        "• Пространственное разрешение: 0.13 мм/пиксель\n"
        "• Запас по точности (ТЗ ±0.5 мм): 3.8×\n"
        "• Время цикла (захват + CV + сброс): ≤ 90 мс (< 100 мс)",
        fill=TEAL_FILL, border=TEAL_LINE, header_fill=TEAL_HDR, title_size=15, body_size=14,
    )

    c.save(DIAGRAMS_DIR / "fig_3_installation.png")


def build_fig_4_connection() -> None:
    """Рис. 4. Схема подключения оборудования и аппаратных интерфейсов."""
    c = DiagramCanvas(2100, 1260)
    c.draw_title(
        "Схема подключения оборудования и аппаратных интерфейсов СТЗ",
        "Уровневая архитектура соединений, промышленных протоколов и цепей электропитания",
    )

    # 4 уровня архитектуры
    c.draw_group_frame(45, 120, 2010, 215, "Уровень 1. Сбор визуальных данных и оптическая подсветка", border=BLUE_LINE, fill=BLUE_FILL, title_fill=BLUE_HDR)
    c.draw_group_frame(45, 385, 2010, 225, "Уровень 2. Вычислительная обработка и операторский интерфейс", border=PURPLE_LINE, fill=PURPLE_FILL, title_fill=PURPLE_HDR)
    c.draw_group_frame(45, 660, 2010, 225, "Уровень 3. Промышленное управление и исполнительные механизмы", border=AMBER_LINE, fill=AMBER_FILL, title_fill=AMBER_HDR)
    c.draw_group_frame(45, 935, 2010, 205, "Уровень 4. Подсистема бесперебойного электропитания", border=SLATE_LINE, fill=SLATE_FILL, title_fill=SLATE_HDR)

    # Блоки Уровня 1
    c.draw_card(
        90, 155, 580, 155,
        "Камера Hikrobot MV-CA013-20UC",
        "Матрица 1.3 МП (1280×1024), Global Shutter\nРазъём USB 3.0 Micro-B (данные + питание 5В 4.5 Вт)",
        fill=BG_WHITE, border=BLUE_LINE, header_fill=BLUE_HDR, title_size=16, body_size=14,
    )
    c.draw_card(
        760, 155, 580, 155,
        "Оптический датчик Omron E3F-DS30C4",
        "Дальность срабатывания до 300 мм, IP65\nВыход PNP 24В DC → дискретный вход ПЛК DI1",
        fill=BG_WHITE, border=GREEN_LINE, header_fill=GREEN_HDR, title_size=16, body_size=14,
    )
    c.draw_card(
        1430, 155, 580, 155,
        "Осветитель LED COB 10 Вт (5500 K)",
        "Светодиодный овоскоп + линейный драйвер без ШИМ\nПитание =12В DC, управление включением DO4",
        fill=BG_WHITE, border=AMBER_LINE, header_fill=AMBER_HDR, title_size=16, body_size=14,
    )

    # Блоки Уровня 2
    c.draw_card(
        90, 420, 1040, 165,
        "Промышленный мини-ПК Intel N100 (вычислительный модуль)",
        "16 ГБ DDR4, NVMe SSD 512 ГБ, ОС Windows/Linux + Python 3.11 + OpenCV 4.12\n"
        "Порты: USB 3.2 Gen1 (камера)  |  GbE LAN RJ-45 (Modbus TCP)  |  HDMI + USB Touch (HMI)  |  Вход DC =12В",
        fill=BG_WHITE, border=PURPLE_LINE, header_fill=PURPLE_HDR, title_size=16, body_size=14,
    )
    c.draw_card(
        1360, 420, 650, 165,
        "Монитор оператора HMI 15.6\" Full HD",
        "Емкостной сенсорный экран, отображение HUD,\nмасок дефектов, графиков, журналов JSON / CSV\nПитание =12В DC",
        fill=BG_WHITE, border=TEAL_LINE, header_fill=TEAL_HDR, title_size=16, body_size=14,
    )

    # Блоки Уровня 3
    c.draw_card(
        90, 695, 650, 165,
        "ПЛК ОВЕН ПЛК110-24.30.Р-М",
        "Ethernet 100Base-T (Modbus TCP сервер)\n18 DI / 12 DO (=24В DC), встроенный RTC и Watchdog",
        fill=BG_WHITE, border=AMBER_LINE, header_fill=AMBER_HDR, title_size=16, body_size=14,
    )
    c.draw_card(
        840, 695, 580, 165,
        "Пневмоузел отбраковки Camozzi",
        "Электромагнитный клапан 5/2 (=24В DC от DO1)\n+ пневмоцилиндр Camozzi 24N2A20A050 (0.4 МПа)",
        fill=BG_WHITE, border=RED_LINE, header_fill=RED_HDR, title_size=16, body_size=14,
    )
    c.draw_card(
        1510, 695, 500, 165,
        "Светозвуковая колонна сигнализации",
        "Зелёный (норма, DO2) / Красный + зуммер (авария, DO3)\nПитание =24В DC",
        fill=BG_WHITE, border=RED_LINE, header_fill=RED_HDR, title_size=16, body_size=14,
    )

    # Блоки Уровня 4
    c.draw_card(
        90, 975, 420, 140,
        "Ввод электросети ~220 В",
        "Автомат защиты 6А + фильтр ЭМП",
        fill=BG_WHITE, border=SLATE_LINE, header_fill=SLATE_HDR, title_size=16, body_size=14,
    )
    c.draw_card(
        620, 975, 650, 140,
        "БП Mean Well NDR-120-24 (=24 В DC, 5 А)",
        "Питание ПЛК, датчика, клапана, сигнальной колонны\nЗащита от перегрузки и КЗ",
        fill=BG_WHITE, border=SLATE_LINE, header_fill=SLATE_HDR, title_size=16, body_size=14,
    )
    c.draw_card(
        1380, 975, 630, 140,
        "DC-DC Mean Well DDR-60G-12 (=12 В DC, 5 А)",
        "Питание мини-ПК Intel N100, монитора HMI и LED-овоскопа",
        fill=BG_WHITE, border=SLATE_LINE, header_fill=SLATE_HDR, title_size=16, body_size=14,
    )

    # ---------------- СОЕДИНИТЕЛЬНЫЕ МАГИСТРАЛИ ----------------
    # Камера -> ПК (USB 3.0 Vision) — проходит правее плашки заголовка Уровня 2
    c.draw_arrow([(605, 310), (605, 420)], color=BLUE_LINE, width=3.0, label="USB 3.0 Vision (5 Гбит/с)", label_pos=(605, 358), label_size=13)

    # ПК <-> HMI (HDMI + USB Touch)
    c.draw_arrow([(1130, 502), (1360, 502)], color=TEAL_LINE, width=2.8, bidirectional=True, label="HDMI +\nUSB Touch", label_pos=(1245, 488), label_size=12)

    # ПК <-> ПЛК (Ethernet Modbus TCP) — проходит правее плашки заголовка Уровня 3
    c.draw_arrow([(610, 585), (610, 695)], color=PURPLE_LINE, width=3.0, bidirectional=True, label="Ethernet / Modbus TCP", label_pos=(610, 634), label_size=13)

    # Датчик -> ПЛК (DI1 =24В) по выделенному коридору между ПК и HMI (x=1245) и в ПЛК (x=710)
    c.draw_arrow([(1050, 310), (1050, 355), (1245, 355), (1245, 634), (710, 634), (710, 695)], color=GREEN_LINE, width=2.6, label="DI1 (=24В DC)", label_pos=(1160, 634), label_size=12)

    # ПЛК -> Пневмоузел (DO1)
    c.draw_arrow([(740, 777), (840, 777)], color=RED_LINE, width=2.8, label="DO1 (24В)", label_pos=(790, 750), label_size=12)

    # ПЛК -> Сигнальная колонна (DO2, DO3) по каналу y=905 ниже Уровня 3
    c.draw_arrow([(560, 860), (560, 902), (1760, 902), (1760, 860)], color=RED_LINE, width=2.4, label="DO2 / DO3 (=24В DC)", label_pos=(1160, 902), label_size=12)

    # Питание Уровня 4
    c.draw_arrow([(510, 1045), (620, 1045)], color=INK_DARK, width=2.6, label="~220В", label_pos=(565, 1022), label_size=12)
    c.draw_arrow([(1270, 1045), (1380, 1045)], color=AMBER_LINE, width=2.6, label="=24В", label_pos=(1325, 1022), label_size=12)

    # Шина =24В от БП к ПЛК и клапану (проходит при x=515, правее заголовка Уровня 4)
    c.draw_arrow([(715, 975), (715, 922), (515, 922), (515, 860)], color=AMBER_LINE, width=2.0, dashed=True, label="=24В ПЛК", label_pos=(615, 922), label_size=11)
    c.draw_arrow([(1130, 975), (1130, 860)], color=AMBER_LINE, width=2.0, dashed=True, label="=24В", label_pos=(1130, 932), label_size=11)

    # Общая правая внешняя шина =12В (x=2035) без пересечения Уровня 3: к LED, HMI и ПК
    c.draw_arrow([(1960, 975), (1960, 920), (2035, 920), (2035, 232), (2010, 232)], color=SLATE_LINE, width=2.0, dashed=True, label="=12В LED", label_pos=(1998, 358), label_size=11)
    c.draw_arrow([(2035, 634), (1685, 634), (1685, 585)], color=SLATE_LINE, width=2.0, dashed=True, label="=12В HMI", label_pos=(1835, 634), label_size=11)
    c.draw_arrow([(1685, 634), (1440, 634), (1440, 616), (960, 616), (960, 585)], color=SLATE_LINE, width=2.0, dashed=True, label="=12В ПК", label_pos=(1365, 616), label_size=11)

    # Легенда шин внизу
    c.draw_label_pill(225, 1198, "USB 3.0 Vision", size=13, color=BLUE_LINE)
    c.draw_label_pill(565, 1198, "Ethernet / Modbus TCP", size=13, color=PURPLE_LINE)
    c.draw_label_pill(905, 1198, "Вход DI (=24В)", size=13, color=GREEN_LINE)
    c.draw_label_pill(1235, 1198, "Выход DO (=24В)", size=13, color=RED_LINE)
    c.draw_label_pill(1555, 1198, "HDMI + USB Touch", size=13, color=TEAL_LINE)
    c.draw_label_pill(1895, 1198, "Питание (=24В / =12В)", size=13, color=AMBER_LINE)

    c.save(DIAGRAMS_DIR / "fig_4_connection.png")


def build_fig_5_algorithm() -> None:
    """Рис. 5. Блок-схема алгоритма работы ПО СТЗ (ГОСТ 19.701-90)."""
    c = DiagramCanvas(1850, 2520)
    c.draw_title(
        "Блок-схема алгоритма работы программы СТЗ овоскопирования",
        "Соответствует требованиям ГОСТ 19.701-90 (ИСО 5807-85)",
    )

    cx = 900  # Центральная вертикальная ось

    # 1. Начало
    c.draw_terminator(cx, 130, 280, 68, "Начало", fill=SLATE_FILL, border=SLATE_LINE)

    # 2. Инициализация
    c.draw_process(
        cx, 245, 560, 88,
        "Инициализация оборудования, камеры,\nпрогрев OpenCV, загрузка ThresholdsConfig",
        fill=BLUE_FILL, border=BLUE_LINE,
    )

    # 3. Ожидание датчика (ромб)
    c.draw_diamond(cx, 390, 380, 118, "Сигнал датчика\nналичия DI1 = 1?", fill=AMBER_FILL, border=AMBER_LINE)

    # 4. Захват кадра (ввод ГОСТ)
    c.draw_parallelogram(
        cx, 558, 490, 86,
        "Ввод: захват кадра (1280×720, BGR)\nс камеры или из каталога dataset/",
        fill=TEAL_FILL, border=TEAL_LINE,
    )

    # 5. Предобработка
    c.draw_process(
        cx, 685, 590, 92,
        "Предобработка: оценка яркости и шума,\nmedianBlur(3) + GaussianBlur, сегментация ROI (HSV + Оцу)",
        fill=BLUE_FILL, border=BLUE_LINE,
    )

    # 6. Проверка валидности кадра и ROI
    c.draw_diamond(cx, 835, 380, 118, "Кадр и контур\nROI валидны?", fill=AMBER_FILL, border=AMBER_LINE)

    # Ветвь ошибки справа (x = 1480)
    c.draw_process(
        1480, 835, 390, 92,
        "Статус: ERROR_FRAME\nКод ошибки, сигнал ПЛК = 2",
        fill=AMBER_FILL, border=AMBER_LINE, bold=True,
    )
    c.draw_diamond(1480, 1005, 320, 112, "Счётчик повторов\nпопыток < 3?", fill=AMBER_FILL, border=AMBER_LINE)
    c.draw_parallelogram(
        1480, 1175, 390, 88,
        "Вывод: сигнал тревоги на HMI,\nзапись сбоя в system.log",
        fill=RED_FILL, border=RED_LINE, size=15,
    )

    # 7. Нормализация и CLAHE
    c.draw_process(
        cx, 995, 590, 92,
        "Нормализация освещённости ROI по 75-му перцентилю,\nадаптивное контрастирование CLAHE (каналы L, G)",
        fill=BLUE_FILL, border=BLUE_LINE,
    )

    # 8. Извлечение признаков
    c.draw_process(
        cx, 1135, 620, 96,
        "Анализ признаков: плотность (ODI), пуга, тень эмбриона\n(поглощение + Собель), сосуды (Black-Hat), дефекты (Top-Hat)",
        fill=PURPLE_FILL, border=PURPLE_LINE,
    )

    # 9. Проверка дефектов скорлупы
    c.draw_diamond(cx, 1295, 380, 118, "Обнаружен дефект\nскорлупы?", fill=AMBER_FILL, border=AMBER_LINE)
    c.draw_process(
        1420, 1295, 420, 92,
        "Статус: NO_EMBRYO (SHELL_DEFECT)\nСигнал ПЛК = 1 (CMD_REJECT)",
        fill=RED_FILL, border=RED_LINE, bold=True,
    )

    # 10. Проверка наличия эмбриона
    c.draw_diamond(cx, 1465, 390, 122, "Эмбрион обнаружен?\n(ядро + сосуды)", fill=AMBER_FILL, border=AMBER_LINE)
    c.draw_process(
        480, 1615, 430, 92,
        "Статус: EMBRYO_DETECTED\nПЛК = 0 (CMD_PASS — пропуск)",
        fill=GREEN_FILL, border=GREEN_LINE, bold=True,
    )
    c.draw_process(
        1320, 1615, 430, 92,
        "Статус: NO_EMBRYO (CLEAR/YOLK)\nПЛК = 1 (CMD_REJECT — отбраковка)",
        fill=RED_FILL, border=RED_LINE, bold=True,
    )

    # 11. Передача команды на ПЛК (вывод ГОСТ)
    c.draw_parallelogram(
        cx, 1795, 590, 92,
        "Вывод: передача команды в ПЛК (Modbus TCP)\nи управление пневмотолкателем сортировки",
        fill=TEAL_FILL, border=TEAL_LINE,
    )

    # 12. Визуализация и логирование (вывод ГОСТ)
    c.draw_parallelogram(
        cx, 1945, 600, 94,
        "Вывод: отрисовка масок/HUD на HMI,\nэкспорт inspection_log.json, metrics_summary.csv, PNG",
        fill=TEAL_FILL, border=TEAL_LINE,
    )

    # 13. Проверка остановки
    c.draw_diamond(cx, 2115, 390, 118, "Получен сигнал\nостановки линии?", fill=AMBER_FILL, border=AMBER_LINE)

    # 14. Завершение
    c.draw_process(
        cx, 2260, 500, 82,
        "Освобождение камеры, финализация отчётов",
        fill=SLATE_FILL, border=SLATE_LINE,
    )
    c.draw_terminator(cx, 2375, 280, 68, "Конец", fill=SLATE_FILL, border=SLATE_LINE)

    # ---------------- СТРЕЛКИ ГОСТ 19.701-90 ----------------
    c.draw_arrow([(cx, 164), (cx, 201)], color=INK_DARK)
    c.draw_arrow([(cx, 289), (cx, 331)], color=INK_DARK)

    # Петля ожидания датчика (Нет)
    c.draw_arrow(
        [(1090, 390), (1210, 390), (1210, 312), (cx, 312)],
        color=INK_MUTED, label="Нет", label_pos=(1210, 352), label_size=13,
    )
    c.draw_arrow([(cx, 449), (cx, 515)], color=GREEN_LINE, label="Да", label_pos=(cx + 32, 468), label_size=13)
    c.draw_arrow([(cx, 601), (cx, 639)], color=INK_DARK)
    c.draw_arrow([(cx, 731), (cx, 776)], color=INK_DARK)

    # Кадр валиден: Да / Нет
    c.draw_arrow([(cx, 894), (cx, 949)], color=GREEN_LINE, label="Да", label_pos=(cx + 32, 922), label_size=13)
    c.draw_arrow([(1090, 835), (1285, 835)], color=AMBER_LINE, label="Нет", label_pos=(1185, 835), label_size=13)
    c.draw_arrow([(1480, 881), (1480, 949)], color=AMBER_LINE)

    # Повтор < 3: Да -> возврат к захвату кадра (y=496, ниже слова "Да"); Нет -> тревога
    c.draw_arrow(
        [(1640, 1005), (1765, 1005), (1765, 496), (cx, 496)],
        color=AMBER_LINE, dashed=True, label="Да (повтор)", label_pos=(1765, 725), label_size=12,
    )
    c.draw_arrow([(1480, 1061), (1480, 1131)], color=RED_LINE, label="Нет", label_pos=(1515, 1096), label_size=13)
    # После тревоги — к выводу в лог (y=1945) по правой внешней шине x=1740
    c.draw_arrow(
        [(1675, 1175), (1765, 1175), (1765, 1945), (1215, 1945)],
        color=RED_LINE, dashed=True,
    )

    # Нормализация -> Анализ -> Дефект скорлупы
    c.draw_arrow([(cx, 1041), (cx, 1087)], color=INK_DARK)
    c.draw_arrow([(cx, 1183), (cx, 1236)], color=INK_DARK)

    # Дефект скорлупы: Да -> вправо; Нет -> вниз
    c.draw_arrow([(1090, 1295), (1210, 1295)], color=RED_LINE, label="Да", label_pos=(1150, 1295), label_size=13)
    c.draw_arrow([(cx, 1354), (cx, 1404)], color=GREEN_LINE, label="Нет", label_pos=(cx + 35, 1379), label_size=13)

    # Эмбрион обнаружен: Да (влево) / Нет (вправо)
    c.draw_arrow([(705, 1465), (480, 1465), (480, 1569)], color=GREEN_LINE, label="Да", label_pos=(595, 1465), label_size=13)
    c.draw_arrow([(1095, 1465), (1320, 1465), (1320, 1569)], color=RED_LINE, label="Нет", label_pos=(1205, 1465), label_size=13)

    # Слияние веток перед выводом команды на ПЛК (y=1715)
    c.draw_arrow([(480, 1661), (480, 1715), (cx, 1715), (cx, 1749)], color=GREEN_LINE)
    c.draw_arrow([(1320, 1661), (1320, 1715), (cx, 1715)], color=RED_LINE)
    c.draw_arrow([(1630, 1295), (1695, 1295), (1695, 1715), (1320, 1715)], color=RED_LINE)

    # Вывод ПЛК -> Логи -> Проверка остановки -> Конец
    c.draw_arrow([(cx, 1841), (cx, 1898)], color=INK_DARK)
    c.draw_arrow([(cx, 1992), (cx, 2056)], color=INK_DARK)
    c.draw_arrow([(cx, 2174), (cx, 2219)], color=RED_LINE, label="Да", label_pos=(cx + 32, 2196), label_size=13)
    c.draw_arrow([(cx, 2301), (cx, 2341)], color=INK_DARK)

    # Главный возврат цикла (Нет остановки) по левой чистой магистрали x=135
    c.draw_arrow(
        [(705, 2115), (135, 2115), (135, 312), (cx, 312)],
        color=BLUE_LINE, label="Нет (следующий объект)", label_pos=(135, 1210), label_size=13,
    )

    # Нижняя легенда ГОСТ
    c.draw_label_pill(290, 2465, "Терминатор (Начало/Конец)", size=13, color=SLATE_LINE)
    c.draw_label_pill(685, 2465, "Процесс (вычисления)", size=13, color=BLUE_LINE)
    c.draw_label_pill(1080, 2465, "Решение (условие)", size=13, color=AMBER_LINE)
    c.draw_label_pill(1495, 2465, "Ввод / вывод (кадр, ПЛК, HMI)", size=13, color=TEAL_LINE)

    c.save(DIAGRAMS_DIR / "fig_5_algorithm.png")


def main() -> None:
    DIAGRAMS_DIR.mkdir(parents=True, exist_ok=True)
    builders = [
        ("fig_1_tech_process.png", build_fig_1_tech_process),
        ("fig_2_functional.png", build_fig_2_functional),
        ("fig_3_installation.png", build_fig_3_installation),
        ("fig_4_connection.png", build_fig_4_connection),
        ("fig_5_algorithm.png", build_fig_5_algorithm),
    ]
    for name, fn in builders:
        fn()
        out = DIAGRAMS_DIR / name
        print(f"Generated {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
