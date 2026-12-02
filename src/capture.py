"""Модуль захвата кадров и безопасного ввода-вывода изображений с поддержкой Unicode-путей."""

import logging
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np

from .config import FrameData

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def read_image_unicode(path: Path) -> Optional[np.ndarray]:
    """Читает изображение с диска с поддержкой кириллических и пробельных путей Windows."""
    try:
        resolved = Path(path)
        if not resolved.is_file():
            return None
        raw_bytes = np.fromfile(str(resolved), dtype=np.uint8)
        if raw_bytes.size == 0:
            return None
        image = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        return image
    except (OSError, ValueError, cv2.error) as exc:
        logger.error("Ошибка чтения изображения %s: %s", path, exc)
        return None


def write_image_unicode(path: Path, image: np.ndarray) -> bool:
    """Сохраняет изображение на диск через буфер памяти для совместимости с Unicode-путями."""
    if image is None or image.size == 0:
        logger.error("Попытка сохранить пустое изображение в %s", path)
        return False
    try:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        ext = target.suffix.lower() if target.suffix else ".png"
        success, encoded = cv2.imencode(ext, image)
        if not success:
            logger.error("Не удалось закодировать изображение в формат %s", ext)
            return False
        encoded.tofile(str(target))
        return True
    except (OSError, ValueError, cv2.error) as exc:
        logger.error("Ошибка записи изображения %s: %s", path, exc)
        return False


class FrameCapture:
    """Интерфейс получения кадров из файлового хранилища или видеопотока камеры."""

    def load_single_image(self, path: Path, frame_id: int = 1) -> FrameData:
        """Загружает один кадр по пути и формирует структуру FrameData."""
        target = Path(path)
        if not target.exists():
            return FrameData(
                frame_id=frame_id,
                filename=target.name,
                source_path=str(target),
                image_bgr=None,
                load_error=f"Файл не найден: {target}",
            )

        image = read_image_unicode(target)
        if image is None or image.size == 0:
            return FrameData(
                frame_id=frame_id,
                filename=target.name,
                source_path=str(target),
                image_bgr=None,
                load_error=f"Не удалось декодировать изображение: {target.name}",
            )

        height, width = image.shape[:2]
        return FrameData(
            frame_id=frame_id,
            filename=target.name,
            source_path=str(target),
            image_bgr=image,
            width=width,
            height=height,
            load_error=None,
        )

    def iter_directory(self, dataset_dir: Path) -> Iterator[FrameData]:
        """Последовательно возвращает кадры из указанной директории."""
        directory = Path(dataset_dir)
        if not directory.is_dir():
            logger.warning("Директория датасета не найдена: %s", directory)
            return

        image_files = sorted(
            p
            for p in directory.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        for idx, file_path in enumerate(image_files, start=1):
            yield self.load_single_image(file_path, frame_id=idx)

    def capture_from_camera(
        self, camera_index: int = 0, max_frames: int = 1
    ) -> Iterator[FrameData]:
        """Захватывает кадры напрямую с USB/промышленной камеры через OpenCV VideoCapture."""
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            logger.error("Не удалось подключиться к камере #%d", camera_index)
            yield FrameData(
                frame_id=1,
                filename=f"camera_{camera_index}_error.png",
                source_path=f"camera://{camera_index}",
                image_bgr=None,
                load_error=f"Камера #{camera_index} недоступна",
            )
            return

        try:
            for idx in range(1, max_frames + 1):
                ok, frame = cap.read()
                if not ok or frame is None:
                    yield FrameData(
                        frame_id=idx,
                        filename=f"camera_{camera_index}_frame_{idx:03d}.png",
                        source_path=f"camera://{camera_index}",
                        image_bgr=None,
                        load_error="Сбой чтения кадра с видеоустройства",
                    )
                    continue
                h, w = frame.shape[:2]
                yield FrameData(
                    frame_id=idx,
                    filename=f"camera_{camera_index}_frame_{idx:03d}.png",
                    source_path=f"camera://{camera_index}",
                    image_bgr=frame,
                    width=w,
                    height=h,
                )
        finally:
            cap.release()
