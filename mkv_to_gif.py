"""
Конвертер MKV → GIF

Зависимости:
    pip install moviepy

Также необходим ffmpeg:
    - Windows: скачать с https://ffmpeg.org/download.html и добавить в PATH
    - macOS:   brew install ffmpeg
    - Linux:   sudo apt install ffmpeg
"""

import sys
import os
from pathlib import Path

try:
    from moviepy import VideoFileClip
except ImportError:
    print("Библиотека moviepy не найдена. Установите её:")
    print("  pip install moviepy")
    sys.exit(1)


def convert_mkv_to_gif(
    input_path: str,
    output_path: str | None = None,
    fps: int = 15,
    width: int | None = 480,
    start: float | None = None,
    end: float | None = None,
):
    """
    Конвертирует MKV-файл в GIF.

    Args:
        input_path:  Путь к .mkv файлу.
        output_path: Путь для сохранения .gif (по умолчанию — рядом с исходным файлом).
        fps:         Частота кадров GIF (меньше = легче файл). По умолчанию 15.
        width:       Ширина GIF в пикселях (высота масштабируется пропорционально).
                     None — оставить оригинальный размер.
        start:       Начало фрагмента в секундах (None — с начала).
        end:         Конец фрагмента в секундах (None — до конца).
    """
    input_path = Path(input_path)
    if not input_path.exists():
        print(f"Файл не найден: {input_path}")
        sys.exit(1)

    if output_path is None:
        output_path = input_path.with_suffix(".gif")
    else:
        output_path = Path(output_path)

    print(f"Открываю: {input_path}")
    clip = VideoFileClip(str(input_path))

    # Обрезка по времени
    if start is not None or end is not None:
        clip = clip.subclipped(start or 0, end)
        duration = clip.duration
        print(f"Фрагмент: {start or 0:.1f}с – {end or clip.duration:.1f}с")

    # Масштабирование
    if width is not None and clip.w > width:
        clip = clip.resized(width=width)
        print(f"Масштаб: {clip.w}×{clip.h}")

    print(f"Длительность: {clip.duration:.1f}с | FPS: {fps}")
    print(f"Сохраняю GIF: {output_path}")
    print("Это может занять некоторое время...")

    clip.write_gif(str(output_path), fps=fps)
    clip.close()

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"\nГотово! Размер файла: {size_mb:.1f} МБ")
    print(f"Сохранено: {output_path}")


# ─── Настройки ───────────────────────────────────────────────
if __name__ == "__main__":

    # === УКАЖИТЕ ПУТЬ К ВАШЕМУ MKV-ФАЙЛУ ===
    INPUT_FILE = r"C:\Users\flytk\Downloads\анимация джета из обложки3\ionogram_animation_30rays0000-0046.mkv"

    # === НЕОБЯЗАТЕЛЬНЫЕ ПАРАМЕТРЫ ===
    OUTPUT_FILE = None  # None = сохранить рядом с исходным файлом как .gif
    FPS = 15             # Кадров в секунду (10-15 для лёгкого файла, 20-30 для плавности)
    WIDTH = 480          # Ширина в пикселях (None = оригинальный размер)
    START = None         # Начало фрагмента в секундах (None = с начала)
    END = None           # Конец фрагмента в секундах (None = до конца)

    convert_mkv_to_gif(
        input_path=INPUT_FILE,
        output_path=OUTPUT_FILE,
        fps=FPS,
        width=WIDTH,
        start=START,
        end=END,
    )