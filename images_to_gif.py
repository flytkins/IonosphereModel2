"""
Создание GIF-анимации из последовательности изображений в папке.
Порядок кадров — алфавитный по имени файла.

Настройте параметры в секции CONFIG ниже и запустите скрипт.
"""

from pathlib import Path
from PIL import Image


# ============================================================
# CONFIG — измените пути и параметры здесь
# ============================================================

INPUT_DIR  = r"C:\Users\flytk\Downloads\зондирование неоднородности"   # папка с изображениями
OUTPUT_GIF = r"C:\Users\flytk\Downloads\зондирование неоднородности\simple_ionogram.gif" # куда сохранить GIF
                                              # (None → рядом с папкой, имя папки + .gif)

FPS    = 5       # кадров в секунду
RESIZE = 800     # макс. сторона в пикселях, напр. 800; None — не масштабировать
LOOP   = 0        # 0 = зациклить бесконечно, 1 = один проход

# ============================================================

SUPPORTED_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.webp', '.bmp'}


def make_gif():
    
    folder = Path(INPUT_DIR)
    if not folder.is_dir():
        print(f"Ошибка: папка не найдена: {folder}")
        return

    files = sorted(
        f for f in folder.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not files:
        print(f"Ошибка: в папке '{folder}' не найдено изображений "
              f"({', '.join(SUPPORTED_EXTENSIONS)})")
        return

    print(f"Найдено кадров: {len(files)}")
    print(f"Первый:  {files[0].name}")
    print(f"Последний: {files[-1].name}")

    duration_ms = int(1000 / FPS)

    frames = []
    for i, f in enumerate(files):
        print(f"  [{i+1}/{len(files)}] {f.name}", end='\r')
        img = Image.open(f).convert('RGBA')

        if RESIZE:
            w, h = img.size
            ratio = RESIZE / max(w, h)
            if ratio < 1.0:
                img = img.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)

        # GIF не поддерживает полную прозрачность — конвертируем через RGB
        bg = Image.new('RGB', img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        frames.append(bg.convert('P', palette=Image.ADAPTIVE, colors=256))

    print()

    output = OUTPUT_GIF if OUTPUT_GIF else str(folder / (folder.name + '.gif'))

    frames[0].save(
        output,
        format='GIF',
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=LOOP,
        optimize=True,
    )

    size_mb = Path(output).stat().st_size / 1024 / 1024
    print(f"\nГотово! GIF сохранён: {output}")
    print(f"Размер: {size_mb:.1f} МБ | Кадров: {len(frames)} | FPS: {FPS}")


if __name__ == '__main__':
    make_gif()