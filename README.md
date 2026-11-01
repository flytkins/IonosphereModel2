# IonosphereModel2

Приложение на Python с графическим интерфейсом для моделирования ионосферы,
трассировки радиолучей и построения ионограмм.

## Возможности

- Настройка ионосферных слоёв и неоднородностей электронной концентрации.
- Объединение слоёв и визуализация профилей.
- Трассировка лучей и расчёт высоты ионограммы по времени и длине пути.
- Работа с моделью IRI через PyIRI.
- Вспомогательные скрипты создания GIF из изображений и видео.

## Установка и запуск

Нужен Python с поддержкой Tkinter. В PowerShell из папки проекта:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install PyIRI
.venv\Scripts\python.exe ionosphere_gui.py
```

PyIRI импортируется при запуске интерфейса и устанавливается отдельно,
поскольку пока не указан в `requirements.txt`.
Для преобразования видео скриптом `mkv_to_gif.py` также нужен FFmpeg в PATH.

## Проверки

```powershell
.venv\Scripts\python.exe -m unittest discover -v
```
