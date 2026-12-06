# Система технического зрения для определения наличия эмбриона в яйце

Программный прототип, инженерные схемы и пояснительная записка к курсовой работе по дисциплине **«Компьютерное зрение»** (Московский Политех).

Проект реализует автоматизированный оптический контроль оплодотворённости куриных яиц на просвет (овоскопирование) средствами классического компьютерного зрения (`OpenCV`, `NumPy`, `Pillow`, `pandas`).

## Структура проекта

```text
├── main.py                        # Точка входа CLI и запуск конвейера обработки
├── requirements.txt               # Зависимости Python
├── src/                           # Модули СТЗ
│   ├── config.py                  # Пороги и структуры данных
│   ├── capture.py                 # Захват с камеры и чтение/запись изображений
│   ├── dataset_generator.py       # Генератор тестового набора кадров (1280×720)
│   ├── preprocess.py              # Шумоподавление, сегментация ROI, нормализация, CLAHE
│   ├── analyzer.py                # Выделение тени эмбриона, сосудов, трещин и загрязнений
│   ├── decision.py                # Классификация и формирование команд для ПЛК
│   ├── visualizer.py              # Визуализация масок, CLAHE и информационной панели
│   └── logger.py                  # Логирование и экспорт отчётов (JSON/CSV/LOG)
├── scripts/
│   └── generate_diagrams.py       # Скрипт построения инженерных схем (300 DPI)
├── tests/
│   └── test_pipeline.py           # Модульные и интеграционные тесты (unittest)
├── dataset/                       # 8 тестовых кадров и эталонная разметка ground_truth.json
├── results/                       # Результаты обработки (PNG), inspection_log.json, metrics_summary.csv
├── diagrams/                      # Схемы техпроцесса, установки, подключений и алгоритма по ГОСТ
├── docs/
│   └── kursovaya.md               # Текст пояснительной записки в формате Markdown
└── Kursovaya_STZ_Embryo.docx      # Пояснительная записка (Word)
```

## Запуск и проверка

```bash
pip install -r requirements.txt
python main.py --generate-dataset
python -m unittest discover -s tests -v
```

## Документация

- Пояснительная записка (Word): [Kursovaya_STZ_Embryo.docx](Kursovaya_STZ_Embryo.docx)
- Пояснительная записка (Markdown): [docs/kursovaya.md](docs/kursovaya.md)
