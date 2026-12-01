# Вариант 4. Скорость обучения Point Transformer

Эксперимент сравнивает три начальные скорости AdamW (10⁻², 10⁻³ и 10⁻⁴) на ModelNet40 с 1 024 XYZ-точками на объект. Для каждой скорости проведены три запуска по 30 эпох. Начальная скорость выбирается по валидации, выделенной из официальной обучающей части.

## Материалы работы

- [Отчёт PDF](report_variant4.pdf) содержит схему модели, кривые сходимости, результаты тестирования и шесть примеров предсказаний.
- [results/summary.json](results/summary.json) содержит конфигурацию, метрики по эпохам, тестовые метрики отдельных запусков и агрегаты по скоростям. Доли записаны в диапазоне от 0 до 1.

## Воспроизведение

Работа выполнена на Python 3.12.11 и PyTorch 2.15.0 на Apple M4 Pro (MPS). Режим `--device auto` использует CUDA при наличии, затем MPS или CPU. Версии библиотек и характеристики платформы приведены в `results/summary.json`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

mkdir -p data
curl -fL 'https://huggingface.co/datasets/Msun/modelnet40/resolve/d5dc795541800feeb7a4b3bd3142729a0d2adf7a/modelnet40_ply_hdf5_2048.zip' \
  -o data/modelnet40_ply_hdf5_2048.zip

python experiment.py --device auto --epochs 30 --seeds 17 42 73 --batch-size 32 \
  --output results_reproduced
python make_report.py --results results_reproduced --pdf report_reproduced.pdf
```

Скрипт проверяет SHA-256 архива и сохраняет локальный кэш нормализованных точек и окрестностей. При повторном запуске с той же папкой и конфигурацией обучение продолжится с последней сохранённой эпохи. На титульный лист можно добавить имя и группу флагами `--author` и `--group` у `make_report.py`.

Обучающая часть релиза HDF5 содержит 9 840 объектов. Стратифицированное разбиение с seed 2026 даёт 8 856 объектов для обучения и 984 для валидации. Официальная тестовая часть содержит 2 468 объектов и оценивается после выбора скорости. [Архив данных](https://huggingface.co/datasets/Msun/modelnet40/tree/d5dc795541800feeb7a4b3bd3142729a0d2adf7a), [релиз PointNet](https://github.com/charlesq34/pointnet), [Princeton ModelNet](https://modelnet.cs.princeton.edu/download.html).

Классификатор использует компактную конфигурацию с двумя блоками локального векторного внимания, переходами 1 024 → 128 → 32 точки и глобальным объединением среднего и максимума. [Point Transformer, ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/html/Zhao_Point_Transformer_ICCV_2021_paper.html).
