"""Build the Russian PDF report and plots from the recorded experiment."""

import argparse
import json
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MultipleLocator

from modelnet import ARCHIVE_NAME, archive_sha256, prepare_split


A4 = (8.27, 11.69)
INK = "#15263b"
MUTED = "#4d6176"
LINE = "#d8e2eb"
PALE = "#f1f6fa"
TEAL = "#166e68"
RUST = "#a94e31"
RATE_COLORS = ("#ac5534", "#0f7b76", "#496ba8")
MONTHS = (
    "января", "февраля", "марта", "апреля", "мая", "июня",
    "июля", "августа", "сентября", "октября", "ноября", "декабря",
)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK,
    "axes.labelcolor": MUTED, "axes.edgecolor": LINE, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
})


def number(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",")


def count(value):
    return f"{value:,}".replace(",", " ")


def rate(value):
    return {1e-2: "10⁻²", 1e-3: "10⁻³", 1e-4: "10⁻⁴"}[value]


def percent_stats(values):
    if values["mean"] is None:
        return "—"
    mean = number(100 * values["mean"])
    return mean if values["sd"] is None else f"{mean} ± {number(100 * values['sd'])}"


def rule(fig, y, color=LINE, width=0.8):
    fig.add_artist(Line2D([0.075, 0.925], [y, y], transform=fig.transFigure, color=color, linewidth=width))


def page(page_number, title):
    fig = plt.figure(figsize=A4, facecolor="white")
    fig.text(0.075, 0.952, "КЛАССИФИКАЦИЯ ОБЛАКОВ ТОЧЕК  /  ВАРИАНТ 4", fontsize=8.5, weight="bold", color=TEAL)
    rule(fig, 0.933)
    fig.text(0.075, 0.899, title, fontsize=22, weight="bold", va="top")
    rule(fig, 0.06)
    fig.text(0.075, 0.038, "ModelNet40  ·  Point Transformer", color=MUTED, fontsize=8)
    fig.text(0.925, 0.038, str(page_number), color=MUTED, fontsize=8, ha="right")
    return fig


def paragraph(fig, text, y, *, size=10.4, color=INK):
    renderer = fig.canvas.get_renderer()
    font = FontProperties(family="DejaVu Sans", size=size)
    width = fig.bbox.width * 0.85
    lines, line = [], ""
    for word in text.replace(" п. п.", "\u00a0п.\u00a0п.").replace(" %", "\u00a0%").split(" "):
        candidate = f"{line} {word}" if line else word
        if line and renderer.get_text_width_height_descent(candidate, font, ismath=False)[0] > width:
            lines.append(line)
            line = word
        else:
            line = candidate
    lines.append(line)
    fig.text(0.075, y, "\n".join(lines), va="top", fontsize=size, color=color, linespacing=1.42)
    return y - len(lines) * size * 1.42 / (A4[1] * 72) - 0.012


def heading(fig, text, y):
    fig.text(0.075, y, text, va="top", fontsize=11, weight="bold", color=TEAL)
    return y - 0.025


def table(fig, box, headers, rows, *, widths=None, font=9, highlight=None):
    ax = fig.add_axes(box)
    ax.axis("off")
    data = ax.table(
        cellText=rows, colLabels=headers, colWidths=widths, cellLoc="center", bbox=(0, 0, 1, 1),
    )
    data.auto_set_font_size(False)
    data.set_fontsize(font)
    for (row, column), cell in data.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_linewidth(0.75)
        if row == 0:
            cell.set_facecolor(INK)
            cell.set_text_props(color="white", weight="bold")
        elif row - 1 == highlight:
            cell.set_facecolor("#dff1ed")
            cell.set_text_props(color=INK, weight="bold")
        else:
            cell.set_facecolor(PALE if row % 2 else "#fafcfe")
        if column == 0:
            cell.set_text_props(ha="left")
            cell.PAD = 0.055


def plot_cloud(fig, box, points, *, color=TEAL, size=4.5, view=(-55, 19)):
    ax = fig.add_axes(box, projection="3d", computed_zorder=False)
    azimuth, elevation = view
    ax.view_init(elev=elevation, azim=azimuth)
    ax.set_proj_type("ortho")
    ax.set_axis_off()
    ax.set_box_aspect((1, 1, 1), zoom=1.36)
    bounds = (-0.91, 0.91)
    ax.set(xlim=bounds, ylim=bounds, zlim=bounds)
    ax.scatter(points[:, 0], points[:, 2], points[:, 1], s=size, color=color, alpha=0.8, depthshade=True)


def cover(summary, chair, author, group):
    fig = plt.figure(figsize=A4, facecolor="white")
    date_value = date.fromisoformat(summary["config"]["date"])
    rule(fig, 0.93, TEAL, 1.5)
    fig.text(0.075, 0.951, "ПРАКТИЧЕСКАЯ РАБОТА", color=TEAL, weight="bold", fontsize=9)
    fig.text(0.925, 0.951, "ВАРИАНТ 4", color=TEAL, weight="bold", fontsize=9, ha="right")
    fig.text(0.075, 0.882, "Скорость обучения\nPoint Transformer", fontsize=32, weight="bold", va="top", linespacing=1.12)
    fig.text(
        0.075, 0.775, "Классификация трёхмерных объектов\nпо облакам точек ModelNet40",
        va="top", fontsize=14, color=MUTED, linespacing=1.45,
    )
    plot_cloud(fig, (0.17, 0.31, 0.66, 0.405), chair, color="#247b88", size=8.5)
    fig.text(0.5, 0.328, "chair  ·  1 024 нормализованные XYZ-точки", ha="center", color=MUTED, fontsize=9)
    rule(fig, 0.291)
    fig.text(0.075, 0.255, "Студент", fontsize=10, color=MUTED)
    fig.text(0.28, 0.255, author or "_________________________________", fontsize=11)
    fig.text(0.075, 0.217, "Группа", fontsize=10, color=MUTED)
    fig.text(0.28, 0.217, group or "_________________________________", fontsize=11)
    fig.text(0.075, 0.081, f"{date_value.day} {MONTHS[date_value.month - 1]} {date_value.year} г.", color=MUTED, fontsize=10)
    return fig


def dataset_page(summary):
    fig = page(2, "Задача и данные")
    data = summary["data"]
    y = paragraph(fig, (
        "Цель работы — измерить влияние начальной скорости обучения на сходимость и точность "
        "Point Transformer. Задание предусматривает три значения η₀ (10⁻², 10⁻³ и 10⁻⁴), "
        "сравнение кривых потерь и точности и описание случаев расходимости."
    ), 0.851)
    y = paragraph(fig, (
        f"ModelNet40 содержит синтетические CAD-объекты 40 классов [2]. В релизе PointNet [3, 4] "
        f"сохранены исходные части HDF5 по {count(sum(data['train']) + sum(data['validation']))} и "
        f"{count(sum(data['test']))} объектов. В каждом облаке записано 2 048 точек. Валидация "
        "выделена из train стратифицированно, примерно по 10 % объектов каждого класса."
    ), y)
    y = paragraph(fig, (
        "Из HDF5 брались первые 1 024 XYZ-точки. Из координат вычитался центроид, после чего "
        "все точки делились на максимальное расстояние до центра. Каждое облако помещалось "
        "в единичную сферу."
    ), y)
    y = heading(fig, "Количество объектов по классам", y)
    rows = [
        (name.replace("_", " "), count(train), count(val), count(test))
        for name, train, val, test in zip(data["classes"], data["train"], data["validation"], data["test"])
    ]
    for x, subset in ((0.075, rows[:20]), (0.51, rows[20:])):
        table(fig, (x, 0.117, 0.415, y - 0.117), ("Класс", "Train", "Val", "Test"), subset,
              widths=(0.43, 0.19, 0.19, 0.19), font=8.3)
    total = "  /  ".join(f"{key} {count(sum(data[key]))}" for key in ("train", "validation", "test"))
    fig.text(0.075, 0.085, total, fontsize=9.4, color=MUTED)
    return fig


def architecture_page(summary):
    fig = page(3, "Архитектура Point Transformer")
    y = paragraph(fig, (
        f"Выбрана компактная конфигурация из {count(summary['config']['parameters'])} параметров. "
        "В основе блоков — локальное векторное внимание с обучаемым кодированием относительных "
        "координат по Zhao и соавторам [1]. В таблице-схеме указаны размерности для одного объекта."
    ), 0.851)
    stages = (
        ("Нормализованное облако", "1 024 × 3", "Координаты XYZ"),
        ("Переход вниз", "128 × 48", "FPS → kNN → MLP 6–24–48 → max"),
        ("Блок Point Transformer 1", "128 × 48", "Векторное внимание, d = 24"),
        ("Переход вниз", "32 × 96", "FPS-префикс → MLP 48–96 → kNN-max"),
        ("Блок Point Transformer 2", "32 × 96", "Векторное внимание, d = 32"),
        ("Классификатор", "40", "mean ∥ max → MLP 192–128–40"),
    )
    for index, (title, shape, operation) in enumerate(stages):
        top = y - 0.072 * index
        attention = index in (2, 4)
        panel = FancyBboxPatch(
            (0.078, top - 0.048), 0.844, 0.05, boxstyle="round,pad=0.002,rounding_size=0.007",
            transform=fig.transFigure, edgecolor="#99cbc3" if attention else LINE,
            facecolor="#e6f4f1" if attention else PALE, linewidth=0.9,
        )
        fig.add_artist(panel)
        fig.text(0.095, top - 0.017, title, fontsize=10.2, weight="bold", va="center")
        fig.text(0.095, top - 0.035, operation, fontsize=8.7, color=MUTED, va="center")
        fig.text(0.897, top - 0.022, shape, fontsize=10.5, weight="bold", ha="right", va="center")
        if index < len(stages) - 1:
            fig.text(0.5, top - 0.058, "↓", va="center", ha="center", fontsize=10, color=TEAL)

    y = heading(fig, "Локальное внимание", y - 0.436)
    fig.text(0.075, y, r"$\delta_{ij}=\theta(p_i-p_j),\quad a_{ij}=\mathrm{softmax}_{j\in\mathcal{N}(i)}(\gamma(q_i-k_j+\delta_{ij}))$",
             fontsize=11.2, va="top")
    fig.text(0.075, y - 0.039, r"$z_i=\sum_{j\in\mathcal{N}(i)}a_{ij}\odot(v_j+\delta_{ij})$", fontsize=11.2, va="top")
    paragraph(fig, (
        "FPS выбирает центры от наиболее удалённой от центроида точки. Для каждого центра используются "
        "16 ближайших соседей. Softmax нормирует веса по соседям отдельно в каждом канале. "
        "Обновлённый признак проецируется в исходную ширину и складывается с входом блока."
    ), y - 0.081)
    return fig


def protocol_page(summary):
    fig = page(4, "Протокол обучения")
    config = summary["config"]
    hardware = config["hardware"]
    libraries = [f"{name} {value}" for name, value in config["versions"].items()]
    y = paragraph(fig, (
        "Для каждого seed модели при разных η₀ начинали с одинаковых весов и видели одинаковый "
        "порядок объектов и аугментации. Топология kNN одинакова для всех запусков. "
        "Поворот, изотропное масштабирование и перенос сохраняют порядок расстояний внутри облака."
    ), 0.851)
    settings = [
        ("Скорости η₀", ", ".join(rate(lr) for lr in config["learning_rates"])),
        ("Эпохи и batch size", f"{config['epochs']} эпох  /  {config['batch_size']} объекта"),
        ("Seed запусков и разбиения", f"{', '.join(map(str, config['seeds']))}  /  {config['split_seed']}"),
        ("Оптимизатор", "AdamW · β₁ = 0,9 · β₂ = 0,999 · weight decay 10⁻⁴"),
        ("Потери и тип вычислений", "Cross-Entropy Loss · float32"),
        ("Расписание", "Косинусное снижение до 0,05 · η₀ после последней эпохи"),
        ("Аугментация train", "Масштаб 0,9–1,1 · сдвиг ±0,05 · поворот вокруг Y ±15°"),
        ("Платформа", f"{hardware['cpu']} · {hardware.get('memory') or 'см. config.json'} · {config['device'].upper()}"),
        ("Система и Python", f"{hardware['os']} · Python {config['python']}"),
        ("Библиотеки", " · ".join(libraries[:3]) + "\n" + " · ".join(libraries[3:])),
    ]
    table(fig, (0.075, y - 0.277, 0.85, 0.277), ("Параметр", "Значение"), settings, widths=(0.34, 0.66), font=8.2)
    y = heading(fig, "Выбор весов и скорости", y - 0.307)
    y = paragraph(fig, (
        "Для каждого запуска выбиралась эпоха с максимальной Overall Accuracy на валидации. "
        "При равенстве использовалась меньшая ошибка Cross-Entropy. Скорости ранжировались по числу "
        "расходящихся запусков, затем по средней лучшей валидационной OA и средней валидационной "
        "Cross-Entropy. Бесконечное или неопределённое значение потерь означало численную расходимость."
    ), y)
    y = paragraph(fig, (
        "После выбора η₀ каждый сохранённый checkpoint один раз оценивался на исходном test. "
        "Валидация и тестирование проводились на нормализованных точках без аугментаций. "
        "Кривые train отражают предсказания по батчам в ходе обновления весов."
    ), y)
    y = heading(fig, "Метрики", y)
    paragraph(fig, (
        "Overall Accuracy (OA) — доля верных ответов. Mean Class Accuracy (MCA) — средняя "
        "полнота по 40 классам. Macro F1 — среднее гармонических средних точности и полноты "
        "по классам, с одинаковым весом каждого класса."
    ), y)
    return fig


def curve_stats(runs, epochs, split, metric):
    means = np.full(epochs, np.nan)
    deviations = np.zeros(epochs)
    for index in range(epochs):
        observations = [
            run["history"][index][split][metric]
            for run in runs if index < len(run["history"]) and run["history"][index][split] is not None
        ]
        if observations:
            means[index] = np.mean(observations)
        if len(observations) > 1:
            deviations[index] = np.std(observations, ddof=1)
    return means, deviations


def curves_page(summary):
    fig = page(5, "Динамика обучения")
    config = summary["config"]
    epochs = config["epochs"]
    rates = config["learning_rates"]
    x = np.arange(1, epochs + 1)
    slots = (
        ((0.12, 0.53, 0.37, 0.245), "train", "loss", "Cross-Entropy · train"),
        ((0.555, 0.53, 0.37, 0.245), "validation", "loss", "Cross-Entropy · validation"),
        ((0.12, 0.205, 0.37, 0.245), "train", "oa", "Overall Accuracy · train"),
        ((0.555, 0.205, 0.37, 0.245), "validation", "oa", "Overall Accuracy · validation"),
    )
    fig.legend(
        [Line2D([0], [0], color=color, linewidth=2.2) for color in RATE_COLORS],
        [f"η₀ = {rate(lr)}" for lr in rates], bbox_to_anchor=(0.076, 0.813), loc="lower left",
        borderaxespad=0, frameon=False, ncol=3, fontsize=9.4,
    )
    loss_axes = []
    for box, split, metric, title in slots:
        ax = fig.add_axes(box)
        ax.set_title(title, fontsize=10.4, loc="left", weight="bold", pad=9)
        ax.set_xlabel("Эпоха", fontsize=9)
        ax.set_ylabel("Доля верных, %" if metric == "oa" else "Потери", fontsize=9)
        ax.set_xlim(1, max(2, epochs))
        ax.set_xticks(sorted({1, epochs, *range(epochs // 6 or 1, epochs, epochs // 6 or 1)}))
        ax.grid(axis="y", color=LINE, linewidth=0.65)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelsize=8.5)
        if metric == "oa":
            ax.set_ylim(0, 100)
            ax.yaxis.set_major_locator(MultipleLocator(20))
        else:
            loss_axes.append(ax)
        for lr, color in zip(rates, RATE_COLORS):
            runs = [run for run in summary["runs"] if run["lr"] == lr]
            means, deviations = curve_stats(runs, epochs, split, metric)
            scale = 100 if metric == "oa" else 1
            ax.plot(x, scale * means, color=color, linewidth=1.8)
            ax.fill_between(x, scale * (means - deviations), scale * (means + deviations), color=color, alpha=0.13)
            for run in runs:
                if run["status"] == "diverged":
                    ax.axvline(run["history"][-1]["epoch"], color=color, linewidth=0.7, linestyle=":")
    loss_top = max(ax.get_ylim()[1] for ax in loss_axes)
    for ax in loss_axes:
        ax.set_ylim(0, loss_top)
    paragraph(fig, (
        "Линии показывают средние значения по seed, полосы — выборочное стандартное отклонение. "
        "На каждой эпохе учитываются запуски с конечной метрикой. Пунктир отмечает эпоху численной "
        "расходимости, когда она возникает."
    ), 0.137, size=9.7, color=MUTED)
    return fig


def results_page(summary):
    fig = page(6, "Сравнение скоростей обучения")
    groups = summary["groups"]
    selected = summary["selected_lr"]
    selected_index = next(index for index, group in enumerate(groups) if group["lr"] == selected)
    paragraph(fig, (
        "Метрики в процентах. Для каждой скорости указаны среднее и выборочное стандартное "
        "отклонение по seed. Выделена скорость, выбранная на валидации."
    ), 0.851, size=9.7)
    rows = [
        (rate(group["lr"]), percent_stats(group["validation"]["oa"]),
         *(percent_stats(group["test"][key]) for key in ("oa", "mca", "macro_f1")))
        for group in groups
    ]
    table(fig, (0.075, 0.696, 0.85, 0.1),
          ("η₀", "Val OA", "Test OA", "Test MCA", "Test Macro F1"), rows,
          widths=(0.095, 0.21, 0.21, 0.22, 0.265), highlight=selected_index, font=9.1)

    ax = fig.add_axes((0.115, 0.414, 0.785, 0.214))
    x = np.arange(3)
    bar_width = 0.215
    for index, (group, color) in enumerate(zip(groups, RATE_COLORS)):
        metrics = [group["test"][key] for key in ("oa", "mca", "macro_f1")]
        means = [100 * value["mean"] if value["mean"] is not None else np.nan for value in metrics]
        deviations = [100 * (value["sd"] or 0) for value in metrics]
        ax.bar(x + (index - 1) * bar_width, means, width=bar_width, color=color,
               yerr=deviations, capsize=2, error_kw={"elinewidth": 0.9}, label=rate(group["lr"]))
    ax.set_ylim(0, 100)
    ax.set_ylabel("Тестовая метрика, %")
    ax.yaxis.set_major_locator(MultipleLocator(20))
    ax.set_xticks(x, ["Overall Accuracy", "Mean Class Accuracy", "Macro F1"])
    ax.tick_params(length=0, labelsize=8.6)
    ax.grid(axis="y", color=LINE, linewidth=0.65)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False, title="Начальная скорость η₀")

    y = heading(fig, "Отдельные запуски", 0.365)
    runs = []
    for run in summary["runs"]:
        best, test = run["best"], run["test"]
        runs.append((
            rate(run["lr"]), run["seed"], best["epoch"] if best else "—",
            number(best["validation"]["oa"] * 100) if best else "—",
            *(number(test[key] * 100) if test else "—" for key in ("oa", "mca", "macro_f1")),
            "Расходимость" if run["status"] == "diverged" else "Завершён",
        ))
    table(fig, (0.075, 0.084, 0.85, y - 0.084),
          ("η₀", "Seed", "Эпоха", "Val OA", "Test OA", "MCA", "Macro F1", "Статус"), runs,
          widths=(0.09, 0.09, 0.1, 0.14, 0.14, 0.12, 0.16, 0.16), font=8.55)
    return fig


def example_indices(truth, predicted):
    correct = truth == predicted
    selected, classes = [], set()
    for is_correct, target_count in ((True, 3), (False, 6), (True, 6), (False, 6)):
        for index in np.flatnonzero(correct == is_correct):
            if len(selected) == target_count:
                break
            if truth[index] not in classes:
                selected.append(int(index))
                classes.add(truth[index])
    return selected


def examples_page(summary, test, output):
    fig = page(7, "Предсказания на тестовых облаках")
    example_run = summary["example_run"]
    run = next(run for run in summary["runs"] if run["run"] == example_run)
    paragraph(fig, (
        f"Модель с η₀ = {rate(run['lr'])}, seed {run['seed']}, эпоха {run['best']['epoch']}. "
        "Примеры выбраны из разных истинных классов. Под каждым облаком указаны предсказание "
        "и вероятность выбранного моделью класса по softmax."
    ), 0.851, size=9.8)
    object_dir = output / "objects"
    object_dir.mkdir(exist_ok=True)
    with np.load(output / example_run / "test_predictions.npz", allow_pickle=False) as data:
        truth, predicted, confidence = data["truth"], data["prediction"], data["confidence"]
    if not np.array_equal(truth, test.labels):
        raise ValueError("The archived test labels differ from the prediction file")

    for ordinal, index in enumerate(example_indices(truth, predicted)):
        row, column = divmod(ordinal, 3)
        x, y = 0.075 + 0.288 * column, 0.544 - 0.336 * row
        true_name, predicted_name = test.classes[truth[index]], test.classes[predicted[index]]
        is_correct = truth[index] == predicted[index]
        color = TEAL if is_correct else RUST
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(test.xyz[index].astype(np.float64)))
        cloud.paint_uniform_color(matplotlib.colors.to_rgb(color))
        filename = f"{ordinal + 1:02d}_{true_name}__{predicted_name}.ply"
        if not o3d.io.write_point_cloud(str(object_dir / filename), cloud):
            raise RuntimeError(f"Open3D could not write {filename}")
        plot_cloud(fig, (x, y, 0.274, 0.225), np.asarray(cloud.points), color=color)
        fig.text(x + 0.137, y - 0.011, f"Объект {index}  /  {'верно' if is_correct else 'ошибка'}",
                 color=color, fontsize=8.5, ha="center", weight="bold")
        fig.text(x + 0.137, y - 0.035, f"Истинный — {true_name.replace('_', ' ')}", ha="center", fontsize=9.1)
        fig.text(x + 0.137, y - 0.056, f"Прогноз — {predicted_name.replace('_', ' ')}", ha="center", fontsize=9.1)
        fig.text(x + 0.137, y - 0.076, f"Softmax {number(confidence[index] * 100, 1)} %",
                 ha="center", fontsize=8.6, color=MUTED)
    paragraph(fig, "Индексы объектов отсчитываются с нуля в порядке HDF5. Облака сохранены в PLY через Open3D.",
              0.1, size=9.0, color=MUTED)
    return fig


def conclusions_page(summary):
    fig = page(8, "Выводы")
    epochs = summary["config"]["epochs"]
    selected = summary["selected_lr"]
    best = next(group for group in summary["groups"] if group["lr"] == selected)
    validation = best["validation"]["oa"]
    tested = best["test"]
    y = heading(fig, f"Выбранная начальная скорость η₀ = {rate(selected)}", 0.85)
    y = paragraph(fig, (
        f"Средняя лучшая валидационная OA составила {percent_stats(validation)} %. "
        f"На официальном тесте получены Overall Accuracy {percent_stats(tested['oa'])} %, "
        f"Mean Class Accuracy {percent_stats(tested['mca'])} % и Macro F1 {percent_stats(tested['macro_f1'])} %."
    ), y)

    checkpoints = sorted({1, min(5, epochs), max(1, epochs // 2), epochs})
    rows = []
    for group in summary["groups"]:
        lr = group["lr"]
        runs = [run for run in summary["runs"] if run["lr"] == lr]
        means, _ = curve_stats(runs, epochs, "validation", "oa")
        rows.append((rate(lr), *(number(means[i - 1] * 100) if np.isfinite(means[i - 1]) else "—" for i in checkpoints)))
    y = heading(fig, "Изменение средней валидационной OA по эпохам, %", y)
    table(fig, (0.075, y - 0.107, 0.85, 0.107), ("η₀", *(f"Эпоха {i}" for i in checkpoints)), rows, font=9.1)
    y -= 0.134
    alternatives = sorted(
        (group for group in summary["groups"] if group["lr"] != selected and group["validation"]["oa"]["mean"] is not None),
        key=lambda group: group["validation"]["oa"]["mean"], reverse=True,
    )
    for group in alternatives:
        other = group["validation"]["oa"]
        difference = (validation["mean"] - other["mean"]) * 100
        phrase = f"Разница выбранной скорости относительно {rate(group['lr'])} составила {number(difference)} п. п."
        y = paragraph(fig, f"При η₀ = {rate(group['lr'])} лучшая валидационная OA в среднем {percent_stats(other)} %. {phrase}", y)

    y = heading(fig, "Численная устойчивость и условия вывода", y)
    diverged = [run for run in summary["runs"] if run["status"] == "diverged"]
    if diverged:
        incidents = ", ".join(f"η₀ {rate(run['lr'])}, seed {run['seed']}, эпоха {run['history'][-1]['epoch']}" for run in diverged)
        y = paragraph(fig, f"Зафиксирована численная расходимость в {len(diverged)} запусках. {incidents}.", y)
    else:
        y = paragraph(fig, (
            f"Все {len(summary['runs'])} запусков завершили {epochs} эпох с конечными значениями train и validation loss."
        ), y)
    highest_lr = max(group["lr"] for group in summary["groups"])
    drops = []
    for run in summary["runs"]:
        if run["lr"] != highest_lr:
            continue
        for before, after in zip(run["history"], run["history"][1:]):
            if before["validation"] is not None and after["validation"] is not None:
                previous = before["validation"]["oa"]
                current = after["validation"]["oa"]
                drops.append((previous - current, previous, current, after["epoch"], run["seed"]))
    if drops:
        drop, previous, current, epoch, seed = max(drops)
        if drop > 0:
            y = paragraph(fig, (
                f"При η₀ = {rate(highest_lr)} наибольший спад валидационной OA между соседними эпохами "
                f"составил {number(drop * 100)} п. п. (seed {seed}, эпохи {epoch - 1} и {epoch}, "
                f"с {number(previous * 100)} % до {number(current * 100)} %)."
            ), y)
    y = paragraph(fig, (
        f"Вывод относится к {epochs} эпохам, данной компактной архитектуре, AdamW и выбранному "
        "косинусному расписанию. Стандартное отклонение описывает разброс по исследованным seed."
    ), y)

    y = heading(fig, "Источники", y)
    sources = (
        ("[1] Zhao и соавт. Point Transformer. ICCV, 2021.",
         "https://openaccess.thecvf.com/content/ICCV2021/html/Zhao_Point_Transformer_ICCV_2021_paper.html"),
        ("[2] Princeton ModelNet. Описание и исходные разбиения.", "https://modelnet.cs.princeton.edu/download.html"),
        ("[3] Qi и соавт. PointNet. Репозиторий и формат HDF5.", "https://github.com/charlesq34/pointnet"),
        ("[4] Архив modelnet40_ply_hdf5_2048.zip. Зеркало Hugging Face.",
         "https://huggingface.co/datasets/Msun/modelnet40/tree/d5dc795541800feeb7a4b3bd3142729a0d2adf7a"),
    )
    for label, url in sources:
        fig.text(0.075, y, label, fontsize=9.2, color=TEAL, va="top", url=url)
        y -= 0.023
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--archive", type=Path, default=Path("data") / ARCHIVE_NAME)
    parser.add_argument("--pdf", type=Path, default=Path("report_variant4.pdf"))
    parser.add_argument("--author", default="")
    parser.add_argument("--group", default="")
    args = parser.parse_args()
    summary = json.loads((args.results / "summary.json").read_text(encoding="utf-8"))
    digest = archive_sha256(args.archive)
    if digest != summary["config"]["archive_sha256"]:
        raise ValueError("The archive SHA-256 does not match the recorded experiment")
    train = prepare_split(args.archive, "train", digest)
    test = prepare_split(args.archive, "test", digest)
    chair = train.xyz[np.flatnonzero(train.labels == train.classes.index("chair"))[0]]
    figures = args.results / "figures"
    figures.mkdir(exist_ok=True)
    pages = (
        (cover(summary, chair, args.author, args.group), None),
        (dataset_page(summary), None),
        (architecture_page(summary), "architecture"),
        (protocol_page(summary), None),
        (curves_page(summary), "learning_curves"),
        (results_page(summary), "lr_comparison"),
        (examples_page(summary, test, args.results), "test_objects"),
        (conclusions_page(summary), None),
    )
    args.pdf.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(args.pdf, metadata={
        "Title": "Вариант 4. Скорость обучения Point Transformer", "Author": args.author,
        "Subject": "Классификация облаков точек ModelNet40", "Keywords": "ModelNet40, Point Transformer, PyTorch",
    }) as pdf:
        for fig, filename in pages:
            pdf.savefig(fig)
            if filename:
                fig.savefig(figures / f"{filename}.png", dpi=160, facecolor="white")
            plt.close(fig)
    print(args.pdf)


if __name__ == "__main__":
    main()
