"""Вариант 4: независимый перенос RGB по ближайшей точке и проверка CloudCompare.

Запуск: python solution.py
Исходники и результаты находятся рядом с этим скриптом.
"""
from pathlib import Path
import csv
import json
import platform
import re

import numpy as np
import plotly
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent
TOL = 1e-5


def load_ascii(path):
    """Читает ASCII с комментариями // или # и пробельным разделителем."""
    with Path(path).open(encoding="utf-8-sig") as stream:
        rows = [line for line in stream if line.strip()
                and not line.lstrip().startswith(("//", "#"))]
    result = np.loadtxt(rows, ndmin=2)
    if not np.isfinite(result).all():
        raise ValueError(f"{path.name}: есть нечисловые или бесконечные значения")
    return result


def int_values(values, name):
    if not np.array_equal(values, np.rint(values)):
        raise ValueError(f"{name}: ожидаются целые числа")
    return values.astype(np.int64)


def validate_ids(values, name):
    ids = int_values(values, name)
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f"{name}: ID должны быть уникальными")
    return ids


def expected_from_grid(target):
    """Контроль по условию задачи, без использования результата поиска соседей."""
    grid_xy = (target[:, :2] - [0.02, 0.01]) / 0.25
    if not np.allclose(grid_xy, np.rint(grid_xy), atol=1e-10, rtol=0):
        raise ValueError("Получатель не соответствует заданной смещённой сетке")
    xy = np.rint(grid_xy).astype(int)
    if np.any((xy < 0) | (xy > 19)) or np.any(target[:, 2] != 0):
        raise ValueError("Ожидалась сетка 20 × 20 на Z = 0")
    if len(np.unique(xy, axis=0)) != 400:
        raise ValueError("В сетке должны быть все 400 разных узлов")
    palette = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]])
    group = np.where(xy[:, 0] < 7, 0, np.where(xy[:, 0] < 14, 1, 2))
    return palette[group], xy[:, 1] * 20 + xy[:, 0] + 1


def make_figure(source, target, result_rgb, nearest):
    fig = make_subplots(rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "scene"}]],
                        subplot_titles=("Источник: исходные RGB", "Получатель: RGB рассчитаны Python"))
    for col, xyz, rgb, ids, neighbor_ids in [
        (1, source[:, :3], source[:, 3:6], source[:, 6], source[:, 6]),
        (2, target[:, :3], result_rgb, target[:, 3], source[nearest, 6]),
    ]:
        colors = [f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in rgb]
        custom = np.column_stack((ids, rgb, neighbor_ids)).astype(int)
        fig.add_trace(go.Scatter3d(
            x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="markers",
            marker=dict(size=4, color=colors, opacity=1), customdata=custom,
            name="Источник" if col == 1 else "Получатель",
            hovertemplate="ID: %{customdata[0]}<br>XYZ: (%{x:.2f}, %{y:.2f}, %{z:.2f}) м"
            "<br>RGB: (%{customdata[1]}, %{customdata[2]}, %{customdata[3]})"
            "<br>ID источника: %{customdata[4]}<extra></extra>"), row=1, col=col)
    scene = dict(xaxis=dict(title="X, м", range=[-0.2, 5]),
                 yaxis=dict(title="Y, м", range=[-0.2, 5]),
                 zaxis=dict(title="Z, м", range=[-0.2, 0.2]),
                 aspectmode="manual", aspectratio=dict(x=1, y=1, z=0.08),
                 camera=dict(eye=dict(x=0, y=0, z=2), up=dict(x=0, y=1, z=0),
                             projection=dict(type="orthographic")))
    fig.update_layout(scene=scene, scene2=scene, template="plotly_white", height=670,
                      title="Вариант 4 · 400 точек в каждом облаке · шаг 0,25 м",
                      font=dict(family="Arial", size=14), showlegend=False,
                      margin=dict(l=10, r=10, b=20, t=90))
    return fig


def read_colored_export(path):
    data = load_ascii(path)
    # CloudCompare обычно пишет XYZ RGB ID; заголовок позволяет учесть XYZ ID RGB.
    headers = [line.lstrip("/ #\t\ufeff").strip() for line in Path(path).read_text(
        encoding="utf-8-sig").splitlines() if line.lstrip().startswith(("//", "#"))]
    for line in headers:
        names = re.split(r"\s+", line.upper())
        required = ["X", "Y", "Z", "R", "G", "B", "ID"]
        if len(names) == data.shape[1] and all(n in names for n in required):
            return data[:, [names.index(n) for n in required]]
    if data.shape[1] != 7:
        raise ValueError("В экспорте нужны 7 столбцов X Y Z R G B ID и строка заголовка")
    print(f"{path.name}: заголовок не распознан, принят порядок X Y Z R G B ID")
    return data


def compare_files(root=ROOT):
    """Сравнение по ID; экспорт CC никогда не является входом переноса Python."""
    root = Path(root)
    target = load_ascii(root / "target_no_rgb.txt")
    target = target[np.argsort(validate_ids(target[:, 3], "ID получателя"))]
    expected, _ = expected_from_grid(target)
    py = read_colored_export(root / "python_result.txt")
    py = py[np.argsort(validate_ids(py[:, 6], "ID Python"))]
    if not np.array_equal(py[:, 6], target[:, 3]):
        raise ValueError("Набор ID Python отличается от исходного получателя")
    py_rgb = int_values(py[:, 3:6], "RGB Python")
    metrics = {
        "python_points": len(py),
        "python_expected_rgb_mismatches": int(np.count_nonzero(np.any(py_rgb != expected, axis=1))),
        "python_max_xyz_error_m": float(np.max(np.abs(py[:, :3] - target[:, :3]))),
        "xyz_tolerance_m": TOL,
        "cloudcompare_status": "pending",
    }
    cc_path = root / "cc_result.txt"
    cc = cc_rgb = None
    if cc_path.exists():
        cc = read_colored_export(cc_path)
        cc = cc[np.argsort(validate_ids(cc[:, 6], "ID CloudCompare"))]
        if not np.array_equal(cc[:, 6], target[:, 3]):
            raise ValueError("Набор ID CloudCompare отличается: сохраните только получатель со всеми ID")
        cc_rgb = int_values(cc[:, 3:6], "RGB CloudCompare")
        if np.any((cc_rgb < 0) | (cc_rgb > 255)):
            raise ValueError("Каналы RGB CloudCompare должны быть в диапазоне 0–255")
        metrics.update(
            cloudcompare_status="checked", cloudcompare_points=len(cc),
            cc_python_rgb_mismatches=int(np.count_nonzero(np.any(cc_rgb != py_rgb, axis=1))),
            cc_expected_rgb_mismatches=int(np.count_nonzero(np.any(cc_rgb != expected, axis=1))),
            cc_python_max_channel_error=int(np.max(np.abs(cc_rgb - py_rgb))),
            cc_max_xyz_error_m=float(np.max(np.abs(cc[:, :3] - target[:, :3]))),
            cc_python_max_xyz_error_m=float(np.max(np.abs(cc[:, :3] - py[:, :3]))),
        )
        metrics["all_checks_pass"] = bool(
            metrics["cc_python_rgb_mismatches"] == 0
            and metrics["cc_expected_rgb_mismatches"] == 0
            and metrics["python_expected_rgb_mismatches"] == 0
            and max(metrics["cc_max_xyz_error_m"], metrics["python_max_xyz_error_m"],
                    metrics["cc_python_max_xyz_error_m"]) <= TOL)
    with (root / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "control_R", "control_G", "control_B", "Python_R", "Python_G", "Python_B",
                         "CC_R", "CC_G", "CC_B", "CC_minus_Python_R", "CC_minus_Python_G", "CC_minus_Python_B",
                         "CC_XYZ_max_error_m", "status"])
        for i in range(len(target)):
            tail = [""] * 7 + ["ожидается экспорт CloudCompare"] if cc is None else [
                *cc_rgb[i], *(cc_rgb[i] - py_rgb[i]), float(np.max(np.abs(cc[i, :3] - target[i, :3]))),
                "OK" if np.array_equal(cc_rgb[i], py_rgb[i]) and np.array_equal(cc_rgb[i], expected[i])
                and np.max(np.abs(cc[i, :3] - target[i, :3])) <= TOL else "проверить"]
            writer.writerow([int(target[i, 3]), *expected[i], *py_rgb[i], *tail])
    (root / "comparison_summary.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [f"Точек Python: {len(py)}",
             f"Несовпадений RGB Python с контролем: {metrics['python_expected_rgb_mismatches']}",
             f"Максимальная ошибка XYZ Python: {metrics['python_max_xyz_error_m']:.8g} м"]
    if cc is None:
        lines.append("CloudCompare: ожидается cc_result.txt. Сравнение двух программ пока не выполнено.")
    else:
        lines.extend([f"Точек CloudCompare: {len(cc)}",
                      f"Несовпадений RGB CloudCompare / Python: {metrics['cc_python_rgb_mismatches']}",
                      f"Несовпадений RGB CloudCompare / контроль: {metrics['cc_expected_rgb_mismatches']}",
                      f"Максимальная разность RGB: {metrics['cc_python_max_channel_error']}",
                      f"Максимальная ошибка XYZ CloudCompare: {metrics['cc_max_xyz_error_m']:.8g} м",
                      f"Все проверки пройдены: {metrics['all_checks_pass']}"])
    text = "\n".join(lines)
    (root / "comparison_summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    return metrics


def main():
    source = load_ascii(ROOT / "source_rgb.txt")
    target = load_ascii(ROOT / "target_no_rgb.txt")
    if source.shape != (400, 7) or target.shape != (400, 4):
        raise ValueError("Ожидаются источник 400×7 и получатель 400×4")
    source_id = validate_ids(source[:, 6], "ID источника")
    target_id = validate_ids(target[:, 3], "ID получателя")
    source_rgb = int_values(source[:, 3:6], "RGB источника")
    if np.any((source_rgb < 0) | (source_rgb > 255)):
        raise ValueError("RGB должны быть от 0 до 255")

    # Основной алгоритм. Для каждой точки получателя перебираем все точки источника.
    delta = target[:, None, :3] - source[None, :, :3]
    distance_squared = np.sum(delta ** 2, axis=2)
    nearest = np.argmin(distance_squared, axis=1)
    result_rgb = source_rgb[nearest]

    expected_rgb, expected_source_id = expected_from_grid(target)
    two_nearest = np.sort(distance_squared, axis=1)[:, :2]
    assert np.all(two_nearest[:, 1] - two_nearest[:, 0] > 1e-12), "Есть равноудалённые соседи"
    assert np.array_equal(source_id[nearest], expected_source_id), "Не совпал ожидаемый сосед"
    assert np.array_equal(result_rgb, expected_rgb), "Не совпал ожидаемый RGB"
    result = np.column_stack((target[:, :3], result_rgb, target_id))
    np.savetxt(ROOT / "python_result.txt", result, fmt=["%.6f"] * 3 + ["%d"] * 4,
               header="X Y Z R G B ID", comments="// ")
    fig = make_figure(source, target, result_rgb, nearest)
    fig.write_html(ROOT / "python_view.html", include_plotlyjs=True, full_html=True)
    nearest_distance = np.sqrt(two_nearest[:, 0])
    print(f"Однозначный ближайший сосед: {len(nearest)} из 400 точек")
    print(f"Расстояние до него: {nearest_distance.min():.8f}–{nearest_distance.max():.8f} м")
    print(f"Минимальный зазор квадратов расстояний: {np.min(two_nearest[:, 1] - two_nearest[:, 0]):.6f} м²")
    (ROOT / "versions.txt").write_text(
        f"Python: {platform.python_version()}\nNumPy: {np.__version__}\nPlotly: {plotly.__version__}\n"
        "CloudCompare: 2.13.2 (macOS arm64, Jul 8 2024)\n", encoding="utf-8")
    compare_files()
    print("Интерактивный результат: python_view.html")


if __name__ == "__main__":
    main()
