#!/usr/bin/env python3
"""Analisis ROC para scores de clientes e impostores.

Formato de entrada:
    - Una linea por score.
    - Cada linea puede contener solo el score o "id score".
    - Si hay varias columnas numericas, se toma la ultima como score.

Ejemplo:
    python roc_analysis.py Scores/scoresA_clientes Scores/scoresA_impostores --x 0.01
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


NUMBER_RE = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")


@dataclass(frozen=True)
class RocPoints:
    thresholds: list[float]
    fpr: list[float]
    fnr: list[float]
    tpr: list[float]


@dataclass(frozen=True)
class OperatingPoint:
    value: float
    threshold: float
    exact: bool


def parse_rate(value: str) -> float:
    rate = float(value)
    if rate < 0:
        raise argparse.ArgumentTypeError("Las tasas deben ser >= 0.")
    if rate > 1:
        if rate > 100:
            raise argparse.ArgumentTypeError("La tasa debe estar en [0, 1] o [0, 100].")
        rate = rate / 100.0
    return rate


def load_scores(path: Path) -> list[float]:
    scores: list[float] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            matches = NUMBER_RE.findall(line.replace(",", " "))
            if not matches:
                raise ValueError(f"No se encontro ningun numero en {path} (linea {line_number}).")
            scores.append(float(matches[-1]))

    if not scores:
        raise ValueError(f"El fichero {path} no contiene scores.")

    return scores


def build_roc_points(client_scores: Sequence[float], impostor_scores: Sequence[float]) -> RocPoints:
    if not client_scores or not impostor_scores:
        raise ValueError("Se necesitan scores de clientes e impostores.")

    labelled_scores = [(score, 1) for score in client_scores]
    labelled_scores.extend((score, 0) for score in impostor_scores)
    labelled_scores.sort(key=lambda item: item[0], reverse=True)

    positives = float(len(client_scores))
    negatives = float(len(impostor_scores))

    thresholds = [math.inf]
    tpr = [0.0]
    fpr = [0.0]

    tp = 0
    fp = 0
    index = 0

    while index < len(labelled_scores):
        score = labelled_scores[index][0]
        while index < len(labelled_scores) and labelled_scores[index][0] == score:
            if labelled_scores[index][1] == 1:
                tp += 1
            else:
                fp += 1
            index += 1

        thresholds.append(score)
        tpr.append(tp / positives)
        fpr.append(fp / negatives)

    fnr = [1.0 - value for value in tpr]
    return RocPoints(thresholds=thresholds, fpr=fpr, fnr=fnr, tpr=tpr)


def trapezoidal_area(xs: Sequence[float], ys: Sequence[float]) -> float:
    area = 0.0
    for idx in range(1, len(xs)):
        width = xs[idx] - xs[idx - 1]
        height = (ys[idx] + ys[idx - 1]) / 2.0
        area += width * height
    return area


def compute_d_prime(client_scores: Sequence[float], impostor_scores: Sequence[float]) -> float:
    client_mean = sum(client_scores) / len(client_scores)
    impostor_mean = sum(impostor_scores) / len(impostor_scores)

    client_var = sum((score - client_mean) ** 2 for score in client_scores) / len(client_scores)
    impostor_var = sum((score - impostor_mean) ** 2 for score in impostor_scores) / len(impostor_scores)

    pooled_std = math.sqrt((client_var + impostor_var) / 2.0)
    if pooled_std == 0:
        return math.inf if client_mean != impostor_mean else 0.0
    return (client_mean - impostor_mean) / pooled_std


def interpolate_threshold(left: float, right: float, ratio: float) -> float:
    if math.isinf(left) or math.isinf(right):
        if ratio <= 0.0:
            return left
        if ratio >= 1.0:
            return right
        return left if ratio < 0.5 else right
    return left + ratio * (right - left)


def interpolate_on_curve(
    xs: Sequence[float],
    ys: Sequence[float],
    thresholds: Sequence[float],
    target: float,
) -> OperatingPoint:
    if len(xs) != len(ys) or len(xs) != len(thresholds):
        raise ValueError("Las series ROC no tienen la misma longitud.")

    if target <= xs[0]:
        return OperatingPoint(value=ys[0], threshold=thresholds[0], exact=math.isclose(target, xs[0]))
    if target >= xs[-1]:
        return OperatingPoint(value=ys[-1], threshold=thresholds[-1], exact=math.isclose(target, xs[-1]))

    best_index = min(range(len(xs)), key=lambda idx: abs(xs[idx] - target))

    for idx in range(1, len(xs)):
        left_x = xs[idx - 1]
        right_x = xs[idx]
        lower = min(left_x, right_x)
        upper = max(left_x, right_x)

        if lower <= target <= upper:
            left_y = ys[idx - 1]
            right_y = ys[idx]
            left_t = thresholds[idx - 1]
            right_t = thresholds[idx]

            if math.isclose(target, left_x) and math.isclose(target, right_x):
                mid_value = (left_y + right_y) / 2.0
                mid_threshold = interpolate_threshold(left_t, right_t, 0.5)
                return OperatingPoint(value=mid_value, threshold=mid_threshold, exact=True)

            if math.isclose(left_x, right_x):
                mid_value = (left_y + right_y) / 2.0
                mid_threshold = interpolate_threshold(left_t, right_t, 0.5)
                return OperatingPoint(value=mid_value, threshold=mid_threshold, exact=True)

            ratio = (target - left_x) / (right_x - left_x)
            value = left_y + ratio * (right_y - left_y)
            threshold = interpolate_threshold(left_t, right_t, ratio)
            return OperatingPoint(value=value, threshold=threshold, exact=True)

    return OperatingPoint(value=ys[best_index], threshold=thresholds[best_index], exact=False)


def find_equal_error_rate(points: RocPoints) -> OperatingPoint:
    diffs = [fpr - fnr for fpr, fnr in zip(points.fpr, points.fnr)]
    best_index = min(range(len(diffs)), key=lambda idx: abs(diffs[idx]))

    for idx in range(1, len(diffs)):
        left_diff = diffs[idx - 1]
        right_diff = diffs[idx]

        if math.isclose(left_diff, 0.0) and math.isclose(right_diff, 0.0):
            eer = (points.fpr[idx - 1] + points.fpr[idx]) / 2.0
            threshold = interpolate_threshold(points.thresholds[idx - 1], points.thresholds[idx], 0.5)
            return OperatingPoint(value=eer, threshold=threshold, exact=True)

        if math.isclose(left_diff, 0.0):
            return OperatingPoint(value=points.fpr[idx - 1], threshold=points.thresholds[idx - 1], exact=True)

        if math.isclose(right_diff, 0.0):
            return OperatingPoint(value=points.fpr[idx], threshold=points.thresholds[idx], exact=True)

        if (left_diff < 0.0 < right_diff) or (left_diff > 0.0 > right_diff):
            ratio = -left_diff / (right_diff - left_diff)
            eer = points.fpr[idx - 1] + ratio * (points.fpr[idx] - points.fpr[idx - 1])
            threshold = interpolate_threshold(points.thresholds[idx - 1], points.thresholds[idx], ratio)
            return OperatingPoint(value=eer, threshold=threshold, exact=True)

    return OperatingPoint(
        value=(points.fpr[best_index] + points.fnr[best_index]) / 2.0,
        threshold=points.thresholds[best_index],
        exact=False,
    )


def format_threshold(value: float) -> str:
    if math.isinf(value):
        return "inf"
    return f"{value:.6f}"


def format_rate(value: float) -> str:
    return f"{value:.6f} ({value * 100:.3f}%)"


def write_roc_csv(points: RocPoints, output_path: Path) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["threshold", "fpr", "fnr", "tpr"])
        for threshold, fpr, fnr, tpr in zip(points.thresholds, points.fpr, points.fnr, points.tpr):
            writer.writerow(
                [
                    "inf" if math.isinf(threshold) else f"{threshold:.12g}",
                    f"{fpr:.12g}",
                    f"{fnr:.12g}",
                    f"{tpr:.12g}",
                ]
            )


def maybe_save_plot(points: RocPoints, output_path: Path) -> str | None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return "No se pudo generar la figura ROC porque matplotlib no esta instalado."

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(points.fpr, points.tpr, marker="o", markersize=2, linewidth=1.2, label="ROC")
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.0, color="gray", label="Azar")
    ax.set_xlabel("False Positive Rate (FP)")
    ax.set_ylabel("True Positive Rate (1 - FN)")
    ax.set_title("Curva ROC")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, linestyle=":", linewidth=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return None


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Calcula curva ROC, AUC, d-prime y puntos de operacion a partir de scores."
    )
    parser.add_argument("client_file", type=Path, help="Fichero con scores de clientes.")
    parser.add_argument("impostor_file", type=Path, help="Fichero con scores de impostores.")
    parser.add_argument(
        "--x",
        type=parse_rate,
        default=0.01,
        help="Valor por defecto para FP(FN=X) y FN(FP=X). Acepta [0,1] o porcentaje [0,100].",
    )
    parser.add_argument(
        "--fn-target",
        type=parse_rate,
        default=None,
        help="Valor de X para calcular FP(FN=X). Si no se indica, se usa --x.",
    )
    parser.add_argument(
        "--fp-target",
        type=parse_rate,
        default=None,
        help="Valor de X para calcular FN(FP=X). Si no se indica, se usa --x.",
    )
    parser.add_argument(
        "--roc-csv",
        type=Path,
        default=Path("roc_points.csv"),
        help="Ruta donde guardar los puntos de la curva ROC en CSV.",
    )
    parser.add_argument(
        "--roc-png",
        type=Path,
        default=Path("roc_curve.png"),
        help="Ruta donde guardar la figura ROC en PNG.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="No genera la figura PNG de la ROC.",
    )
    return parser


def print_summary(
    fp_at_fn: OperatingPoint,
    fn_at_fp: OperatingPoint,
    eer: OperatingPoint,
    auc: float,
    d_prime: float,
    fn_target: float,
    fp_target: float,
) -> None:
    print("Resultados")
    print(f"  FP(FN = {fn_target:.6f}) = {format_rate(fp_at_fn.value)} ; umbral = {format_threshold(fp_at_fn.threshold)}")
    print(f"  FN(FP = {fp_target:.6f}) = {format_rate(fn_at_fp.value)} ; umbral = {format_threshold(fn_at_fp.threshold)}")
    print(f"  FP = FN = {format_rate(eer.value)} ; umbral = {format_threshold(eer.threshold)}")
    print(f"  Area bajo la curva ROC = {auc:.6f}")
    print(f"  D-Prime = {d_prime:.6f}")
    print()
    print("Archivos generados")
    print("  Curva ROC (CSV): ver salida indicada en --roc-csv")
    print("  Curva ROC (PNG): ver salida indicada en --roc-png si no se uso --no-plot")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_argument_parser()
    args = parser.parse_args(argv)

    fn_target = args.fn_target if args.fn_target is not None else args.x
    fp_target = args.fp_target if args.fp_target is not None else args.x

    if not 0.0 <= fn_target <= 1.0 or not 0.0 <= fp_target <= 1.0:
        parser.error("Las tasas objetivo deben estar dentro de [0, 1].")

    try:
        client_scores = load_scores(args.client_file)
        impostor_scores = load_scores(args.impostor_file)
        points = build_roc_points(client_scores, impostor_scores)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    fp_at_fn = interpolate_on_curve(
        xs=list(reversed(points.fnr)),
        ys=list(reversed(points.fpr)),
        thresholds=list(reversed(points.thresholds)),
        target=fn_target,
    )
    fn_at_fp = interpolate_on_curve(
        xs=points.fpr,
        ys=points.fnr,
        thresholds=points.thresholds,
        target=fp_target,
    )
    eer = find_equal_error_rate(points)
    auc = trapezoidal_area(points.fpr, points.tpr)
    d_prime = compute_d_prime(client_scores, impostor_scores)

    try:
        write_roc_csv(points, args.roc_csv)
    except OSError as exc:
        print(f"Error al escribir el CSV ROC: {exc}", file=sys.stderr)
        return 1

    plot_message = None
    if not args.no_plot:
        plot_message = maybe_save_plot(points, args.roc_png)

    print_summary(fp_at_fn, fn_at_fp, eer, auc, d_prime, fn_target, fp_target)

    if plot_message:
        print()
        print(plot_message)
    else:
        print(f"  CSV ROC guardado en: {args.roc_csv}")
        if not args.no_plot:
            print(f"  Figura ROC guardada en: {args.roc_png}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
