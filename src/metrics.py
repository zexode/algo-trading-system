# src/metrics.py Метрика риска — максимальная просадка
def max_drawdown(series):
    cumulative_max = series.cummax()
    drawdown = series / cumulative_max - 1
    return drawdown.min()
# src/metrics.py
# Метрики эффективности и риска

import numpy as np


def max_drawdown(equity_series) -> float:
    """
    Максимальная просадка (Max Drawdown).

    Ожидается временной ряд капитала (equity). Возвращает минимальное значение
    просадки как отрицательное число (например, -0.35 означает -35%).
    """
    s = equity_series.dropna()

    if len(s) == 0:
        return float("nan")

    cumulative_max = s.cummax()
    drawdown = s / cumulative_max - 1.0
    return float(drawdown.min())