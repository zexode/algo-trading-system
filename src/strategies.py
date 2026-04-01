# src/strategies.py
# Торговые стратегии (финальная согласованная логика: signal = позиция 0/1)

import pandas as pd


def sma_strategy(df: pd.DataFrame) -> pd.DataFrame:
    """
    SMA трендовая стратегия (LONG-only).
    signal = 1, если sma_short > sma_long (находимся в позиции),
    иначе 0 (вне позиции).

    Это именно "режим позиции", а не разовый вход.
    """
    df = df.copy()
    df["signal"] = 0

    cond = (df["sma_short"] > df["sma_long"])
    df.loc[cond, "signal"] = 1

    df["signal"] = df["signal"].fillna(0).astype(int)
    return df


def sma_with_regression(df: pd.DataFrame, threshold: float = 0.0005) -> pd.DataFrame:
    """
    SMA + Regression (фильтр удержания позиции).

    Базовая позиция: sma_short > sma_long.
    Регрессионный фильтр:
      - если есть reg_signal ∈ {-1, 0, 1}, то в позиции только при reg_signal == 1
      - иначе, если есть predicted_return, то в позиции только при predicted_return > threshold
      - если прогноза нет, работаем как обычная SMA

    Итог: signal = 1 только когда И SMA тренд вверх, И прогноз положительный.
    """
    df = df.copy()

    # 1) Базовая SMA-позиция
    base = (df["sma_short"] > df["sma_long"])

    # 2) Фильтр по регрессии (по приоритету)
    if "reg_signal" in df.columns:
        reg = pd.to_numeric(df["reg_signal"], errors="coerce").fillna(0.0)
        reg_filter = (reg > 0)  # 1 = разрешаем, 0/-1 = запрещаем
    elif "predicted_return" in df.columns:
        pr = pd.to_numeric(df["predicted_return"], errors="coerce").fillna(0.0)
        reg_filter = (pr > float(threshold))
    else:
        reg_filter = pd.Series(True, index=df.index)

    df["signal"] = (base & reg_filter).astype(int)
    return df


def momentum_strategy(df: pd.DataFrame, threshold: float = 0.0) -> pd.DataFrame:
    """
    Улучшенная Momentum стратегия (LONG-only).

    Условия входа / удержания позиции:
    1) |momentum| >= threshold  (отсечение шума)
    2) momentum > 0             (восходящий импульс)
    3) цена выше долгосрочного тренда (close > sma_long)

    signal = 1 — в позиции
    signal = 0 — вне позиции
    """
    df = df.copy()
    df["signal"] = 0

    # базовый momentum-фильтр
    mom_ok = (df["momentum"] > threshold)

    # трендовый фильтр
    if "sma_long" in df.columns:
        trend_ok = (df["close"] > df["sma_long"])
    else:
        trend_ok = True

    df.loc[mom_ok & trend_ok, "signal"] = 1
    df["signal"] = df["signal"].fillna(0).astype(int)

    return df