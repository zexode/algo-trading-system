# src/backtest.py
import numpy as np
import pandas as pd


def backtest(
    df: pd.DataFrame,
    price_col: str = "close",
    fee_per_trade: float = 0.0,
) -> pd.DataFrame:
    """
    Простой бэктест для лонг-стратегий (signal ∈ {0,1}).

    Правила:
    - signal[t] формируется по данным на t
    - сделка исполняется на следующем баре: position[t] = signal[t-1]
    - strategy_returns[t] = position[t] * returns[t]
    - комиссия fee_per_trade списывается при изменении позиции (вход/выход)

    На выходе добавляет колонки:
    returns, position, strategy_returns, equity, buy_hold
    """
    df = df.copy()

    if price_col not in df.columns:
        # fallback, если где-то осталась "price"
        if "price" in df.columns:
            price_col = "price"
        else:
            raise KeyError(f"Нет колонки цены '{price_col}' (и нет 'price')")

    # Доходности актива
    df["returns"] = pd.to_numeric(df[price_col], errors="coerce").pct_change().fillna(0.0)

    # Сигнал (0/1)
    if "signal" not in df.columns:
        df["signal"] = 0

    df["signal"] = pd.to_numeric(df["signal"], errors="coerce").fillna(0.0)
    df["signal"] = (df["signal"] > 0).astype(int)

    # Позиция: исполняем сигнал со сдвигом на 1 бар (без заглядывания вперёд)
    df["position"] = df["signal"].shift(1).fillna(0).astype(int)

    # Изменение позиции (для комиссий)
    trades = df["position"].diff().abs().fillna(0.0)

    # Доходность стратегии
    df["strategy_returns"] = df["position"] * df["returns"]

    # Комиссия (опционально)
    if fee_per_trade and fee_per_trade > 0:
        df["strategy_returns"] = df["strategy_returns"] - fee_per_trade * trades

    # Капитал стратегии и buy&hold
    df["equity"] = (1.0 + df["strategy_returns"]).cumprod()
    df["buy_hold"] = (1.0 + df["returns"]).cumprod()

    return df