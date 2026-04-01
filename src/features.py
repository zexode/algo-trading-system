# src/features.py
# Формирование признаков и индикаторов

def add_sma(df, short_window, long_window):
    price_col = "close"

    df["sma_short"] = df[price_col].rolling(
        window=short_window,
        min_periods=short_window
    ).mean()

    df["sma_long"] = df[price_col].rolling(
        window=long_window,
        min_periods=long_window
    ).mean()

    return df


def add_momentum(df, window, threshold=0.0):
    """
    Momentum = доходность за окно window.
    threshold — минимальный порог, отсекающий шум.
    """
    df["returns"] = df["close"].pct_change()
    df["momentum_raw"] = df["close"].pct_change(window)

    if threshold > 0:
        df["momentum"] = df["momentum_raw"].where(
            df["momentum_raw"].abs() >= threshold, 0.0
        )
    else:
        df["momentum"] = df["momentum_raw"]

    return df


def add_regression_features(df, lags, vol_window):
    df["returns"] = df["close"].pct_change()
    for lag in lags:
        df[f"lag_{lag}"] = df["returns"].shift(lag)
    df["volatility"] = df["returns"].rolling(window=vol_window).std()
    return df