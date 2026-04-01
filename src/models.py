# src/models.py
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


def apply_linear_regression_filter(
    df: pd.DataFrame,
    train_window: int = 252,
    threshold: float = 0.0005,
) -> pd.DataFrame:
    """
    Walk-forward линейная регрессия с мягким порогом.
    Модель используется как ФИЛЬТР, а не как постоянный источник сигнала.

    Выход:
    - predicted_return: прогноз доходности
    - reg_signal: {-1, 0, 1}
    """
    df = df.copy()

    # --- returns ---
    if "returns" not in df.columns:
        if "close" in df.columns:
            df["returns"] = pd.to_numeric(df["close"], errors="coerce").pct_change()
        elif "price" in df.columns:
            df["returns"] = pd.to_numeric(df["price"], errors="coerce").pct_change()
        else:
            raise KeyError("Нет price/close для расчёта returns")

    df["returns"] = df["returns"].fillna(0.0)

    # --- признаки ---
    feature_cols = [c for c in df.columns if c.startswith("lag_")]
    if "vol" in df.columns:
        feature_cols.append("vol")
    if "rho" in df.columns:
        feature_cols.append("rho")

    df["predicted_return"] = np.nan
    df["reg_signal"] = 0

    if not feature_cols:
        return df

    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    y = df["returns"].shift(-1)

    n = len(df)

    for t in range(train_window, n - 1):
        X_train = X.iloc[t - train_window : t]
        y_train = y.iloc[t - train_window : t]

        mask = X_train.notna().all(axis=1) & y_train.notna()
        if mask.sum() < 50:
            continue

        model = LinearRegression()
        model.fit(X_train[mask].values, y_train[mask].values)

        x_pred = X.iloc[t : t + 1]
        if not x_pred.notna().all(axis=1).iloc[0]:
            continue

        pred = model.predict(x_pred.values)[0]
        df.iloc[t, df.columns.get_loc("predicted_return")] = pred

        # --- УСИЛЕННЫЙ МЯГКИЙ ФИЛЬТР ---
        #  1  -> разрешаем LONG
        #  0  -> нейтрально (не запрещаем, но и не усиливаем)
        # -1  -> запрещаем вход (уходим в кэш)

        if pred > threshold:
            df.iloc[t, df.columns.get_loc("reg_signal")] = 1
        elif pred < -threshold:
            df.iloc[t, df.columns.get_loc("reg_signal")] = -1
        else:
            df.iloc[t, df.columns.get_loc("reg_signal")] = 0

    # сглаживаем регрессионный сигнал, чтобы избежать дребезга
    df["reg_signal"] = df["reg_signal"].rolling(3).mean().fillna(0.0)

    return df