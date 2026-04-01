# src/plots.py
# Визуализация результатов (интерактивные графики)

import pandas as pd
import plotly.graph_objects as go


def plot_equity_interactive(df: pd.DataFrame, title: str):
    """
    Интерактивный график для одного актива:
    капитал стратегии vs Buy & Hold.
    """
    plot_df = df[["equity", "buy_hold"]].dropna()

    # --- Нормализованная цена для корректного сравнения ---
    if "close" in df.columns:
        price_series = df["close"].dropna()
        if not price_series.empty:
            normalized_price = price_series / price_series.iloc[0]
            plot_df = plot_df.join(normalized_price.rename("normalized_price"), how="left")
        else:
            plot_df["normalized_price"] = None
    else:
        plot_df["normalized_price"] = None

    if plot_df.empty:
        print(f"[WARNING] График не построен (нет данных): {title}")
        return

    signal = df.get("signal", pd.Series(0, index=df.index)).fillna(0)

    buy_idx = (signal.shift(1) == 0) & (signal == 1)
    sell_idx = (signal.shift(1) == 1) & (signal == 0)

    buy_points = plot_df.loc[plot_df.index.intersection(df.index[buy_idx])]
    sell_points = plot_df.loc[plot_df.index.intersection(df.index[sell_idx])]

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=plot_df.index,
            y=plot_df["equity"],
            mode="lines",
            name="Стратегия",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=plot_df.index,
            y=plot_df["buy_hold"],
            mode="lines",
            name="Buy & Hold",
        )
    )

    # --- Добавляем нормализованную цену ---
    if "normalized_price" in plot_df.columns:
        fig.add_trace(
            go.Scatter(
                x=plot_df.index,
                y=plot_df["normalized_price"],
                mode="lines",
                name="Нормализованная цена",
                line=dict(dash="dot")
            )
        )

    if not buy_points.empty:
        fig.add_trace(
            go.Scatter(
                x=buy_points.index,
                y=buy_points["equity"],
                mode="markers",
                name="BUY",
                marker=dict(symbol="triangle-up", size=10, color="green"),
            )
        )

    if not sell_points.empty:
        fig.add_trace(
            go.Scatter(
                x=sell_points.index,
                y=sell_points["equity"],
                mode="markers",
                name="SELL",
                marker=dict(symbol="triangle-down", size=10, color="red"),
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title="Дата",
        yaxis_title="Капитал",
        hovermode="x unified",
        template="plotly_white",
    )

    fig.show()


def plot_portfolio(equity_dict: dict, title: str):
    """
    Интерактивный график портфеля:
    сравнение стратегий на уровне портфеля.
    """
    fig = go.Figure()
    has_data = False

    for name, equity in equity_dict.items():
        if equity is None:
            continue

        series = pd.Series(equity).dropna()
        if series.empty:
            continue

        has_data = True

        fig.add_trace(
            go.Scatter(
                x=series.index,
                y=series.values,
                mode="lines",
                name=name,
            )
        )

    if not has_data:
        print(f"[WARNING] Портфельный график не построен (нет данных): {title}")
        return

    fig.update_layout(
        title=title,
        xaxis_title="Дата",
        yaxis_title="Капитал портфеля",
        hovermode="x unified",
        template="plotly_white",
    )

    fig.show()


def plot_price_with_signals(df: pd.DataFrame, title: str):
    """
    Интерактивный график цены актива с сигналами BUY / SELL.
    Используется для визуального объяснения логики стратегии.
    """
    if "close" not in df.columns or "signal" not in df.columns:
        print(f"[WARNING] График цены не построен (нет данных): {title}")
        return

    price = df["close"].dropna()
    signal = df["signal"].fillna(0)

    if price.empty:
        print(f"[WARNING] График цены не построен (пустой ряд): {title}")
        return

    buy_idx = (signal.shift(1) == 0) & (signal == 1)
    sell_idx = (signal.shift(1) == 1) & (signal == 0)

    buy_points = df.loc[buy_idx, "close"].dropna()
    sell_points = df.loc[sell_idx, "close"].dropna()

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=price.index,
            y=price.values,
            mode="lines",
            name="Цена актива",
        )
    )

    if not buy_points.empty:
        fig.add_trace(
            go.Scatter(
                x=buy_points.index,
                y=buy_points.values,
                mode="markers",
                name="BUY",
                marker=dict(symbol="triangle-up", size=10, color="green"),
            )
        )

    if not sell_points.empty:
        fig.add_trace(
            go.Scatter(
                x=sell_points.index,
                y=sell_points.values,
                mode="markers",
                name="SELL",
                marker=dict(symbol="triangle-down", size=10, color="red"),
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title="Дата",
        yaxis_title="Цена",
        hovermode="x unified",
        template="plotly_white",
    )

    fig.show()