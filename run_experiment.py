# run_experiment.py — главный файл запуска эксперимента
from src.config import *
from src.data_loader import load_assets
from src.features import add_sma, add_momentum, add_regression_features
from src.strategies import sma_strategy, sma_with_regression, momentum_strategy
from src.backtest import backtest
from src.metrics import max_drawdown
from src.models import apply_linear_regression_filter
from src.plots import plot_equity_interactive, plot_portfolio, plot_price_with_signals
from src.portfolio import build_equal_weight_portfolio
import numpy as np
import math


def main():
    print("Запуск main()")
    print("Формируем список тикеров...")
    tickers = STOCKS + CRYPTO
    print(f"Тикеры: {tickers}")
    print("Начинаем загрузку данных...")
    data = load_assets(tickers, START_DATE, END_DATE)
    print("Загрузка данных завершена")

    sma_returns = {}
    sma_reg_returns = {}
    momentum_returns = {}
    buy_hold_returns = {}

    for ticker, df in data.items():
        if df.empty:
            print(f"Пропуск {ticker}: данные отсутствуют")
            continue

        print(f"\nАктив: {ticker}")
        last_price = float(df["close"].iloc[-1])

        # ===== SMA =====
        df_sma = add_sma(df, SMA_SHORT, SMA_LONG)
        df_sma = sma_strategy(df_sma)
        df_sma = backtest(df_sma)

        last_signal = int(df_sma["signal"].iloc[-1])
        if last_signal == 1:
            sma_action = "ПОКУПАТЬ / ДЕРЖАТЬ"
        else:
            sma_action = "ПРОДАВАТЬ / В КЭШ"
        print(f"SMA сигнал: {sma_action} | Цена: {last_price:.2f}")

        # ===== Вероятностная оценка (SMA) =====
        future_returns = df_sma["returns"].shift(-1)
        condition_mask = df_sma["signal"] == 1
        conditional_sample = future_returns[condition_mask].dropna()

        n_obs = len(conditional_sample)
        if n_obs > 30:
            p_hat = np.mean(conditional_sample > 0)
            mean_ret = np.mean(conditional_sample)

            se = np.sqrt(p_hat * (1 - p_hat) / n_obs)
            ci_low = p_hat - 1.96 * se
            ci_high = p_hat + 1.96 * se

            print("Вероятностная оценка (SMA):")
            print(f"  P(рост | сигнал=1) = {p_hat:.3f}")
            print(f"  95% ДИ: [{ci_low:.3f}; {ci_high:.3f}]")
            print(f"  Средняя доходность на следующий день: {mean_ret:.4f}")
            print(f"  Число наблюдений: {n_obs}")

            # Z-тест против 0.5
            p0 = 0.5
            z_stat = (p_hat - p0) / np.sqrt(p0 * (1 - p0) / n_obs)
            p_value = 2 * (1 - 0.5 * (1 + math.erf(abs(z_stat) / math.sqrt(2))))

            print(f"  Z-статистика: {z_stat:.3f}")
            print(f"  p-value: {p_value:.4f}")

            print("\nИТОГОВАЯ СТАТИСТИЧЕСКАЯ ИНТЕРПРЕТАЦИЯ:")
            print(f"Актив: {ticker}")
            print(f"Сигнал стратегии: {sma_action}")
            print(f"Историческая вероятность роста при текущем состоянии: {p_hat:.2f}")
            print(f"95% доверительный интервал: [{ci_low:.2f}; {ci_high:.2f}]")
            print(f"Средняя доходность на следующий день: {mean_ret*100:.2f}%")
            print(f"Количество наблюдений: {n_obs}")

            if p_value < 0.05:
                print(f"Статистически значимое отклонение от 0.5 (p-value = {p_value:.3f})")
            else:
                print(f"Статистически НЕзначимое отклонение от 0.5 (p-value = {p_value:.3f})")
        else:
            print("Недостаточно наблюдений для вероятностной оценки (SMA)")

        print("Максимальная просадка (SMA):", round(max_drawdown(df_sma["equity"]), 4))
        plot_equity_interactive(df_sma, f"SMA vs Buy & Hold ({ticker})")

        # ===== SMA + Regression =====
        if USE_REGRESSION_FILTER:
            # Добавляем признаки и считаем регрессионный прогноз
            df_reg = add_sma(df, SMA_SHORT, SMA_LONG)
            df_reg = add_regression_features(df_reg, REG_LAGS, REG_VOL_WINDOW)
            df_reg = apply_linear_regression_filter(df_reg, REG_TRAIN_WINDOW)

            # Применяем стратегию SMA + Regression (мягкий фильтр)
            df_reg = sma_with_regression(df_reg)
            df_reg = backtest(df_reg)

            last_signal = int(df_reg["signal"].iloc[-1])
            if last_signal == 1:
                reg_action = "ПОКУПАТЬ / ДЕРЖАТЬ"
            else:
                reg_action = "ПРОДАВАТЬ / В КЭШ"
            print(f"SMA + Regression сигнал: {reg_action} | Цена: {last_price:.2f}")

            print("Макс. просадка (SMA + Regression):", round(max_drawdown(df_reg["equity"]), 4))
            plot_equity_interactive(df_reg, f"SMA + Regression ({ticker})")

        # Momentum
        df_mom = add_momentum(df, MOMENTUM_WINDOW)
        df_mom = momentum_strategy(df_mom)
        df_mom = backtest(df_mom)

        last_signal = int(df_mom["signal"].iloc[-1])
        if last_signal == 1:
            mom_action = "ПОКУПАТЬ / ДЕРЖАТЬ"
        else:
            mom_action = "ПРОДАВАТЬ / В КЭШ"
        print(f"Momentum сигнал: {mom_action} | Цена: {last_price:.2f}")

        # Вероятностная оценка (Momentum)
        future_returns = df_mom["returns"].shift(-1)
        condition_mask = df_mom["signal"] == 1
        conditional_sample = future_returns[condition_mask].dropna()

        n_obs = len(conditional_sample)
        if n_obs > 30:
            p_hat = np.mean(conditional_sample > 0)
            mean_ret = np.mean(conditional_sample)

            se = np.sqrt(p_hat * (1 - p_hat) / n_obs)
            ci_low = p_hat - 1.96 * se
            ci_high = p_hat + 1.96 * se

            print("Вероятностная оценка (Momentum):")
            print(f"  P(рост | сигнал=1) = {p_hat:.3f}")
            print(f"  95% ДИ: [{ci_low:.3f}; {ci_high:.3f}]")
            print(f"  Средняя доходность на следующий день: {mean_ret:.4f}")
            print(f"  Число наблюдений: {n_obs}")
        else:
            print("Недостаточно наблюдений для вероятностной оценки (Momentum)")

        print("Макс. просадка (Momentum):", round(max_drawdown(df_mom["equity"]), 4))
        plot_equity_interactive(df_mom, f"Momentum ({ticker})")

        # сохраняем доходности только если стратегия реально считалась
        if not df_sma["strategy_returns"].empty:
            sma_returns[ticker] = df_sma["strategy_returns"]
            buy_hold_returns[ticker] = df_sma["returns"]

        if USE_REGRESSION_FILTER:
            if not df_reg["strategy_returns"].empty:
                sma_reg_returns[ticker] = df_reg["strategy_returns"]

        if not df_mom["strategy_returns"].empty:
            momentum_returns[ticker] = df_mom["strategy_returns"]

    if not sma_returns and not momentum_returns and not sma_reg_returns and not buy_hold_returns:
        print("Нет данных для портфеля")
        return

    portfolio_lines = {}

    if sma_returns:
        portfolio_lines["SMA Portfolio"] = build_equal_weight_portfolio(sma_returns)[1]

    if momentum_returns:
        portfolio_lines["Momentum Portfolio"] = build_equal_weight_portfolio(momentum_returns)[1]

    if sma_reg_returns:
        portfolio_lines["SMA + Regression Portfolio"] = build_equal_weight_portfolio(sma_reg_returns)[1]

    if buy_hold_returns:
        portfolio_lines["Buy & Hold Portfolio"] = build_equal_weight_portfolio(buy_hold_returns)[1]

    print("\nИТОГ ПО ПОРТФЕЛЮ:")
    for name, series in portfolio_lines.items():
        if series is not None and not series.empty:
            print(f"{name}: итоговый капитал = {series.iloc[-1]:.2f}")

    if portfolio_lines:
        plot_portfolio(portfolio_lines, "Сравнение портфельных стратегий")
    else:
        print("Портфельные данные отсутствуют :(")


if __name__ == "__main__":
    main()