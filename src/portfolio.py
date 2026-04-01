# src/portfolio.py
import pandas as pd


def build_equal_weight_portfolio(returns_dict: dict):
    """
    Формирует равновзвешенный портфель по доходностям активов.

    - Автоматически приводит DatetimeIndex к tz-naive
    - Игнорирует пустые и None-серии
    - На каждом шаге использует доступные активы
    """

    if not returns_dict:
        return None, None

    cleaned = {}

    for ticker, series in returns_dict.items():
        if series is None or series.empty:
            continue

        s = series.copy()

        # Приводим индекс к tz-naive, если нужно
        if isinstance(s.index, pd.DatetimeIndex) and s.index.tz is not None:
            s.index = s.index.tz_localize(None)

        cleaned[ticker] = s

    if not cleaned:
        return None, None

    # Объединяем доходности по времени
    df = pd.DataFrame(cleaned)

    # Удаляем даты, где нет ни одного актива
    df = df.dropna(how="all")

    if df.empty:
        return None, None

    # Равновзвешенная доходность портфеля:
    # среднее по доступным активам на каждый момент времени
    portfolio_returns = df.mean(axis=1)

    # Кривая капитала
    portfolio_equity = (1 + portfolio_returns).cumprod()

    return portfolio_returns, portfolio_equity