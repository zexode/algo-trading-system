import os
import time
import pandas as pd
import yfinance as yf


CACHE_DIR = "data_cache"
os.makedirs(CACHE_DIR, exist_ok=True)


def _load_from_cache(ticker: str) -> pd.DataFrame | None:
    path = os.path.join(CACHE_DIR, f"{ticker}.csv")
    if os.path.exists(path):
        try:
            df = pd.read_csv(path, index_col=0, parse_dates=True)
            if not df.empty and "close" in df.columns:
                return df
        except Exception:
            pass
    return None


def _save_to_cache(ticker: str, df: pd.DataFrame):
    path = os.path.join(CACHE_DIR, f"{ticker}.csv")
    try:
        df.to_csv(path)
    except Exception:
        pass


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.columns = [c.lower() for c in df.columns]

    if "close" not in df.columns and "adj close" in df.columns:
        df["close"] = df["adj close"]

    return df


def load_assets(tickers, start, end, max_retries: int = 5, sleep_sec: float = 2.0):
    """
    Надёжная загрузка данных:
    - кэширование на диск;
    - несколько попыток;
    - fallback через Ticker.history();
    - защита от пустых DataFrame;
    - всегда возвращает колонку `close`.
    """
    data = {}

    for ticker in tickers:
        # 1. пробуем кэш
        df = _load_from_cache(ticker)
        if df is not None:
            data[ticker] = df
            continue

        df = None

        for attempt in range(1, max_retries + 1):
            try:
                yf.set_tz_cache_location(os.getcwd())

                df = yf.download(
                    ticker,
                    start=start,
                    end=end,
                    progress=False,
                    threads=False,
                    auto_adjust=False,
                    timeout=10,
                )

                if df is not None and not df.empty:
                    break

            except Exception:
                pass

            time.sleep(sleep_sec)

        # fallback через history()
        if df is None or df.empty:
            try:
                t = yf.Ticker(ticker)
                df = t.history(start=start, end=end)
            except Exception:
                df = None

        if df is None or df.empty:
            print(f"[WARNING] {ticker}: данные не получены")
            continue

        df = _normalize_columns(df)

        if "close" not in df.columns:
            print(f"[WARNING] {ticker}: нет колонки close")
            continue

        df = df.dropna(subset=["close"])
        if df.empty:
            print(f"[WARNING] {ticker}: данные пусты после очистки")
            continue

        _save_to_cache(ticker, df)
        data[ticker] = df

    return data