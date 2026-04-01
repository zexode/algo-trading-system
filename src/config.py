# src/config.py Все параметры системы — в одном месте
# Активы
STOCKS = ["AAPL", "MSFT", "GOOGL"]
CRYPTO = ["BTC-USD", "ETH-USD"]

# Даты
START_DATE = "2019-01-01"
END_DATE = "2025-01-01"

# Параметры стратегии SMA
SMA_SHORT = 50
SMA_LONG = 200

# Финансовые параметры
INITIAL_CAPITAL = 100_000
COMMISSION = 0.001  # 0.1%

# Параметры momentum-стратегии
MOMENTUM_WINDOW = 60

# Параметры модели прогнозирования (линейная регрессия)
USE_REGRESSION_FILTER = True

# Окно обучения регрессии (примерно 1 торговый год)
REG_TRAIN_WINDOW = 252

# Количество лагов доходности
REG_LAGS = [1, 2, 3, 4, 5]

# Окно расчёта волатильности
REG_VOL_WINDOW = 20