# Swedish stock data exporter (free)

Det här skriptet hämtar:

1. **Alla listade bolag på Nasdaq Stockholm** (gratis endpoint från Nasdaq).
2. **OHLCV-prisdata från Yahoo Finance** via `yfinance`.
3. **Tekniska indikatorer** som kan beräknas från tidserien, t.ex:
   - Glidande medelvärden (SMA/EMA/WMA)
   - RSI
   - MACD (inkl signal och histogram)
   - Bollinger Bands
   - ATR / true range
   - Volatilitet
   - Momentum / ROC / Stochastic / VWAP

Resultatet sparas till **CSV** och kan även **returneras som en pandas DataFrame** när du använder funktionen i Python.

## Installera

```bash
python -m venv .venv
source .venv/bin/activate
pip install pandas requests yfinance
```

## Kör via CLI

Högupplöst (så långt Yahoo tillåter), senaste 30 dagar:

```bash
python fetch_swedish_stocks.py --interval 1m --period 30d --output data/swedish_1m_with_indicators.csv
```

Längre historik (lägre upplösning):

```bash
python fetch_swedish_stocks.py --interval 1d --period 5y --output data/swedish_daily_5y_with_indicators.csv
```

## Använd som Python-kod (returnerar DataFrame)

```python
from fetch_swedish_stocks import fetch_and_save_swedish_stocks

df = fetch_and_save_swedish_stocks(
    interval="1m",
    period="30d",
    output="data/swedish_1m_with_indicators.csv",
)

print(df.head())
print(df.columns)
```

## Viktigt om upplösning

- `1m` är högsta gratis-upplösningen i Yahoo Finance.
- Yahoo begränsar normalt hur långt tillbaka man kan hämta vid högupplöst data.
- Om du får tom data, prova t.ex. `--interval 5m` eller kortare `--period`.


## Visualisera en eller flera DataFrames (matplotlib)

Det finns nu en separat fil `visualize_data.py` med funktionen `plot_dataframes(...)`
som kan ta en DataFrame eller flera DataFrames och returnerar en matplotlib-graf.

```python
from fetch_swedish_stocks import fetch_and_save_swedish_stocks
from visualize_data import plot_dataframes

# Hämta två dataset
df_1m = fetch_and_save_swedish_stocks(interval="1m", period="7d", output="data/df_1m.csv")
df_5m = fetch_and_save_swedish_stocks(interval="5m", period="30d", output="data/df_5m.csv")

# Plotta en kolumn från båda
fig, ax = plot_dataframes(
    [df_1m, df_5m],
    x_col="timestamp",
    y_col="close",
    labels=["1m", "5m"],
    title="Close-pris jämförelse"
)

# Visa grafen
fig.show()
```
