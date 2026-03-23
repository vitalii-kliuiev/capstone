import yfinance as yf
from datetime import datetime

ticker = "AAPL"
stock = yf.Ticker(ticker)
hist = stock.history(period="1d")

print(f"Data retrieved at: {datetime.now()}")
print(f"\nLatest data for {ticker}:")
print(hist.tail())
print(f"\nMost recent close: ${hist['Close'].iloc[-1]:.2f}")
print(f"Timestamp: {hist.index[-1]}")
