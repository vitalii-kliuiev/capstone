"""
Finance Engine Tool for EquityInsight

This module provides financial data retrieval using yfinance with RSI14 calculation.
Implements CrewAI BaseTool for integration with the agent system.
"""

from datetime import datetime
from typing import List, Optional, Type

import yfinance as yf
from pydantic import BaseModel, Field

try:
    from crewai_tools import BaseTool
except ImportError:
    # Fallback for when crewai_tools is not installed yet
    BaseTool = object  # type: ignore

from agent.models import FinancialData


class FinanceEngineInput(BaseModel):
    """Input schema for Finance Engine tool"""

    ticker: str = Field(description="Stock ticker symbol (e.g., AAPL, MSFT, GOOGL)")
    period: str = Field(
        default="1mo",
        description="Time period for data retrieval (e.g., 1d, 5d, 1mo, 3mo, 1y)",
    )


class FinanceEngineError(Exception):
    """Custom exception for Finance Engine errors"""

    pass


class FinanceEngine:
    """
    Finance Engine for retrieving stock data and calculating technical indicators.
    
    This class wraps yfinance API and provides:
    - OHLCV (Open, High, Low, Close, Volume) data retrieval
    - RSI14 (14-period Relative Strength Index) calculation
    - Error handling for invalid tickers and API failures
    """

    def __init__(self) -> None:
        """Initialize Finance Engine"""
        pass

    def get_stock_data(self, ticker: str, period: str = "1mo") -> FinancialData:
        """
        Retrieve financial data for a stock ticker with RSI14 calculation.
        
        Args:
            ticker: Stock ticker symbol (e.g., AAPL)
            period: Time period for data retrieval (default: 1mo)
            
        Returns:
            FinancialData: Structured financial data with OHLCV and RSI14
            
        Raises:
            FinanceEngineError: If ticker is invalid or API is unavailable
        """
        try:
            # Validate ticker format
            if not ticker or not ticker.strip():
                raise FinanceEngineError("Ticker symbol cannot be empty")

            ticker = ticker.strip().upper()

            # Clear yfinance cache to ensure fresh data
            import os
            import shutil
            cache_dir = os.path.expanduser("~/Library/Caches/py-yfinance")
            if os.path.exists(cache_dir):
                shutil.rmtree(cache_dir, ignore_errors=True)
            
            stock = yf.Ticker(ticker)
            hist = stock.history(period=period)

            # Check if data was retrieved
            if hist.empty:
                raise FinanceEngineError(
                    f"No data found for ticker '{ticker}'. "
                    f"Ticker may be invalid or delisted."
                )

            # Get the most recent data point
            latest = hist.iloc[-1]
            timestamp = hist.index[-1].to_pydatetime()

            import logging
            logger = logging.getLogger(__name__)
            logger.info(f"Finance data for {ticker}: date={timestamp}, close={float(latest['Close']):.2f}, rows={len(hist)}")

            # Calculate RSI14
            close_prices = hist["Close"].tolist()
            rsi14 = self.calculate_rsi(close_prices, period=14)

            # Create FinancialData object
            financial_data = FinancialData(
                ticker=ticker,
                timestamp=timestamp,
                open=float(latest["Open"]),
                high=float(latest["High"]),
                low=float(latest["Low"]),
                close=float(latest["Close"]),
                volume=int(latest["Volume"]),
                rsi14=rsi14,
            )

            return financial_data

        except FinanceEngineError:
            # Re-raise our custom errors
            raise
        except Exception as e:
            # Catch all other errors (network issues, API failures, etc.)
            raise FinanceEngineError(
                f"Failed to retrieve data for ticker '{ticker}': {str(e)}"
            ) from e

    def calculate_rsi(self, prices: List[float], period: int = 14) -> float:
        """
        Calculate RSI (Relative Strength Index) using standard formula.
        
        RSI = 100 - (100 / (1 + RS))
        where RS = Average Gain / Average Loss over period
        
        Args:
            prices: List of closing prices
            period: RSI period (default: 14)
            
        Returns:
            float: RSI value between 0 and 100
            
        Raises:
            FinanceEngineError: If insufficient data for calculation
        """
        if len(prices) < period + 1:
            raise FinanceEngineError(
                f"Need at least {period + 1} prices for RSI{period} calculation. "
                f"Got {len(prices)} prices."
            )

        # Calculate price changes (deltas)
        deltas = [prices[i] - prices[i - 1] for i in range(1, len(prices))]

        # Separate gains and losses
        gains = [d if d > 0 else 0 for d in deltas]
        losses = [-d if d < 0 else 0 for d in deltas]

        # Calculate average gain and loss for the first period
        avg_gain = sum(gains[:period]) / period
        avg_loss = sum(losses[:period]) / period

        # Handle edge case where there are no losses
        if avg_loss == 0:
            return 100.0

        # Calculate RS (Relative Strength)
        rs = avg_gain / avg_loss

        # Calculate RSI
        rsi = 100 - (100 / (1 + rs))

        return round(rsi, 2)


class FinanceEngineTool(BaseTool):
    """
    CrewAI Tool wrapper for Finance Engine.
    
    This tool can be used by CrewAI agents to retrieve financial data.
    """

    name: str = "Finance Engine"
    description: str = (
        "Retrieves financial OHLCV data and RSI14 technical indicator for a stock ticker. "
        "Use this tool to get current market data including open, high, low, close prices, "
        "trading volume, and 14-period Relative Strength Index (RSI)."
    )
    args_schema: Type[BaseModel] = FinanceEngineInput

    def __init__(self) -> None:
        """Initialize Finance Engine Tool"""
        super().__init__()
        self.engine = FinanceEngine()

    def _run(self, ticker: str, period: str = "1mo") -> str:
        """
        Execute the Finance Engine tool.
        
        Args:
            ticker: Stock ticker symbol
            period: Time period for data retrieval
            
        Returns:
            str: JSON string of FinancialData or error message
        """
        try:
            data = self.engine.get_stock_data(ticker, period)
            return data.model_dump_json(indent=2)
        except FinanceEngineError as e:
            return f"Error: {str(e)}"
        except Exception as e:
            return f"Unexpected error: {str(e)}"


# Convenience function for direct usage
def get_stock_data(ticker: str, period: str = "1mo") -> FinancialData:
    """
    Convenience function to get stock data directly.
    
    Args:
        ticker: Stock ticker symbol
        period: Time period for data retrieval
        
    Returns:
        FinancialData: Structured financial data
    """
    engine = FinanceEngine()
    return engine.get_stock_data(ticker, period)
