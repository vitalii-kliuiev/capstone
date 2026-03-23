"""
Unit tests for Finance Engine
"""

import pytest
from datetime import datetime
from unittest.mock import Mock, patch
import pandas as pd

from tools.finance_engine import (
    FinanceEngine,
    FinanceEngineError,
    get_stock_data,
)
from agent.models import FinancialData


class TestFinanceEngine:
    """Tests for FinanceEngine class"""

    def test_calculate_rsi_with_known_values(self) -> None:
        """Test RSI calculation with known values"""
        engine = FinanceEngine()
        
        # Simple test case: prices going up consistently
        # Gains: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
        # Losses: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        # Avg Gain = 1, Avg Loss = 0 → RSI = 100
        prices = [100 + i for i in range(15)]  # 100, 101, 102, ..., 114
        rsi = engine.calculate_rsi(prices, period=14)
        assert rsi == 100.0

    def test_calculate_rsi_with_declining_prices(self) -> None:
        """Test RSI calculation with declining prices"""
        engine = FinanceEngine()
        
        # Prices going down consistently → RSI should be 0
        prices = [100 - i for i in range(15)]  # 100, 99, 98, ..., 86
        rsi = engine.calculate_rsi(prices, period=14)
        assert rsi == 0.0

    def test_calculate_rsi_with_mixed_prices(self) -> None:
        """Test RSI calculation with mixed price movements"""
        engine = FinanceEngine()
        
        # Mixed movements
        prices = [100, 102, 101, 103, 102, 104, 103, 105, 104, 106, 105, 107, 106, 108, 107]
        rsi = engine.calculate_rsi(prices, period=14)
        
        # RSI should be between 0 and 100
        assert 0 <= rsi <= 100

    def test_calculate_rsi_insufficient_data_raises_error(self) -> None:
        """Test RSI calculation with insufficient data raises error"""
        engine = FinanceEngine()
        
        # Only 10 prices, need at least 15 for RSI14
        prices = [100 + i for i in range(10)]
        
        with pytest.raises(FinanceEngineError) as exc_info:
            engine.calculate_rsi(prices, period=14)
        
        assert "Need at least 15 prices" in str(exc_info.value)

    def test_calculate_rsi_custom_period(self) -> None:
        """Test RSI calculation with custom period"""
        engine = FinanceEngine()
        
        # Test with period=5 (need at least 6 prices)
        prices = [100, 102, 101, 103, 102, 104]
        rsi = engine.calculate_rsi(prices, period=5)
        
        assert 0 <= rsi <= 100

    @patch('tools.finance_engine.yf.Ticker')
    def test_get_stock_data_success(self, mock_ticker: Mock) -> None:
        """Test successful stock data retrieval"""
        engine = FinanceEngine()
        
        # Create mock historical data
        dates = pd.date_range(start='2024-01-01', periods=30, freq='D')
        mock_hist = pd.DataFrame({
            'Open': [150.0 + i for i in range(30)],
            'High': [155.0 + i for i in range(30)],
            'Low': [149.0 + i for i in range(30)],
            'Close': [154.0 + i for i in range(30)],
            'Volume': [1000000 + i * 10000 for i in range(30)],
        }, index=dates)
        
        # Configure mock
        mock_ticker_instance = Mock()
        mock_ticker_instance.history.return_value = mock_hist
        mock_ticker.return_value = mock_ticker_instance
        
        # Test
        result = engine.get_stock_data("AAPL", period="1mo")
        
        # Assertions
        assert isinstance(result, FinancialData)
        assert result.ticker == "AAPL"
        assert result.open > 0
        assert result.high > 0
        assert result.low > 0
        assert result.close > 0
        assert result.volume > 0
        assert 0 <= result.rsi14 <= 100

    @patch('tools.finance_engine.yf.Ticker')
    def test_get_stock_data_empty_response(self, mock_ticker: Mock) -> None:
        """Test handling of empty response from yfinance"""
        engine = FinanceEngine()
        
        # Configure mock to return empty DataFrame
        mock_ticker_instance = Mock()
        mock_ticker_instance.history.return_value = pd.DataFrame()
        mock_ticker.return_value = mock_ticker_instance
        
        # Test
        with pytest.raises(FinanceEngineError) as exc_info:
            engine.get_stock_data("INVALID", period="1mo")
        
        assert "No data found" in str(exc_info.value)
        assert "INVALID" in str(exc_info.value)

    def test_get_stock_data_empty_ticker_raises_error(self) -> None:
        """Test that empty ticker raises error"""
        engine = FinanceEngine()
        
        with pytest.raises(FinanceEngineError) as exc_info:
            engine.get_stock_data("", period="1mo")
        
        assert "cannot be empty" in str(exc_info.value)

    def test_get_stock_data_whitespace_ticker_raises_error(self) -> None:
        """Test that whitespace-only ticker raises error"""
        engine = FinanceEngine()
        
        with pytest.raises(FinanceEngineError) as exc_info:
            engine.get_stock_data("   ", period="1mo")
        
        assert "cannot be empty" in str(exc_info.value)

    @patch('tools.finance_engine.yf.Ticker')
    def test_get_stock_data_ticker_normalized(self, mock_ticker: Mock) -> None:
        """Test that ticker is normalized to uppercase"""
        engine = FinanceEngine()
        
        # Create mock historical data
        dates = pd.date_range(start='2024-01-01', periods=30, freq='D')
        mock_hist = pd.DataFrame({
            'Open': [150.0 + i for i in range(30)],
            'High': [155.0 + i for i in range(30)],
            'Low': [149.0 + i for i in range(30)],
            'Close': [154.0 + i for i in range(30)],
            'Volume': [1000000 + i * 10000 for i in range(30)],
        }, index=dates)
        
        mock_ticker_instance = Mock()
        mock_ticker_instance.history.return_value = mock_hist
        mock_ticker.return_value = mock_ticker_instance
        
        # Test with lowercase ticker
        result = engine.get_stock_data("aapl", period="1mo")
        
        # Ticker should be normalized to uppercase
        assert result.ticker == "AAPL"

    @patch('tools.finance_engine.yf.Ticker')
    def test_get_stock_data_api_exception(self, mock_ticker: Mock) -> None:
        """Test handling of API exceptions"""
        engine = FinanceEngine()
        
        # Configure mock to raise exception
        mock_ticker.side_effect = Exception("Network error")
        
        # Test
        with pytest.raises(FinanceEngineError) as exc_info:
            engine.get_stock_data("AAPL", period="1mo")
        
        assert "Failed to retrieve data" in str(exc_info.value)
        assert "Network error" in str(exc_info.value)

    @patch('tools.finance_engine.yf.Ticker')
    def test_get_stock_data_validates_financial_data(self, mock_ticker: Mock) -> None:
        """Test that returned data passes FinancialData validation"""
        engine = FinanceEngine()
        
        # Create mock historical data with valid values
        dates = pd.date_range(start='2024-01-01', periods=30, freq='D')
        mock_hist = pd.DataFrame({
            'Open': [150.0 + i for i in range(30)],
            'High': [155.0 + i for i in range(30)],
            'Low': [149.0 + i for i in range(30)],
            'Close': [154.0 + i for i in range(30)],
            'Volume': [1000000 + i * 10000 for i in range(30)],
        }, index=dates)
        
        mock_ticker_instance = Mock()
        mock_ticker_instance.history.return_value = mock_hist
        mock_ticker.return_value = mock_ticker_instance
        
        # Test - should not raise validation errors
        result = engine.get_stock_data("AAPL", period="1mo")
        
        # All prices should be positive
        assert result.open > 0
        assert result.high > 0
        assert result.low > 0
        assert result.close > 0
        assert result.volume >= 0
        assert 0 <= result.rsi14 <= 100


class TestConvenienceFunction:
    """Tests for convenience function"""

    @patch('tools.finance_engine.yf.Ticker')
    def test_get_stock_data_convenience_function(self, mock_ticker: Mock) -> None:
        """Test convenience function works correctly"""
        # Create mock historical data
        dates = pd.date_range(start='2024-01-01', periods=30, freq='D')
        mock_hist = pd.DataFrame({
            'Open': [150.0 + i for i in range(30)],
            'High': [155.0 + i for i in range(30)],
            'Low': [149.0 + i for i in range(30)],
            'Close': [154.0 + i for i in range(30)],
            'Volume': [1000000 + i * 10000 for i in range(30)],
        }, index=dates)
        
        mock_ticker_instance = Mock()
        mock_ticker_instance.history.return_value = mock_hist
        mock_ticker.return_value = mock_ticker_instance
        
        # Test convenience function
        result = get_stock_data("AAPL", period="1mo")
        
        assert isinstance(result, FinancialData)
        assert result.ticker == "AAPL"
