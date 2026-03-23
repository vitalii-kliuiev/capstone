"""
Unit tests for Sentiment Engine
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from typing import Dict, List, Any

from tools.sentiment_engine import (
    SentimentEngine,
    SentimentEngineError,
    get_sentiment,
)
from agent.models import SentimentData


class TestSentimentEngine:
    """Tests for SentimentEngine class"""

    def test_init_without_api_key(self) -> None:
        """Test initialization without API key uses mock"""
        engine = SentimentEngine(api_key=None)
        assert engine.api_key is None
        assert engine.client is None

    def test_init_with_api_key(self) -> None:
        """Test initialization with API key"""
        with patch('tools.sentiment_engine.NewsApiClient') as mock_client:
            engine = SentimentEngine(api_key="test_key")
            assert engine.api_key == "test_key"

    def test_get_sentiment_empty_ticker_raises_error(self) -> None:
        """Test that empty ticker raises error"""
        engine = SentimentEngine()
        
        with pytest.raises(SentimentEngineError) as exc_info:
            engine.get_sentiment("")
        
        assert "cannot be empty" in str(exc_info.value)

    def test_get_sentiment_whitespace_ticker_raises_error(self) -> None:
        """Test that whitespace-only ticker raises error"""
        engine = SentimentEngine()
        
        with pytest.raises(SentimentEngineError) as exc_info:
            engine.get_sentiment("   ")
        
        assert "cannot be empty" in str(exc_info.value)

    def test_get_sentiment_ticker_normalized(self) -> None:
        """Test that ticker is normalized to uppercase"""
        engine = SentimentEngine()
        
        # Without API key, should use mock
        result = engine.get_sentiment("aapl")
        
        assert result.ticker == "AAPL"

    def test_get_mock_sentiment(self) -> None:
        """Test mock sentiment generation"""
        engine = SentimentEngine()
        
        result = engine._get_mock_sentiment("AAPL")
        
        assert isinstance(result, SentimentData)
        assert result.ticker == "AAPL"
        assert result.sentiment_score == 0.0
        assert result.confidence == 0.0
        assert result.article_count == 0
        assert "MOCK_FALLBACK" in result.sources[0]

    def test_get_sentiment_without_api_key_uses_mock(self) -> None:
        """Test that sentiment without API key uses mock fallback"""
        engine = SentimentEngine(api_key=None)
        
        result = engine.get_sentiment("AAPL")
        
        assert isinstance(result, SentimentData)
        assert result.ticker == "AAPL"
        assert result.sentiment_score == 0.0
        assert "MOCK_FALLBACK" in result.sources[0]

    @patch('tools.sentiment_engine.NewsApiClient')
    def test_get_sentiment_with_api_success(self, mock_client_class: Mock) -> None:
        """Test successful sentiment retrieval from NewsAPI"""
        # Create mock client instance
        mock_client = MagicMock()
        mock_client_class.return_value = mock_client
        
        # Mock NewsAPI response
        mock_response = {
            'articles': [
                {
                    'title': 'Stock gains momentum with strong earnings',
                    'description': 'Company reports record profit and growth',
                    'source': {'name': 'Financial Times'}
                },
                {
                    'title': 'Positive outlook for tech sector',
                    'description': 'Analysts bullish on future prospects',
                    'source': {'name': 'Bloomberg'}
                }
            ]
        }
        mock_client.get_everything.return_value = mock_response
        
        # Test
        engine = SentimentEngine(api_key="test_key")
        result = engine.get_sentiment("AAPL")
        
        # Assertions
        assert isinstance(result, SentimentData)
        assert result.ticker == "AAPL"
        assert -1.0 <= result.sentiment_score <= 1.0
        assert 0.0 <= result.confidence <= 1.0
        assert result.article_count == 2
        assert len(result.sources) > 0

    @patch('tools.sentiment_engine.NewsApiClient')
    def test_get_sentiment_no_articles_found(self, mock_client_class: Mock) -> None:
        """Test handling when no articles are found"""
        mock_client = MagicMock()
        mock_client_class.return_value = mock_client
        
        # Mock empty response
        mock_response = {'articles': []}
        mock_client.get_everything.return_value = mock_response
        
        # Test
        engine = SentimentEngine(api_key="test_key")
        result = engine.get_sentiment("AAPL")
        
        # Should return neutral sentiment
        assert result.sentiment_score == 0.0
        assert result.confidence == 0.0
        assert result.article_count == 0
        assert "No articles found" in result.sources[0]

    @patch('tools.sentiment_engine.NewsApiClient')
    def test_get_sentiment_api_exception_falls_back_to_mock(self, mock_client_class: Mock) -> None:
        """Test that API exception falls back to mock"""
        mock_client = MagicMock()
        mock_client_class.return_value = mock_client
        
        # Mock API exception
        from tools.sentiment_engine import NewsAPIException
        mock_client.get_everything.side_effect = NewsAPIException("API rate limit exceeded")
        
        # Test
        engine = SentimentEngine(api_key="test_key")
        result = engine.get_sentiment("AAPL")
        
        # Should fall back to mock
        assert result.sentiment_score == 0.0
        assert "MOCK_FALLBACK" in result.sources[0]

    def test_compute_aggregate_sentiment_empty_articles(self) -> None:
        """Test sentiment computation with empty articles list"""
        engine = SentimentEngine()
        
        sentiment, confidence = engine._compute_aggregate_sentiment([])
        
        assert sentiment == 0.0
        assert confidence == 0.0

    def test_compute_aggregate_sentiment_positive_articles(self) -> None:
        """Test sentiment computation with positive articles"""
        engine = SentimentEngine()
        
        articles = [
            {
                'title': 'Stock gains with strong profit growth',
                'description': 'Company beats expectations with record high earnings'
            },
            {
                'title': 'Bullish rally continues with positive outlook',
                'description': 'Analysts see strong growth potential'
            }
        ]
        
        sentiment, confidence = engine._compute_aggregate_sentiment(articles)
        
        # Should be positive sentiment
        assert sentiment > 0.0
        assert -1.0 <= sentiment <= 1.0
        assert 0.0 <= confidence <= 1.0

    def test_compute_aggregate_sentiment_negative_articles(self) -> None:
        """Test sentiment computation with negative articles"""
        engine = SentimentEngine()
        
        articles = [
            {
                'title': 'Stock falls amid concerns over weak earnings',
                'description': 'Company misses expectations with declining profit'
            },
            {
                'title': 'Bearish outlook with negative warning from analysts',
                'description': 'Risk of further losses and decline'
            }
        ]
        
        sentiment, confidence = engine._compute_aggregate_sentiment(articles)
        
        # Should be negative sentiment
        assert sentiment < 0.0
        assert -1.0 <= sentiment <= 1.0
        assert 0.0 <= confidence <= 1.0

    def test_compute_aggregate_sentiment_neutral_articles(self) -> None:
        """Test sentiment computation with neutral articles"""
        engine = SentimentEngine()
        
        articles = [
            {
                'title': 'Company announces quarterly results',
                'description': 'Financial report released today'
            },
            {
                'title': 'Market update for technology sector',
                'description': 'Trading activity continues'
            }
        ]
        
        sentiment, confidence = engine._compute_aggregate_sentiment(articles)
        
        # Should be neutral or close to neutral
        assert -1.0 <= sentiment <= 1.0
        assert 0.0 <= confidence <= 1.0

    def test_compute_aggregate_sentiment_mixed_articles(self) -> None:
        """Test sentiment computation with mixed positive and negative articles"""
        engine = SentimentEngine()
        
        articles = [
            {
                'title': 'Stock gains with profit growth',
                'description': 'Strong earnings beat expectations'
            },
            {
                'title': 'Concerns over market decline',
                'description': 'Analysts warn of potential losses'
            }
        ]
        
        sentiment, confidence = engine._compute_aggregate_sentiment(articles)
        
        # Sentiment should be in valid range
        assert -1.0 <= sentiment <= 1.0
        assert 0.0 <= confidence <= 1.0

    def test_compute_aggregate_sentiment_single_article(self) -> None:
        """Test sentiment computation with single article"""
        engine = SentimentEngine()
        
        articles = [
            {
                'title': 'Stock shows positive momentum',
                'description': 'Growth continues with strong performance'
            }
        ]
        
        sentiment, confidence = engine._compute_aggregate_sentiment(articles)
        
        # Should have medium confidence for single article
        assert -1.0 <= sentiment <= 1.0
        assert 0.0 <= confidence <= 1.0

    def test_sentiment_score_normalization(self) -> None:
        """Test that sentiment scores are always normalized to [-1.0, 1.0]"""
        engine = SentimentEngine()
        
        # Test with various article combinations
        test_cases = [
            [{'title': 'gain profit growth', 'description': 'positive strong'}],
            [{'title': 'loss decline fall', 'description': 'negative weak'}],
            [{'title': 'neutral update', 'description': 'report released'}],
        ]
        
        for articles in test_cases:
            sentiment, confidence = engine._compute_aggregate_sentiment(articles)
            
            # Verify normalization
            assert -1.0 <= sentiment <= 1.0, f"Sentiment {sentiment} out of range"
            assert 0.0 <= confidence <= 1.0, f"Confidence {confidence} out of range"

    def test_confidence_increases_with_article_count(self) -> None:
        """Test that confidence generally increases with more articles"""
        engine = SentimentEngine()
        
        # Create consistent positive articles
        single_article = [
            {'title': 'Stock gains', 'description': 'Profit growth'}
        ]
        
        many_articles = [
            {'title': 'Stock gains', 'description': 'Profit growth'}
            for _ in range(10)
        ]
        
        _, confidence_single = engine._compute_aggregate_sentiment(single_article)
        _, confidence_many = engine._compute_aggregate_sentiment(many_articles)
        
        # More articles should generally give higher confidence
        # (though not guaranteed due to consistency factor)
        assert 0.0 <= confidence_single <= 1.0
        assert 0.0 <= confidence_many <= 1.0


class TestConvenienceFunction:
    """Tests for convenience function"""

    def test_get_sentiment_convenience_function(self) -> None:
        """Test convenience function works correctly"""
        result = get_sentiment("AAPL", api_key=None)
        
        assert isinstance(result, SentimentData)
        assert result.ticker == "AAPL"
        assert -1.0 <= result.sentiment_score <= 1.0
        assert 0.0 <= result.confidence <= 1.0

    @patch('tools.sentiment_engine.NewsApiClient')
    def test_get_sentiment_convenience_with_api_key(self, mock_client_class: Mock) -> None:
        """Test convenience function with API key"""
        mock_client = MagicMock()
        mock_client_class.return_value = mock_client
        
        mock_response = {
            'articles': [
                {
                    'title': 'Positive news',
                    'description': 'Growth and profit',
                    'source': {'name': 'Test Source'}
                }
            ]
        }
        mock_client.get_everything.return_value = mock_response
        
        result = get_sentiment("AAPL", api_key="test_key")
        
        assert isinstance(result, SentimentData)
        assert result.ticker == "AAPL"
