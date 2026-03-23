"""
Sentiment Engine Tool for EquityInsight

This module provides news sentiment analysis using NewsAPI with mock fallback.
Implements CrewAI BaseTool for integration with the agent system.
"""

import os
import statistics
from typing import List, Optional, Tuple, Type

from pydantic import BaseModel, Field

try:
    from newsapi import NewsApiClient
    from newsapi.newsapi_exception import NewsAPIException
except ImportError:
    NewsApiClient = None  # type: ignore
    NewsAPIException = Exception  # type: ignore

try:
    from crewai_tools import BaseTool
except ImportError:
    BaseTool = object  # type: ignore

from agent.models import SentimentData


class SentimentEngineInput(BaseModel):
    """Input schema for Sentiment Engine tool"""

    ticker: str = Field(description="Stock ticker symbol for news sentiment analysis")


class SentimentEngineError(Exception):
    """Custom exception for Sentiment Engine errors"""

    pass


class SentimentEngine:
    """
    Sentiment Engine for retrieving and analyzing news sentiment.
    
    This class wraps NewsAPI and provides:
    - News article retrieval for stock tickers
    - Aggregate sentiment score computation
    - Mock fallback when NewsAPI is unavailable
    - Sentiment normalization to [-1.0, 1.0] range
    """

    def __init__(self, api_key: Optional[str] = None) -> None:
        """
        Initialize Sentiment Engine.
        
        Args:
            api_key: NewsAPI key (optional, will use mock if not provided)
        """
        self.api_key = api_key or os.getenv("NEWSAPI_KEY")
        self.client: Optional[NewsApiClient] = None
        
        # Check if API key is a placeholder or empty
        if self.api_key and self.api_key.startswith("your_"):
            self.api_key = None
        
        # Initialize NewsAPI client if key is available
        if self.api_key and NewsApiClient is not None:
            try:
                self.client = NewsApiClient(api_key=self.api_key)
            except Exception:
                # If initialization fails, fall back to mock
                self.client = None

    def get_sentiment(self, ticker: str) -> SentimentData:
        """
        Retrieve news sentiment for a stock ticker.
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            SentimentData: Sentiment analysis results
        """
        # Validate ticker
        if not ticker or not ticker.strip():
            raise SentimentEngineError("Ticker symbol cannot be empty")
        
        ticker = ticker.strip().upper()
        
        # Try to get real sentiment from NewsAPI
        if self.client is not None:
            try:
                return self._get_real_sentiment(ticker)
            except (NewsAPIException, Exception) as e:
                # If NewsAPI fails, fall back to mock
                print(f"NewsAPI unavailable ({str(e)}), using mock fallback")
                return self._get_mock_sentiment(ticker)
        else:
            # No API key or client initialization failed, use mock
            return self._get_mock_sentiment(ticker)

    def _get_real_sentiment(self, ticker: str) -> SentimentData:
        """
        Get real sentiment from NewsAPI.
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            SentimentData: Real sentiment analysis results
        """
        if self.client is None:
            raise SentimentEngineError("NewsAPI client not initialized")
        
        # Search for news articles about the ticker
        # Use company name or ticker symbol as query
        query = ticker
        
        try:
            # Get articles from the last 7 days
            response = self.client.get_everything(
                q=query,
                language='en',
                sort_by='publishedAt',
                page_size=20  # Get up to 20 articles
            )
            
            articles = response.get('articles', [])
            
            # If no articles found, return neutral sentiment
            if not articles:
                return SentimentData(
                    ticker=ticker,
                    sentiment_score=0.0,
                    confidence=0.0,
                    article_count=0,
                    sources=["NewsAPI: No articles found"]
                )
            
            # Compute aggregate sentiment
            sentiment_score, confidence = self._compute_aggregate_sentiment(articles)
            
            # Extract unique sources
            sources = list(set([article.get('source', {}).get('name', 'Unknown') 
                              for article in articles[:5]]))  # Top 5 sources
            
            return SentimentData(
                ticker=ticker,
                sentiment_score=sentiment_score,
                confidence=confidence,
                article_count=len(articles),
                sources=sources
            )
            
        except NewsAPIException as e:
            raise SentimentEngineError(f"NewsAPI error: {str(e)}") from e

    def _compute_aggregate_sentiment(self, articles: List[dict]) -> Tuple[float, float]:
        """
        Compute aggregate sentiment score and confidence from articles.
        
        This is a simplified sentiment analysis based on article titles and descriptions.
        In a production system, you would use a proper sentiment analysis model.
        
        Args:
            articles: List of article dictionaries from NewsAPI
            
        Returns:
            Tuple of (sentiment_score, confidence) where:
            - sentiment_score is in range [-1.0, 1.0]
            - confidence is in range [0.0, 1.0]
        """
        if not articles:
            return 0.0, 0.0
        
        # Simple keyword-based sentiment analysis
        # In production, use a proper NLP model like VADER, TextBlob, or transformer-based models
        positive_keywords = [
            'gain', 'profit', 'growth', 'surge', 'rally', 'bullish', 'positive',
            'strong', 'beat', 'exceed', 'record', 'high', 'rise', 'up', 'success'
        ]
        negative_keywords = [
            'loss', 'decline', 'fall', 'drop', 'bearish', 'negative', 'weak',
            'miss', 'below', 'low', 'down', 'fail', 'concern', 'risk', 'warning'
        ]
        
        scores = []
        for article in articles:
            # Combine title and description for analysis
            text = ((article.get('title') or '') + ' ' + (article.get('description') or '')).lower()
            
            # Count positive and negative keywords
            pos_count = sum(1 for keyword in positive_keywords if keyword in text)
            neg_count = sum(1 for keyword in negative_keywords if keyword in text)
            
            # Calculate article sentiment
            if pos_count + neg_count == 0:
                article_sentiment = 0.0  # Neutral
            else:
                article_sentiment = (pos_count - neg_count) / (pos_count + neg_count)
            
            scores.append(article_sentiment)
        
        # Calculate aggregate sentiment (average)
        avg_sentiment = sum(scores) / len(scores)
        
        # Calculate confidence based on:
        # 1. Number of articles (more articles = higher confidence)
        # 2. Consistency of sentiment (low variance = higher confidence)
        article_count_factor = min(len(articles) / 10.0, 1.0)  # Max at 10+ articles
        
        if len(scores) > 1:
            variance = statistics.variance(scores)
            consistency_factor = max(0.0, 1.0 - variance)  # Lower variance = higher consistency
        else:
            consistency_factor = 0.5  # Medium confidence for single article
        
        confidence = (article_count_factor + consistency_factor) / 2.0
        
        # Ensure values are in valid ranges
        sentiment_score = max(-1.0, min(1.0, avg_sentiment))
        confidence = max(0.0, min(1.0, confidence))
        
        return round(sentiment_score, 3), round(confidence, 3)

    def _get_mock_sentiment(self, ticker: str) -> SentimentData:
        """
        Provide neutral mock sentiment when NewsAPI is unavailable.
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            SentimentData: Mock sentiment data with clear indication
        """
        return SentimentData(
            ticker=ticker,
            sentiment_score=0.0,
            confidence=0.0,
            article_count=0,
            sources=["MOCK_FALLBACK: NewsAPI unavailable"]
        )


class SentimentEngineTool(BaseTool):
    """
    CrewAI Tool wrapper for Sentiment Engine.
    
    This tool can be used by CrewAI agents to retrieve news sentiment.
    """

    name: str = "Sentiment Engine"
    description: str = (
        "Retrieves news sentiment analysis for a stock ticker. "
        "Analyzes recent news articles and provides an aggregate sentiment score "
        "in the range [-1.0, 1.0] where negative values indicate bearish sentiment, "
        "positive values indicate bullish sentiment, and 0.0 is neutral. "
        "Also provides confidence score and article count."
    )
    args_schema: Type[BaseModel] = SentimentEngineInput

    def __init__(self, api_key: Optional[str] = None) -> None:
        """Initialize Sentiment Engine Tool"""
        super().__init__()
        self.engine = SentimentEngine(api_key=api_key)

    def _run(self, ticker: str) -> str:
        """
        Execute the Sentiment Engine tool.
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            str: JSON string of SentimentData or error message
        """
        try:
            data = self.engine.get_sentiment(ticker)
            return data.model_dump_json(indent=2)
        except SentimentEngineError as e:
            return f"Error: {str(e)}"
        except Exception as e:
            return f"Unexpected error: {str(e)}"


# Convenience function for direct usage
def get_sentiment(ticker: str, api_key: Optional[str] = None) -> SentimentData:
    """
    Convenience function to get sentiment data directly.
    
    Args:
        ticker: Stock ticker symbol
        api_key: NewsAPI key (optional)
        
    Returns:
        SentimentData: Sentiment analysis results
    """
    engine = SentimentEngine(api_key=api_key)
    return engine.get_sentiment(ticker)
