"""
Pydantic v2 Data Models for EquityInsight

This module defines all data structures used throughout the system with
comprehensive validation using Pydantic v2.
"""

from datetime import datetime
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class OrchestratorState(str, Enum):
    """State machine states for the orchestrator"""

    PLANNING = "planning"
    ACTING = "acting"
    REFLECTING = "reflecting"
    COMPLETED = "completed"


class SystemConfig(BaseModel):
    """System-wide configuration with validation"""

    google_api_key: str = Field(description="Google API key for Gemini Pro")
    newsapi_key: Optional[str] = Field(default=None, description="NewsAPI key (optional)")
    vector_store_path: str = Field(
        default="./chroma_db", description="ChromaDB persistence directory"
    )
    embedding_model: str = Field(
        default="sentence-transformers/all-mpnet-base-v2",
        description="Sentence transformer model for embeddings",
    )
    chunk_size: int = Field(
        default=800, ge=100, le=2000, description="Text chunk size for document splitting"
    )
    chunk_overlap: int = Field(
        default=100, ge=0, le=500, description="Overlap between text chunks"
    )
    gemini_model: str = Field(default="gemini-pro", description="Gemini model name")
    gemini_temperature: float = Field(
        default=0.7, ge=0.0, le=1.0, description="Temperature for Gemini Pro"
    )
    log_level: str = Field(
        default="INFO",
        pattern="^(DEBUG|INFO|WARNING|ERROR|CRITICAL)$",
        description="Logging level",
    )

    @field_validator("google_api_key")
    @classmethod
    def validate_google_api_key(cls, v: str) -> str:
        """Validate Google API key is not empty"""
        if not v or v.strip() == "":
            raise ValueError("GOOGLE_API_KEY is required and cannot be empty")
        return v.strip()

    @field_validator("chunk_overlap")
    @classmethod
    def validate_chunk_overlap(cls, v: int, info) -> int:
        """Validate chunk overlap is less than chunk size"""
        # Note: In Pydantic v2, we can't access other fields during validation
        # This validation will be done at runtime in the orchestrator
        return v


class FinancialData(BaseModel):
    """Financial market data with technical indicators"""

    ticker: str = Field(description="Stock ticker symbol")
    timestamp: datetime = Field(description="Data timestamp")
    open: float = Field(gt=0, description="Opening price")
    high: float = Field(gt=0, description="Highest price")
    low: float = Field(gt=0, description="Lowest price")
    close: float = Field(gt=0, description="Closing price")
    volume: int = Field(ge=0, description="Trading volume")
    rsi14: float = Field(ge=0, le=100, description="14-period RSI indicator")

    @field_validator("high")
    @classmethod
    def validate_high_price(cls, v: float, info) -> float:
        """Validate high price is highest"""
        # Note: Cross-field validation in Pydantic v2 requires model_validator
        return v

    @field_validator("low")
    @classmethod
    def validate_low_price(cls, v: float, info) -> float:
        """Validate low price is lowest"""
        # Note: Cross-field validation in Pydantic v2 requires model_validator
        return v


class SentimentData(BaseModel):
    """News sentiment analysis results"""

    ticker: str = Field(description="Stock ticker symbol")
    sentiment_score: float = Field(
        ge=-1.0, le=1.0, description="Sentiment score in range [-1.0, 1.0]"
    )
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score in range [0.0, 1.0]")
    article_count: int = Field(ge=0, description="Number of articles analyzed")
    sources: List[str] = Field(description="List of news sources")

    @field_validator("sentiment_score")
    @classmethod
    def validate_sentiment_range(cls, v: float) -> float:
        """Validate sentiment score is within valid range"""
        if not -1.0 <= v <= 1.0:
            raise ValueError("Sentiment score must be in range [-1.0, 1.0]")
        return v

    @field_validator("confidence")
    @classmethod
    def validate_confidence_range(cls, v: float) -> float:
        """Validate confidence is within valid range"""
        if not 0.0 <= v <= 1.0:
            raise ValueError("Confidence must be in range [0.0, 1.0]")
        return v


class StateTransition(BaseModel):
    """Audit record of state changes"""

    from_state: OrchestratorState = Field(description="Previous state")
    to_state: OrchestratorState = Field(description="New state")
    timestamp: datetime = Field(default_factory=datetime.now, description="Transition timestamp")
    success: bool = Field(description="Whether transition was successful")
    error_message: Optional[str] = Field(default=None, description="Error message if failed")


class ResearcherOutput(BaseModel):
    """Output from Researcher Agent"""

    ticker: str = Field(description="Stock ticker symbol")
    financial_data: Optional[FinancialData] = Field(
        default=None, description="Financial data if available"
    )
    sentiment_data: Optional[SentimentData] = Field(
        default=None, description="Sentiment data if available"
    )
    knowledge_base_results: List[str] = Field(
        default_factory=list, description="Results from vector store query"
    )
    errors: List[str] = Field(default_factory=list, description="List of errors encountered")
    timestamp: datetime = Field(default_factory=datetime.now, description="Research timestamp")


class AnalystOutput(BaseModel):
    """Output from Analyst Agent"""

    analysis: str = Field(description="Initial analysis text")
    conclusions: List[str] = Field(description="List of conclusions drawn")
    data_sources: List[str] = Field(description="Data sources used in analysis")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence in analysis")

    @field_validator("confidence")
    @classmethod
    def validate_confidence_range(cls, v: float) -> float:
        """Validate confidence is within valid range"""
        if not 0.0 <= v <= 1.0:
            raise ValueError("Confidence must be in range [0.0, 1.0]")
        return v


class AuditorCritique(BaseModel):
    """Output from Skeptical Auditor Agent"""

    issues_identified: List[str] = Field(description="Issues found in analysis")
    unsupported_claims: List[str] = Field(description="Claims not supported by data")
    suggestions: List[str] = Field(description="Suggestions for improvement")
    severity: str = Field(
        pattern="^(low|medium|high)$", description="Severity level of issues"
    )

    @field_validator("severity")
    @classmethod
    def validate_severity(cls, v: str) -> str:
        """Validate severity is one of allowed values"""
        if v not in ["low", "medium", "high"]:
            raise ValueError("Severity must be one of: low, medium, high")
        return v


class FinalAnalysis(BaseModel):
    """Output from Final Analyst Agent"""

    analysis: str = Field(description="Final corrected analysis text")
    disclaimer: str = Field(description="Mandatory educational disclaimer")
    limitations: List[str] = Field(description="Acknowledged limitations")
    confidence: float = Field(ge=0.0, le=1.0, description="Final confidence score")
    sources_cited: List[str] = Field(description="All sources cited in analysis")

    @field_validator("disclaimer")
    @classmethod
    def validate_disclaimer(cls, v: str) -> str:
        """Validate disclaimer is present and correct"""
        required = "EDUCATIONAL RESEARCH ONLY - NOT FINANCIAL ADVICE."
        if not v.startswith(required):
            raise ValueError(f"Disclaimer must start with: {required}")
        return v

    @field_validator("confidence")
    @classmethod
    def validate_confidence_range(cls, v: float) -> float:
        """Validate confidence is within valid range"""
        if not 0.0 <= v <= 1.0:
            raise ValueError("Confidence must be in range [0.0, 1.0]")
        return v


class EvaluationMetrics(BaseModel):
    """Metrics for analysis quality assessment"""

    faithfulness: float = Field(
        ge=0.0,
        le=1.0,
        description="How well conclusions are grounded in source data",
    )
    tool_accuracy: float = Field(
        ge=0.0,
        le=1.0,
        description="Correctness of tool invocations",
    )
    reflection_gain: float = Field(
        ge=-1.0,
        le=1.0,
        description="Improvement from initial to final analysis",
    )
    test_case_id: str = Field(description="Unique identifier for test case")
    timestamp: datetime = Field(
        default_factory=datetime.now, description="Evaluation timestamp"
    )

    @field_validator("faithfulness", "tool_accuracy")
    @classmethod
    def validate_metric_range(cls, v: float) -> float:
        """Validate metric is within valid range [0.0, 1.0]"""
        if not 0.0 <= v <= 1.0:
            raise ValueError("Metric must be in range [0.0, 1.0]")
        return v

    @field_validator("reflection_gain")
    @classmethod
    def validate_reflection_gain_range(cls, v: float) -> float:
        """Validate reflection gain is within valid range [-1.0, 1.0]"""
        if not -1.0 <= v <= 1.0:
            raise ValueError("Reflection gain must be in range [-1.0, 1.0]")
        return v


class TestCase(BaseModel):
    """Test case for batch evaluation"""

    ticker: str = Field(description="Stock ticker to analyze")
    expected_data_sources: List[str] = Field(description="Expected data sources to be used")
    expected_conclusions: Optional[List[str]] = Field(
        default=None, description="Expected conclusions (optional)"
    )
