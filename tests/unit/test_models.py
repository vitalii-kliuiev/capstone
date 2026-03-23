"""
Unit tests for Pydantic v2 data models
"""

import pytest
from datetime import datetime
from pydantic import ValidationError

from agent.models import (
    SystemConfig,
    FinancialData,
    SentimentData,
    StateTransition,
    OrchestratorState,
    ResearcherOutput,
    AnalystOutput,
    AuditorCritique,
    FinalAnalysis,
    EvaluationMetrics,
    TestCase,
)


class TestSystemConfig:
    """Tests for SystemConfig model"""

    def test_valid_config(self) -> None:
        """Test creating valid system configuration"""
        config = SystemConfig(google_api_key="test_key_123")
        assert config.google_api_key == "test_key_123"
        assert config.vector_store_path == "./chroma_db"
        assert config.chunk_size == 800
        assert config.chunk_overlap == 100

    def test_empty_google_api_key_raises_error(self) -> None:
        """Test that empty Google API key raises validation error"""
        with pytest.raises(ValidationError) as exc_info:
            SystemConfig(google_api_key="")
        assert "GOOGLE_API_KEY is required" in str(exc_info.value)

    def test_whitespace_google_api_key_raises_error(self) -> None:
        """Test that whitespace-only Google API key raises validation error"""
        with pytest.raises(ValidationError) as exc_info:
            SystemConfig(google_api_key="   ")
        assert "GOOGLE_API_KEY is required" in str(exc_info.value)

    def test_custom_chunk_size(self) -> None:
        """Test custom chunk size within valid range"""
        config = SystemConfig(google_api_key="test_key", chunk_size=1000)
        assert config.chunk_size == 1000

    def test_invalid_chunk_size_too_small(self) -> None:
        """Test chunk size below minimum raises error"""
        with pytest.raises(ValidationError):
            SystemConfig(google_api_key="test_key", chunk_size=50)

    def test_invalid_chunk_size_too_large(self) -> None:
        """Test chunk size above maximum raises error"""
        with pytest.raises(ValidationError):
            SystemConfig(google_api_key="test_key", chunk_size=3000)

    def test_invalid_temperature(self) -> None:
        """Test invalid temperature raises error"""
        with pytest.raises(ValidationError):
            SystemConfig(google_api_key="test_key", gemini_temperature=1.5)

    def test_invalid_log_level(self) -> None:
        """Test invalid log level raises error"""
        with pytest.raises(ValidationError):
            SystemConfig(google_api_key="test_key", log_level="INVALID")


class TestFinancialData:
    """Tests for FinancialData model"""

    def test_valid_financial_data(self) -> None:
        """Test creating valid financial data"""
        data = FinancialData(
            ticker="AAPL",
            timestamp=datetime.now(),
            open=150.0,
            high=155.0,
            low=149.0,
            close=154.0,
            volume=1000000,
            rsi14=65.5,
        )
        assert data.ticker == "AAPL"
        assert data.rsi14 == 65.5

    def test_negative_price_raises_error(self) -> None:
        """Test negative price raises validation error"""
        with pytest.raises(ValidationError):
            FinancialData(
                ticker="AAPL",
                timestamp=datetime.now(),
                open=-150.0,
                high=155.0,
                low=149.0,
                close=154.0,
                volume=1000000,
                rsi14=65.5,
            )

    def test_negative_volume_raises_error(self) -> None:
        """Test negative volume raises validation error"""
        with pytest.raises(ValidationError):
            FinancialData(
                ticker="AAPL",
                timestamp=datetime.now(),
                open=150.0,
                high=155.0,
                low=149.0,
                close=154.0,
                volume=-1000,
                rsi14=65.5,
            )

    def test_rsi_out_of_range_raises_error(self) -> None:
        """Test RSI outside [0, 100] raises validation error"""
        with pytest.raises(ValidationError):
            FinancialData(
                ticker="AAPL",
                timestamp=datetime.now(),
                open=150.0,
                high=155.0,
                low=149.0,
                close=154.0,
                volume=1000000,
                rsi14=150.0,
            )


class TestSentimentData:
    """Tests for SentimentData model"""

    def test_valid_sentiment_data(self) -> None:
        """Test creating valid sentiment data"""
        data = SentimentData(
            ticker="AAPL",
            sentiment_score=0.5,
            confidence=0.8,
            article_count=10,
            sources=["NewsAPI", "Reuters"],
        )
        assert data.sentiment_score == 0.5
        assert data.confidence == 0.8

    def test_sentiment_score_out_of_range_raises_error(self) -> None:
        """Test sentiment score outside [-1.0, 1.0] raises error"""
        with pytest.raises(ValidationError):
            SentimentData(
                ticker="AAPL",
                sentiment_score=1.5,
                confidence=0.8,
                article_count=10,
                sources=["NewsAPI"],
            )

    def test_negative_sentiment_score_valid(self) -> None:
        """Test negative sentiment score is valid"""
        data = SentimentData(
            ticker="AAPL",
            sentiment_score=-0.7,
            confidence=0.8,
            article_count=10,
            sources=["NewsAPI"],
        )
        assert data.sentiment_score == -0.7

    def test_confidence_out_of_range_raises_error(self) -> None:
        """Test confidence outside [0.0, 1.0] raises error"""
        with pytest.raises(ValidationError):
            SentimentData(
                ticker="AAPL",
                sentiment_score=0.5,
                confidence=1.5,
                article_count=10,
                sources=["NewsAPI"],
            )


class TestStateTransition:
    """Tests for StateTransition model"""

    def test_valid_state_transition(self) -> None:
        """Test creating valid state transition"""
        transition = StateTransition(
            from_state=OrchestratorState.PLANNING,
            to_state=OrchestratorState.ACTING,
            success=True,
        )
        assert transition.from_state == OrchestratorState.PLANNING
        assert transition.to_state == OrchestratorState.ACTING
        assert transition.success is True
        assert transition.timestamp is not None

    def test_failed_transition_with_error_message(self) -> None:
        """Test failed transition with error message"""
        transition = StateTransition(
            from_state=OrchestratorState.ACTING,
            to_state=OrchestratorState.REFLECTING,
            success=False,
            error_message="Tool failure",
        )
        assert transition.success is False
        assert transition.error_message == "Tool failure"


class TestResearcherOutput:
    """Tests for ResearcherOutput model"""

    def test_valid_researcher_output(self) -> None:
        """Test creating valid researcher output"""
        output = ResearcherOutput(
            ticker="AAPL",
            financial_data=None,
            sentiment_data=None,
            knowledge_base_results=["Result 1", "Result 2"],
            errors=["API timeout"],
        )
        assert output.ticker == "AAPL"
        assert len(output.knowledge_base_results) == 2
        assert len(output.errors) == 1

    def test_researcher_output_with_all_data(self) -> None:
        """Test researcher output with complete data"""
        financial = FinancialData(
            ticker="AAPL",
            timestamp=datetime.now(),
            open=150.0,
            high=155.0,
            low=149.0,
            close=154.0,
            volume=1000000,
            rsi14=65.5,
        )
        sentiment = SentimentData(
            ticker="AAPL",
            sentiment_score=0.5,
            confidence=0.8,
            article_count=10,
            sources=["NewsAPI"],
        )
        output = ResearcherOutput(
            ticker="AAPL",
            financial_data=financial,
            sentiment_data=sentiment,
            knowledge_base_results=["Result 1"],
        )
        assert output.financial_data is not None
        assert output.sentiment_data is not None


class TestAnalystOutput:
    """Tests for AnalystOutput model"""

    def test_valid_analyst_output(self) -> None:
        """Test creating valid analyst output"""
        output = AnalystOutput(
            analysis="Stock shows positive momentum",
            conclusions=["Bullish trend", "Strong volume"],
            data_sources=["yfinance", "NewsAPI"],
            confidence=0.75,
        )
        assert output.confidence == 0.75
        assert len(output.conclusions) == 2

    def test_invalid_confidence_raises_error(self) -> None:
        """Test invalid confidence raises error"""
        with pytest.raises(ValidationError):
            AnalystOutput(
                analysis="Analysis text",
                conclusions=["Conclusion"],
                data_sources=["Source"],
                confidence=1.5,
            )


class TestAuditorCritique:
    """Tests for AuditorCritique model"""

    def test_valid_auditor_critique(self) -> None:
        """Test creating valid auditor critique"""
        critique = AuditorCritique(
            issues_identified=["Unsupported claim about growth"],
            unsupported_claims=["Revenue will double"],
            suggestions=["Add data to support claim"],
            severity="medium",
        )
        assert critique.severity == "medium"
        assert len(critique.issues_identified) == 1

    def test_invalid_severity_raises_error(self) -> None:
        """Test invalid severity raises error"""
        with pytest.raises(ValidationError):
            AuditorCritique(
                issues_identified=["Issue"],
                unsupported_claims=["Claim"],
                suggestions=["Suggestion"],
                severity="critical",
            )


class TestFinalAnalysis:
    """Tests for FinalAnalysis model"""

    def test_valid_final_analysis(self) -> None:
        """Test creating valid final analysis"""
        analysis = FinalAnalysis(
            analysis="Corrected analysis text",
            disclaimer="EDUCATIONAL RESEARCH ONLY - NOT FINANCIAL ADVICE. This is a test.",
            limitations=["Limited historical data"],
            confidence=0.8,
            sources_cited=["yfinance", "NewsAPI"],
        )
        assert analysis.confidence == 0.8
        assert "EDUCATIONAL RESEARCH ONLY" in analysis.disclaimer

    def test_missing_disclaimer_raises_error(self) -> None:
        """Test missing disclaimer raises error"""
        with pytest.raises(ValidationError) as exc_info:
            FinalAnalysis(
                analysis="Analysis text",
                disclaimer="This is not the right disclaimer",
                limitations=["Limitation"],
                confidence=0.8,
                sources_cited=["Source"],
            )
        assert "Disclaimer must start with" in str(exc_info.value)

    def test_invalid_confidence_raises_error(self) -> None:
        """Test invalid confidence raises error"""
        with pytest.raises(ValidationError):
            FinalAnalysis(
                analysis="Analysis text",
                disclaimer="EDUCATIONAL RESEARCH ONLY - NOT FINANCIAL ADVICE.",
                limitations=["Limitation"],
                confidence=2.0,
                sources_cited=["Source"],
            )


class TestEvaluationMetrics:
    """Tests for EvaluationMetrics model"""

    def test_valid_evaluation_metrics(self) -> None:
        """Test creating valid evaluation metrics"""
        metrics = EvaluationMetrics(
            faithfulness=0.85,
            tool_accuracy=0.90,
            reflection_gain=0.15,
            test_case_id="test_001",
        )
        assert metrics.faithfulness == 0.85
        assert metrics.tool_accuracy == 0.90
        assert metrics.reflection_gain == 0.15

    def test_negative_reflection_gain_valid(self) -> None:
        """Test negative reflection gain is valid"""
        metrics = EvaluationMetrics(
            faithfulness=0.85,
            tool_accuracy=0.90,
            reflection_gain=-0.10,
            test_case_id="test_001",
        )
        assert metrics.reflection_gain == -0.10

    def test_invalid_faithfulness_raises_error(self) -> None:
        """Test invalid faithfulness raises error"""
        with pytest.raises(ValidationError):
            EvaluationMetrics(
                faithfulness=1.5,
                tool_accuracy=0.90,
                reflection_gain=0.15,
                test_case_id="test_001",
            )

    def test_invalid_reflection_gain_raises_error(self) -> None:
        """Test reflection gain outside [-1.0, 1.0] raises error"""
        with pytest.raises(ValidationError):
            EvaluationMetrics(
                faithfulness=0.85,
                tool_accuracy=0.90,
                reflection_gain=1.5,
                test_case_id="test_001",
            )


class TestTestCase:
    """Tests for TestCase model"""

    def test_valid_test_case(self) -> None:
        """Test creating valid test case"""
        test_case = TestCase(
            ticker="AAPL",
            expected_data_sources=["yfinance", "NewsAPI", "ChromaDB"],
            expected_conclusions=["Bullish trend"],
        )
        assert test_case.ticker == "AAPL"
        assert len(test_case.expected_data_sources) == 3

    def test_test_case_without_expected_conclusions(self) -> None:
        """Test test case without expected conclusions"""
        test_case = TestCase(
            ticker="AAPL",
            expected_data_sources=["yfinance"],
        )
        assert test_case.expected_conclusions is None
