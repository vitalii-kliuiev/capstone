"""
Unit tests for orchestrator components.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime

from agent.orchestrator import Orchestrator, OrchestratorState
from agent.models import StateTransition


class TestOrchestratorState:
    """Test suite for OrchestratorState enum."""

    def test_state_values(self):
        """Test OrchestratorState has correct values."""
        assert OrchestratorState.PLANNING == "planning"
        assert OrchestratorState.ACTING == "acting"
        assert OrchestratorState.REFLECTING == "reflecting"
        assert OrchestratorState.COMPLETED == "completed"

    def test_state_enum_members(self):
        """Test OrchestratorState has all required members."""
        states = list(OrchestratorState)
        assert len(states) == 4
        assert OrchestratorState.PLANNING in states
        assert OrchestratorState.ACTING in states
        assert OrchestratorState.REFLECTING in states
        assert OrchestratorState.COMPLETED in states


class TestOrchestratorInitialization:
    """Test suite for Orchestrator initialization."""

    @patch("agent.orchestrator.AgentFactory")
    def test_orchestrator_initialization(self, mock_factory_class):
        """Test Orchestrator initializes with correct parameters."""
        orchestrator = Orchestrator(
            google_api_key="test-api-key",
            model_name="gemini-1.5-pro",
            temperature=0.7,
        )

        assert orchestrator.google_api_key == "test-api-key"
        assert orchestrator.model_name == "gemini-1.5-pro"
        assert orchestrator.temperature == 0.7
        assert orchestrator.current_state == OrchestratorState.PLANNING
        assert orchestrator.state_history == []
        mock_factory_class.assert_called_once_with(
            google_api_key="test-api-key",
            model_name="gemini-1.5-pro",
            temperature=0.7,
        )

    @patch("agent.orchestrator.AgentFactory")
    def test_orchestrator_default_parameters(self, mock_factory_class):
        """Test Orchestrator uses default parameters."""
        orchestrator = Orchestrator(google_api_key="test-api-key")

        assert orchestrator.model_name == "gemini-1.5-pro"
        assert orchestrator.temperature == 0.7


class TestStateTransitions:
    """Test suite for state transition logic."""

    @patch("agent.orchestrator.AgentFactory")
    def test_valid_transition_planning_to_acting(self, mock_factory_class):
        """Test valid transition from PLANNING to ACTING."""
        orchestrator = Orchestrator(google_api_key="test-api-key")
        
        orchestrator.transition_state(OrchestratorState.ACTING)
        
        assert orchestrator.current_state == OrchestratorState.ACTING
        assert len(orchestrator.state_history) == 1
        assert orchestrator.state_history[0].from_state == OrchestratorState.PLANNING
        assert orchestrator.state_history[0].to_state == OrchestratorState.ACTING
        assert orchestrator.state_history[0].success is True

    @patch("agent.orchestrator.AgentFactory")
    def test_valid_transition_acting_to_reflecting(self, mock_factory_class):
        """Test valid transition from ACTING to REFLECTING."""
        orchestrator = Orchestrator(google_api_key="test-api-key")
        orchestrator.current_state = OrchestratorState.ACTING
        
        orchestrator.transition_state(OrchestratorState.REFLECTING)
        
        assert orchestrator.current_state == OrchestratorState.REFLECTING

    @patch("agent.orchestrator.AgentFactory")
    def test_valid_transition_reflecting_to_completed(self, mock_factory_class):
        """Test valid transition from REFLECTING to COMPLETED."""
        orchestrator = Orchestrator(google_api_key="test-api-key")
        orchestrator.current_state = OrchestratorState.REFLECTING
        
        orchestrator.transition_state(OrchestratorState.COMPLETED)
        
        assert orchestrator.current_state == OrchestratorState.COMPLETED

    @patch("agent.orchestrator.AgentFactory")
    def test_invalid_transition_planning_to_reflecting(self, mock_factory_class):
        """Test invalid transition from PLANNING to REFLECTING raises error."""
        orchestrator = Orchestrator(google_api_key="test-api-key")
        
        with pytest.raises(ValueError) as exc_info:
            orchestrator.transition_state(OrchestratorState.REFLECTING)
        
        assert "Invalid state transition" in str(exc_info.value)
        assert orchestrator.current_state == OrchestratorState.PLANNING

    @patch("agent.orchestrator.AgentFactory")
    def test_invalid_transition_from_completed(self, mock_factory_class):
        """Test no transitions allowed from COMPLETED state."""
        orchestrator = Orchestrator(google_api_key="test-api-key")
        orchestrator.current_state = OrchestratorState.COMPLETED
        
        with pytest.raises(ValueError) as exc_info:
            orchestrator.transition_state(OrchestratorState.PLANNING)
        
        assert "Invalid state transition" in str(exc_info.value)

    @patch("agent.orchestrator.AgentFactory")
    def test_transition_with_error_message(self, mock_factory_class):
        """Test transition can record error message."""
        orchestrator = Orchestrator(google_api_key="test-api-key")
        
        orchestrator.transition_state(
            OrchestratorState.ACTING,
            success=False,
            error_message="Test error",
        )
        
        assert orchestrator.state_history[0].success is False
        assert orchestrator.state_history[0].error_message == "Test error"

    @patch("agent.orchestrator.AgentFactory")
    def test_get_state_history(self, mock_factory_class):
        """Test get_state_history returns copy of history."""
        orchestrator = Orchestrator(google_api_key="test-api-key")
        orchestrator.transition_state(OrchestratorState.ACTING)
        
        history = orchestrator.get_state_history()
        
        assert len(history) == 1
        assert history is not orchestrator.state_history
        assert history[0].from_state == OrchestratorState.PLANNING
        assert history[0].to_state == OrchestratorState.ACTING


class TestTickerValidation:
    """Test suite for ticker validation."""

    @patch("agent.orchestrator.AgentFactory")
    def test_validate_ticker_valid(self, mock_factory_class):
        """Test _validate_ticker accepts valid tickers."""
        orchestrator = Orchestrator(google_api_key="test-api-key")
        
        # Should not raise
        orchestrator._validate_ticker("AAPL")
        orchestrator._validate_ticker("MSFT")
        orchestrator._validate_ticker("BRK.B")
        orchestrator._validate_ticker("BRK-B")

    @patch("agent.orchestrator.AgentFactory")
    def test_validate_ticker_empty_raises_error(self, mock_factory_class):
        """Test _validate_ticker raises error for empty ticker."""
        orchestrator = Orchestrator(google_api_key="test-api-key")
        
        with pytest.raises(ValueError) as exc_info:
            orchestrator._validate_ticker("")
        
        assert "cannot be empty" in str(exc_info.value)

    @patch("agent.orchestrator.AgentFactory")
    def test_validate_ticker_whitespace_raises_error(self, mock_factory_class):
        """Test _validate_ticker raises error for whitespace ticker."""
        orchestrator = Orchestrator(google_api_key="test-api-key")
        
        with pytest.raises(ValueError) as exc_info:
            orchestrator._validate_ticker("   ")
        
        assert "cannot be empty" in str(exc_info.value)

    @patch("agent.orchestrator.AgentFactory")
    def test_validate_ticker_invalid_format_raises_error(self, mock_factory_class):
        """Test _validate_ticker raises error for invalid format."""
        orchestrator = Orchestrator(google_api_key="test-api-key")
        
        with pytest.raises(ValueError) as exc_info:
            orchestrator._validate_ticker("AAPL@#$")
        
        assert "Invalid ticker format" in str(exc_info.value)


class TestDisclaimerValidation:
    """Test suite for disclaimer validation."""

    @patch("agent.orchestrator.AgentFactory")
    def test_validate_disclaimer_present(self, mock_factory_class):
        """Test _validate_disclaimer accepts text with disclaimer."""
        orchestrator = Orchestrator(google_api_key="test-api-key")
        
        text = "EDUCATIONAL RESEARCH ONLY - NOT FINANCIAL ADVICE. This is analysis."
        
        # Should not raise
        orchestrator._validate_disclaimer(text)

    @patch("agent.orchestrator.AgentFactory")
    def test_validate_disclaimer_missing_raises_error(self, mock_factory_class):
        """Test _validate_disclaimer raises error when disclaimer missing."""
        orchestrator = Orchestrator(google_api_key="test-api-key")
        
        text = "This is analysis without disclaimer."
        
        with pytest.raises(ValueError) as exc_info:
            orchestrator._validate_disclaimer(text)
        
        assert "missing mandatory disclaimer" in str(exc_info.value)


class TestExecuteAnalysis:
    """Test suite for execute_analysis workflow."""

    @patch("agent.orchestrator.AgentFactory")
    def test_execute_analysis_success(self, mock_factory_class):
        """Test execute_analysis completes successfully."""
        # Setup mocks
        mock_factory = Mock()
        mock_factory.execute_research_task.return_value = "Research output"
        mock_factory.execute_analysis_task.return_value = "Analysis output"
        mock_factory.execute_audit_task.return_value = "Audit output"
        mock_factory.execute_final_analysis_task.return_value = (
            "EDUCATIONAL RESEARCH ONLY - NOT FINANCIAL ADVICE. Final analysis"
        )
        mock_factory_class.return_value = mock_factory
        
        orchestrator = Orchestrator(google_api_key="test-api-key")
        
        result = orchestrator.execute_analysis("AAPL")
        
        # Verify all tasks were called
        mock_factory.execute_research_task.assert_called_once_with(
            ticker="AAPL", context=None
        )
        mock_factory.execute_analysis_task.assert_called_once_with(
            research_data="Research output"
        )
        mock_factory.execute_audit_task.assert_called_once_with(
            analysis="Analysis output", research_data="Research output"
        )
        mock_factory.execute_final_analysis_task.assert_called_once_with(
            initial_analysis="Analysis output",
            critique="Audit output",
            research_data="Research output",
        )
        
        # Verify result structure
        assert result["ticker"] == "AAPL"
        assert result["research"] == "Research output"
        assert result["analysis"] == "Analysis output"
        assert result["audit"] == "Audit output"
        assert "EDUCATIONAL RESEARCH ONLY" in result["final_analysis"]
        assert "state_history" in result
        assert "completed_at" in result
        
        # Verify state transitions
        assert orchestrator.current_state == OrchestratorState.COMPLETED
        assert len(orchestrator.state_history) == 3

    @patch("agent.orchestrator.AgentFactory")
    def test_execute_analysis_with_context(self, mock_factory_class):
        """Test execute_analysis passes context to research task."""
        mock_factory = Mock()
        mock_factory.execute_research_task.return_value = "Research output"
        mock_factory.execute_analysis_task.return_value = "Analysis output"
        mock_factory.execute_audit_task.return_value = "Audit output"
        mock_factory.execute_final_analysis_task.return_value = (
            "EDUCATIONAL RESEARCH ONLY - NOT FINANCIAL ADVICE. Final analysis"
        )
        mock_factory_class.return_value = mock_factory
        
        orchestrator = Orchestrator(google_api_key="test-api-key")
        
        orchestrator.execute_analysis("AAPL", context="Additional context")
        
        mock_factory.execute_research_task.assert_called_once_with(
            ticker="AAPL", context="Additional context"
        )

    @patch("agent.orchestrator.AgentFactory")
    def test_execute_analysis_invalid_ticker_raises_error(self, mock_factory_class):
        """Test execute_analysis raises error for invalid ticker."""
        orchestrator = Orchestrator(google_api_key="test-api-key")
        
        with pytest.raises(ValueError) as exc_info:
            orchestrator.execute_analysis("")
        
        assert "cannot be empty" in str(exc_info.value)

    @patch("agent.orchestrator.AgentFactory")
    def test_execute_analysis_research_failure(self, mock_factory_class):
        """Test execute_analysis handles research task failure."""
        mock_factory = Mock()
        mock_factory.execute_research_task.side_effect = Exception("API error")
        mock_factory_class.return_value = mock_factory
        
        orchestrator = Orchestrator(google_api_key="test-api-key")
        
        with pytest.raises(RuntimeError) as exc_info:
            orchestrator.execute_analysis("AAPL")
        
        assert "Research task failed" in str(exc_info.value)

    @patch("agent.orchestrator.AgentFactory")
    def test_execute_analysis_missing_disclaimer_raises_error(self, mock_factory_class):
        """Test execute_analysis raises error when disclaimer missing."""
        mock_factory = Mock()
        mock_factory.execute_research_task.return_value = "Research output"
        mock_factory.execute_analysis_task.return_value = "Analysis output"
        mock_factory.execute_audit_task.return_value = "Audit output"
        mock_factory.execute_final_analysis_task.return_value = "Final analysis without disclaimer"
        mock_factory_class.return_value = mock_factory
        
        orchestrator = Orchestrator(google_api_key="test-api-key")
        
        with pytest.raises(ValueError) as exc_info:
            orchestrator.execute_analysis("AAPL")
        
        assert "missing mandatory disclaimer" in str(exc_info.value)

    @patch("agent.orchestrator.AgentFactory")
    def test_execute_analysis_state_history_recorded(self, mock_factory_class):
        """Test execute_analysis records complete state history."""
        mock_factory = Mock()
        mock_factory.execute_research_task.return_value = "Research output"
        mock_factory.execute_analysis_task.return_value = "Analysis output"
        mock_factory.execute_audit_task.return_value = "Audit output"
        mock_factory.execute_final_analysis_task.return_value = (
            "EDUCATIONAL RESEARCH ONLY - NOT FINANCIAL ADVICE. Final analysis"
        )
        mock_factory_class.return_value = mock_factory
        
        orchestrator = Orchestrator(google_api_key="test-api-key")
        
        result = orchestrator.execute_analysis("AAPL")
        
        # Verify state history
        state_history = result["state_history"]
        assert len(state_history) == 3
        
        # Check transitions
        assert state_history[0]["from_state"] == OrchestratorState.PLANNING
        assert state_history[0]["to_state"] == OrchestratorState.ACTING
        assert state_history[1]["from_state"] == OrchestratorState.ACTING
        assert state_history[1]["to_state"] == OrchestratorState.REFLECTING
        assert state_history[2]["from_state"] == OrchestratorState.REFLECTING
        assert state_history[2]["to_state"] == OrchestratorState.COMPLETED
        
        # All transitions should be successful
        assert all(t["success"] for t in state_history)
