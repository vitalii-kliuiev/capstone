"""
Orchestrator for EquityInsight multi-agent workflow.

This module implements a state-based orchestrator that coordinates the
four-agent Plan-Act-Reflect workflow without CrewAI dependency.
"""

from enum import Enum
from typing import Dict, List, Optional, Any
from datetime import datetime
import logging

from agent.critic import AgentFactory
from agent.models import StateTransition, FinalAnalysis


class OrchestratorState(str, Enum):
    """
    Orchestrator state machine states.
    
    The workflow follows: PLANNING → ACTING → REFLECTING → COMPLETED
    """
    PLANNING = "planning"
    ACTING = "acting"
    REFLECTING = "reflecting"
    COMPLETED = "completed"


class Orchestrator:
    """
    State-based orchestrator for multi-agent stock analysis workflow.
    
    Coordinates the Plan-Act-Reflect loop:
    1. PLANNING: Validate input and prepare execution
    2. ACTING: Execute research to gather data
    3. REFLECTING: Execute analysis, audit, and final analysis
    4. COMPLETED: Validate and return results
    """
    
    def __init__(
        self,
        google_api_key: str,
        model_name: str = "gemini-1.5-pro",
        temperature: float = 0.7,
    ):
        """
        Initialize the orchestrator.
        
        Args:
            google_api_key: Google API key for Gemini Pro
            model_name: Name of the Gemini model to use
            temperature: Temperature for LLM generation
        """
        self.google_api_key = google_api_key
        self.model_name = model_name
        self.temperature = temperature
        
        # Initialize agent factory
        self.agent_factory = AgentFactory(
            google_api_key=google_api_key,
            model_name=model_name,
            temperature=temperature,
        )
        
        # State management
        self.current_state = OrchestratorState.PLANNING
        self.state_history: List[StateTransition] = []
        
        # Configure logging
        self.logger = logging.getLogger(__name__)
    
    def transition_state(
        self,
        new_state: OrchestratorState,
        success: bool = True,
        error_message: Optional[str] = None,
    ) -> None:
        """
        Transition to a new state with validation.
        
        Args:
            new_state: The target state
            success: Whether the transition is successful
            error_message: Optional error message for failed transitions
            
        Raises:
            ValueError: If the state transition is invalid
        """
        # Define valid state transitions
        valid_transitions = {
            OrchestratorState.PLANNING: [OrchestratorState.ACTING],
            OrchestratorState.ACTING: [OrchestratorState.REFLECTING],
            OrchestratorState.REFLECTING: [OrchestratorState.COMPLETED],
            OrchestratorState.COMPLETED: [],  # Terminal state
        }
        
        # Validate transition
        if new_state not in valid_transitions.get(self.current_state, []):
            error_msg = (
                f"Invalid state transition: {self.current_state} → {new_state}. "
                f"Valid transitions from {self.current_state}: {valid_transitions.get(self.current_state, [])}"
            )
            self.logger.error(error_msg)
            raise ValueError(error_msg)
        
        # Record transition
        transition = StateTransition(
            from_state=self.current_state,
            to_state=new_state,
            timestamp=datetime.now(),
            success=success,
            error_message=error_message,
        )
        self.state_history.append(transition)
        
        # Update current state
        old_state = self.current_state
        self.current_state = new_state
        
        self.logger.info(
            f"State transition: {old_state} → {new_state} "
            f"(success={success})"
        )
    
    def get_state_history(self) -> List[StateTransition]:
        """
        Get the complete state transition history.
        
        Returns:
            List of StateTransition objects
        """
        return self.state_history.copy()
    
    def _validate_ticker(self, ticker: str) -> None:
        """
        Validate ticker input.
        
        Args:
            ticker: Stock ticker symbol
            
        Raises:
            ValueError: If ticker is invalid
        """
        if not ticker or not ticker.strip():
            raise ValueError("Ticker cannot be empty")
        
        if not ticker.replace("-", "").replace(".", "").isalnum():
            raise ValueError(f"Invalid ticker format: {ticker}")
    
    def _validate_disclaimer(self, final_analysis: str) -> None:
        """
        Validate that final analysis contains mandatory disclaimer.
        
        Args:
            final_analysis: The final analysis text
            
        Raises:
            ValueError: If disclaimer is missing
        """
        required_disclaimer = "EDUCATIONAL RESEARCH ONLY - NOT FINANCIAL ADVICE"
        
        if required_disclaimer not in final_analysis:
            error_msg = (
                "Final analysis missing mandatory disclaimer. "
                f"Required: '{required_disclaimer}'"
            )
            self.logger.error(error_msg)
            raise ValueError(error_msg)
    
    def execute_analysis(
        self,
        ticker: str,
        context: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Execute the complete Plan-Act-Reflect analysis workflow.
        
        Args:
            ticker: Stock ticker symbol
            context: Optional additional context
            
        Returns:
            Dictionary with analysis results and metadata
            
        Raises:
            ValueError: If validation fails or state transitions are invalid
            RuntimeError: If agent execution fails
        """
        try:
            # ===== PLANNING STATE =====
            self.logger.info(f"Starting analysis for ticker: {ticker}")
            self._validate_ticker(ticker)
            
            # Transition to ACTING
            self.transition_state(OrchestratorState.ACTING)
            
            # ===== ACTING STATE =====
            self.logger.info("Executing research task...")
            try:
                research_output = self.agent_factory.execute_research_task(
                    ticker=ticker,
                    context=context,
                )
            except Exception as e:
                error_msg = f"Research task failed: {str(e)}"
                self.logger.error(error_msg)
                self.transition_state(
                    OrchestratorState.REFLECTING,
                    success=False,
                    error_message=error_msg,
                )
                raise RuntimeError(error_msg) from e
            
            # Transition to REFLECTING
            self.transition_state(OrchestratorState.REFLECTING)
            
            # ===== REFLECTING STATE =====
            self.logger.info("Executing analysis task...")
            try:
                analysis_output = self.agent_factory.execute_analysis_task(
                    research_data=research_output,
                )
            except Exception as e:
                error_msg = f"Analysis task failed: {str(e)}"
                self.logger.error(error_msg)
                raise RuntimeError(error_msg) from e
            
            self.logger.info("Executing audit task...")
            try:
                audit_output = self.agent_factory.execute_audit_task(
                    analysis=analysis_output,
                    research_data=research_output,
                )
            except Exception as e:
                error_msg = f"Audit task failed: {str(e)}"
                self.logger.error(error_msg)
                raise RuntimeError(error_msg) from e
            
            self.logger.info("Executing final analysis task...")
            try:
                final_output = self.agent_factory.execute_final_analysis_task(
                    initial_analysis=analysis_output,
                    critique=audit_output,
                    research_data=research_output,
                )
            except Exception as e:
                error_msg = f"Final analysis task failed: {str(e)}"
                self.logger.error(error_msg)
                raise RuntimeError(error_msg) from e
            
            # Transition to COMPLETED
            self.transition_state(OrchestratorState.COMPLETED)
            
            # ===== COMPLETION STATE =====
            self.logger.info("Validating final analysis...")
            self._validate_disclaimer(final_output)
            
            # Package results
            results = {
                "ticker": ticker,
                "research": research_output,
                "analysis": analysis_output,
                "audit": audit_output,
                "final_analysis": final_output,
                "state_history": [
                    {
                        "from_state": t.from_state,
                        "to_state": t.to_state,
                        "timestamp": t.timestamp.isoformat(),
                        "success": t.success,
                        "error_message": t.error_message,
                    }
                    for t in self.state_history
                ],
                "completed_at": datetime.now().isoformat(),
            }
            
            self.logger.info("Analysis completed successfully")
            return results
            
        except Exception as e:
            self.logger.error(f"Analysis failed: {str(e)}")
            raise
