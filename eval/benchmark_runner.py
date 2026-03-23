"""
Benchmark runner for batch evaluation of EquityInsight analyses.

This module provides functionality to evaluate single analyses or run
batch evaluations across multiple test cases with structured JSON output.
"""

import json
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime

from agent.models import EvaluationMetrics
from eval.metrics import (
    compute_faithfulness,
    compute_tool_accuracy,
    compute_reflection_gain,
)


class BenchmarkRunner:
    """
    Benchmark runner for evaluating analysis quality.
    
    Supports single analysis evaluation and batch evaluation across
    multiple test cases with comprehensive error handling.
    """
    
    def __init__(self):
        """Initialize the benchmark runner."""
        self.logger = logging.getLogger(__name__)
    
    def evaluate_analysis(
        self,
        research_output: str,
        initial_analysis: str,
        final_analysis: str,
        test_case_id: Optional[str] = None,
    ) -> EvaluationMetrics:
        """
        Evaluate a single analysis and compute all metrics.
        
        Args:
            research_output: The research data from the researcher
            initial_analysis: The initial analysis from the analyst
            final_analysis: The final analysis after audit and correction
            test_case_id: Optional identifier for the test case
            
        Returns:
            EvaluationMetrics with all computed metrics
            
        Raises:
            ValueError: If any required input is missing or invalid
        """
        # Validate inputs
        if not research_output or not research_output.strip():
            raise ValueError("research_output cannot be empty")
        
        if not initial_analysis or not initial_analysis.strip():
            raise ValueError("initial_analysis cannot be empty")
        
        if not final_analysis or not final_analysis.strip():
            raise ValueError("final_analysis cannot be empty")
        
        # Compute metrics
        self.logger.info(f"Computing metrics for test case: {test_case_id or 'unknown'}")
        
        faithfulness = compute_faithfulness(
            analysis=final_analysis,
            source_data=research_output,
        )
        
        tool_accuracy = compute_tool_accuracy(
            research_output=research_output,
        )
        
        reflection_gain = compute_reflection_gain(
            initial_analysis=initial_analysis,
            final_analysis=final_analysis,
        )
        
        # Create evaluation metrics
        metrics = EvaluationMetrics(
            faithfulness=faithfulness,
            tool_accuracy=tool_accuracy,
            reflection_gain=reflection_gain,
            test_case_id=test_case_id or "unknown",
        )
        
        self.logger.info(
            f"Metrics computed - Faithfulness: {faithfulness:.3f}, "
            f"Tool Accuracy: {tool_accuracy:.3f}, "
            f"Reflection Gain: {reflection_gain:.3f}"
        )
        
        return metrics
    
    def batch_evaluate(
        self,
        test_cases: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Run batch evaluation across multiple test cases.
        
        Args:
            test_cases: List of test case dictionaries, each containing:
                - test_case_id: Identifier for the test case
                - research_output: Research data
                - initial_analysis: Initial analysis
                - final_analysis: Final analysis
                - ticker: Optional stock ticker
                
        Returns:
            Dictionary with:
                - results: List of evaluation results
                - summary: Aggregate statistics
                - metadata: Evaluation metadata
                
        Note:
            Individual test case failures are logged but don't stop batch evaluation.
            Failed test cases are included in results with error information.
        """
        self.logger.info(f"Starting batch evaluation with {len(test_cases)} test cases")
        
        results = []
        successful_count = 0
        failed_count = 0
        
        for i, test_case in enumerate(test_cases):
            test_case_id = test_case.get("test_case_id", f"test_{i}")
            
            try:
                # Extract required fields
                research_output = test_case.get("research_output", "")
                initial_analysis = test_case.get("initial_analysis", "")
                final_analysis = test_case.get("final_analysis", "")
                ticker = test_case.get("ticker", "")
                
                # Evaluate analysis
                metrics = self.evaluate_analysis(
                    research_output=research_output,
                    initial_analysis=initial_analysis,
                    final_analysis=final_analysis,
                    test_case_id=test_case_id,
                )
                
                # Add to results
                result = {
                    "test_case_id": test_case_id,
                    "ticker": ticker,
                    "metrics": {
                        "faithfulness": metrics.faithfulness,
                        "tool_accuracy": metrics.tool_accuracy,
                        "reflection_gain": metrics.reflection_gain,
                    },
                    "status": "success",
                    "error": None,
                }
                results.append(result)
                successful_count += 1
                
            except Exception as e:
                # Log error but continue with other test cases
                error_msg = f"Failed to evaluate test case {test_case_id}: {str(e)}"
                self.logger.error(error_msg)
                
                result = {
                    "test_case_id": test_case_id,
                    "ticker": test_case.get("ticker", ""),
                    "metrics": None,
                    "status": "failed",
                    "error": str(e),
                }
                results.append(result)
                failed_count += 1
        
        # Compute summary statistics
        summary = self._compute_summary(results)
        
        # Create output structure
        output = {
            "results": results,
            "summary": summary,
            "metadata": {
                "total_test_cases": len(test_cases),
                "successful": successful_count,
                "failed": failed_count,
                "timestamp": datetime.now().isoformat(),
            },
        }
        
        self.logger.info(
            f"Batch evaluation complete - "
            f"Successful: {successful_count}, Failed: {failed_count}"
        )
        
        return output
    
    def _compute_summary(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Compute summary statistics from evaluation results.
        
        Args:
            results: List of evaluation results
            
        Returns:
            Dictionary with summary statistics
        """
        # Filter successful results
        successful_results = [
            r for r in results
            if r["status"] == "success" and r["metrics"] is not None
        ]
        
        if not successful_results:
            return {
                "average_faithfulness": None,
                "average_tool_accuracy": None,
                "average_reflection_gain": None,
                "min_faithfulness": None,
                "max_faithfulness": None,
                "min_tool_accuracy": None,
                "max_tool_accuracy": None,
                "min_reflection_gain": None,
                "max_reflection_gain": None,
            }
        
        # Extract metrics
        faithfulness_scores = [r["metrics"]["faithfulness"] for r in successful_results]
        tool_accuracy_scores = [r["metrics"]["tool_accuracy"] for r in successful_results]
        reflection_gain_scores = [r["metrics"]["reflection_gain"] for r in successful_results]
        
        # Compute statistics
        summary = {
            "average_faithfulness": round(sum(faithfulness_scores) / len(faithfulness_scores), 3),
            "average_tool_accuracy": round(sum(tool_accuracy_scores) / len(tool_accuracy_scores), 3),
            "average_reflection_gain": round(sum(reflection_gain_scores) / len(reflection_gain_scores), 3),
            "min_faithfulness": round(min(faithfulness_scores), 3),
            "max_faithfulness": round(max(faithfulness_scores), 3),
            "min_tool_accuracy": round(min(tool_accuracy_scores), 3),
            "max_tool_accuracy": round(max(tool_accuracy_scores), 3),
            "min_reflection_gain": round(min(reflection_gain_scores), 3),
            "max_reflection_gain": round(max(reflection_gain_scores), 3),
        }
        
        return summary
    
    def save_results(self, results: Dict[str, Any], output_path: str) -> None:
        """
        Save evaluation results to JSON file.
        
        Args:
            results: Evaluation results from batch_evaluate
            output_path: Path to output JSON file
        """
        try:
            with open(output_path, 'w') as f:
                json.dump(results, f, indent=2)
            
            self.logger.info(f"Results saved to {output_path}")
            
        except Exception as e:
            error_msg = f"Failed to save results to {output_path}: {str(e)}"
            self.logger.error(error_msg)
            raise IOError(error_msg) from e
