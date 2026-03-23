"""
Unit tests for benchmark runner.
"""

import pytest
import json
import tempfile
import os
from unittest.mock import Mock, patch

from eval.benchmark_runner import BenchmarkRunner
from agent.models import EvaluationMetrics


class TestBenchmarkRunnerInitialization:
    """Test suite for BenchmarkRunner initialization."""

    def test_benchmark_runner_initialization(self):
        """Test BenchmarkRunner initializes correctly."""
        runner = BenchmarkRunner()
        assert runner is not None
        assert runner.logger is not None


class TestEvaluateAnalysis:
    """Test suite for evaluate_analysis method."""

    def test_evaluate_analysis_success(self):
        """Test evaluate_analysis computes metrics successfully."""
        runner = BenchmarkRunner()
        
        research_output = """
        Financial Data: Price $150, Volume 50M, RSI14 65.
        Sentiment Data: Sentiment 0.6, confidence 0.8.
        Knowledge Base: Relevant context found.
        """
        
        initial_analysis = "The stock looks good."
        
        final_analysis = """
        EDUCATIONAL RESEARCH ONLY - NOT FINANCIAL ADVICE.
        The stock price of $150 with RSI14 at 65 indicates overbought conditions.
        Sentiment is positive at 0.6 with confidence 0.8.
        """
        
        metrics = runner.evaluate_analysis(
            research_output=research_output,
            initial_analysis=initial_analysis,
            final_analysis=final_analysis,
            test_case_id="test_001",
        )
        
        assert isinstance(metrics, EvaluationMetrics)
        assert metrics.test_case_id == "test_001"
        assert 0.0 <= metrics.faithfulness <= 1.0
        assert 0.0 <= metrics.tool_accuracy <= 1.0
        assert -1.0 <= metrics.reflection_gain <= 1.0

    def test_evaluate_analysis_without_test_case_id(self):
        """Test evaluate_analysis works without test_case_id."""
        runner = BenchmarkRunner()
        
        metrics = runner.evaluate_analysis(
            research_output="Research data",
            initial_analysis="Initial analysis",
            final_analysis="Final analysis",
        )
        
        assert metrics.test_case_id == "unknown"

    def test_evaluate_analysis_empty_research_raises_error(self):
        """Test evaluate_analysis raises error for empty research output."""
        runner = BenchmarkRunner()
        
        with pytest.raises(ValueError) as exc_info:
            runner.evaluate_analysis(
                research_output="",
                initial_analysis="Initial analysis",
                final_analysis="Final analysis",
            )
        
        assert "research_output cannot be empty" in str(exc_info.value)

    def test_evaluate_analysis_empty_initial_raises_error(self):
        """Test evaluate_analysis raises error for empty initial analysis."""
        runner = BenchmarkRunner()
        
        with pytest.raises(ValueError) as exc_info:
            runner.evaluate_analysis(
                research_output="Research data",
                initial_analysis="",
                final_analysis="Final analysis",
            )
        
        assert "initial_analysis cannot be empty" in str(exc_info.value)

    def test_evaluate_analysis_empty_final_raises_error(self):
        """Test evaluate_analysis raises error for empty final analysis."""
        runner = BenchmarkRunner()
        
        with pytest.raises(ValueError) as exc_info:
            runner.evaluate_analysis(
                research_output="Research data",
                initial_analysis="Initial analysis",
                final_analysis="",
            )
        
        assert "final_analysis cannot be empty" in str(exc_info.value)


class TestBatchEvaluate:
    """Test suite for batch_evaluate method."""

    def test_batch_evaluate_single_test_case(self):
        """Test batch_evaluate with single test case."""
        runner = BenchmarkRunner()
        
        test_cases = [
            {
                "test_case_id": "test_001",
                "ticker": "AAPL",
                "research_output": "Research data with price and volume",
                "initial_analysis": "Initial analysis",
                "final_analysis": "Final analysis with details",
            }
        ]
        
        results = runner.batch_evaluate(test_cases)
        
        assert "results" in results
        assert "summary" in results
        assert "metadata" in results
        assert len(results["results"]) == 1
        assert results["results"][0]["status"] == "success"
        assert results["metadata"]["total_test_cases"] == 1
        assert results["metadata"]["successful"] == 1
        assert results["metadata"]["failed"] == 0

    def test_batch_evaluate_multiple_test_cases(self):
        """Test batch_evaluate with multiple test cases."""
        runner = BenchmarkRunner()
        
        test_cases = [
            {
                "test_case_id": "test_001",
                "ticker": "AAPL",
                "research_output": "Research data 1",
                "initial_analysis": "Initial 1",
                "final_analysis": "Final 1",
            },
            {
                "test_case_id": "test_002",
                "ticker": "MSFT",
                "research_output": "Research data 2",
                "initial_analysis": "Initial 2",
                "final_analysis": "Final 2",
            },
            {
                "test_case_id": "test_003",
                "ticker": "GOOGL",
                "research_output": "Research data 3",
                "initial_analysis": "Initial 3",
                "final_analysis": "Final 3",
            },
        ]
        
        results = runner.batch_evaluate(test_cases)
        
        assert len(results["results"]) == 3
        assert results["metadata"]["total_test_cases"] == 3
        assert results["metadata"]["successful"] == 3
        assert results["metadata"]["failed"] == 0

    def test_batch_evaluate_with_failures(self):
        """Test batch_evaluate handles individual test case failures."""
        runner = BenchmarkRunner()
        
        test_cases = [
            {
                "test_case_id": "test_001",
                "ticker": "AAPL",
                "research_output": "Research data",
                "initial_analysis": "Initial",
                "final_analysis": "Final",
            },
            {
                "test_case_id": "test_002",
                "ticker": "MSFT",
                "research_output": "",  # Empty - will fail
                "initial_analysis": "Initial",
                "final_analysis": "Final",
            },
            {
                "test_case_id": "test_003",
                "ticker": "GOOGL",
                "research_output": "Research data",
                "initial_analysis": "Initial",
                "final_analysis": "Final",
            },
        ]
        
        results = runner.batch_evaluate(test_cases)
        
        assert len(results["results"]) == 3
        assert results["metadata"]["successful"] == 2
        assert results["metadata"]["failed"] == 1
        
        # Check failed test case
        failed_result = [r for r in results["results"] if r["status"] == "failed"][0]
        assert failed_result["test_case_id"] == "test_002"
        assert failed_result["metrics"] is None
        assert failed_result["error"] is not None

    def test_batch_evaluate_empty_test_cases(self):
        """Test batch_evaluate with empty test cases list."""
        runner = BenchmarkRunner()
        
        results = runner.batch_evaluate([])
        
        assert len(results["results"]) == 0
        assert results["metadata"]["total_test_cases"] == 0
        assert results["metadata"]["successful"] == 0
        assert results["metadata"]["failed"] == 0

    def test_batch_evaluate_summary_statistics(self):
        """Test batch_evaluate computes correct summary statistics."""
        runner = BenchmarkRunner()
        
        test_cases = [
            {
                "test_case_id": f"test_{i:03d}",
                "ticker": "AAPL",
                "research_output": "Research data with price and volume",
                "initial_analysis": "Initial analysis",
                "final_analysis": "Final analysis with details",
            }
            for i in range(5)
        ]
        
        results = runner.batch_evaluate(test_cases)
        
        summary = results["summary"]
        assert "average_faithfulness" in summary
        assert "average_tool_accuracy" in summary
        assert "average_reflection_gain" in summary
        assert "min_faithfulness" in summary
        assert "max_faithfulness" in summary
        
        # Check that averages are within valid ranges
        assert 0.0 <= summary["average_faithfulness"] <= 1.0
        assert 0.0 <= summary["average_tool_accuracy"] <= 1.0
        assert -1.0 <= summary["average_reflection_gain"] <= 1.0


class TestComputeSummary:
    """Test suite for _compute_summary helper method."""

    def test_compute_summary_with_successful_results(self):
        """Test _compute_summary with successful results."""
        runner = BenchmarkRunner()
        
        results = [
            {
                "status": "success",
                "metrics": {
                    "faithfulness": 0.8,
                    "tool_accuracy": 0.9,
                    "reflection_gain": 0.5,
                },
            },
            {
                "status": "success",
                "metrics": {
                    "faithfulness": 0.6,
                    "tool_accuracy": 0.7,
                    "reflection_gain": 0.3,
                },
            },
        ]
        
        summary = runner._compute_summary(results)
        
        assert summary["average_faithfulness"] == 0.7
        assert summary["average_tool_accuracy"] == 0.8
        assert summary["average_reflection_gain"] == 0.4
        assert summary["min_faithfulness"] == 0.6
        assert summary["max_faithfulness"] == 0.8

    def test_compute_summary_with_no_successful_results(self):
        """Test _compute_summary with no successful results."""
        runner = BenchmarkRunner()
        
        results = [
            {
                "status": "failed",
                "metrics": None,
            },
        ]
        
        summary = runner._compute_summary(results)
        
        assert summary["average_faithfulness"] is None
        assert summary["average_tool_accuracy"] is None
        assert summary["average_reflection_gain"] is None


class TestSaveResults:
    """Test suite for save_results method."""

    def test_save_results_success(self):
        """Test save_results saves JSON file successfully."""
        runner = BenchmarkRunner()
        
        results = {
            "results": [{"test_case_id": "test_001", "status": "success"}],
            "summary": {"average_faithfulness": 0.8},
            "metadata": {"total_test_cases": 1},
        }
        
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json') as f:
            temp_path = f.name
        
        try:
            runner.save_results(results, temp_path)
            
            # Verify file was created and contains correct data
            assert os.path.exists(temp_path)
            
            with open(temp_path, 'r') as f:
                loaded_results = json.load(f)
            
            assert loaded_results == results
            
        finally:
            # Clean up
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def test_save_results_invalid_path_raises_error(self):
        """Test save_results raises error for invalid path."""
        runner = BenchmarkRunner()
        
        results = {"results": []}
        invalid_path = "/invalid/path/that/does/not/exist/results.json"
        
        with pytest.raises(IOError) as exc_info:
            runner.save_results(results, invalid_path)
        
        assert "Failed to save results" in str(exc_info.value)
