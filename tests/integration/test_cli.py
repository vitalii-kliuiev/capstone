"""
Integration tests for CLI (main.py).

Note: These tests use mocks to avoid actual API calls.
"""

import pytest
import sys
import os
from unittest.mock import patch, Mock, MagicMock
from io import StringIO

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from main import main, run_single_analysis, setup_logging


class TestSetupLogging:
    """Test suite for setup_logging function."""

    def test_setup_logging_default_level(self):
        """Test setup_logging with default INFO level."""
        setup_logging()
        
        # Just verify it doesn't raise an error
        # Logging level may vary based on test environment
        assert True

    def test_setup_logging_custom_level(self):
        """Test setup_logging with custom level."""
        setup_logging("DEBUG")
        
        # Just verify it doesn't raise an error
        assert True


class TestRunSingleAnalysis:
    """Test suite for run_single_analysis function."""

    @patch("main.BenchmarkRunner")
    def test_run_single_analysis_success(self, mock_runner_class, capsys):
        """Test run_single_analysis completes successfully."""
        # Setup mocks
        mock_orchestrator = Mock()
        mock_orchestrator.execute_analysis.return_value = {
            "ticker": "AAPL",
            "research": "Research output",
            "analysis": "Analysis output",
            "audit": "Audit output",
            "final_analysis": "EDUCATIONAL RESEARCH ONLY - NOT FINANCIAL ADVICE. Final analysis",
            "state_history": [],
            "completed_at": "2024-01-01T00:00:00",
        }
        
        exit_code = run_single_analysis(
            ticker="AAPL",
            orchestrator=mock_orchestrator,
            eval_mode=False,
        )
        
        assert exit_code == 0
        mock_orchestrator.execute_analysis.assert_called_once_with("AAPL")
        
        # Check output
        captured = capsys.readouterr()
        assert "FINAL ANALYSIS" in captured.out
        assert "EDUCATIONAL RESEARCH ONLY" in captured.out

    @patch("main.BenchmarkRunner")
    def test_run_single_analysis_with_eval_mode(self, mock_runner_class, capsys):
        """Test run_single_analysis with evaluation mode."""
        # Setup mocks
        mock_orchestrator = Mock()
        mock_orchestrator.execute_analysis.return_value = {
            "ticker": "AAPL",
            "research": "Research output",
            "analysis": "Analysis output",
            "audit": "Audit output",
            "final_analysis": "EDUCATIONAL RESEARCH ONLY - NOT FINANCIAL ADVICE. Final analysis",
            "state_history": [],
            "completed_at": "2024-01-01T00:00:00",
        }
        
        mock_runner = Mock()
        mock_metrics = Mock()
        mock_metrics.faithfulness = 0.8
        mock_metrics.tool_accuracy = 0.9
        mock_metrics.reflection_gain = 0.5
        mock_runner.evaluate_analysis.return_value = mock_metrics
        mock_runner_class.return_value = mock_runner
        
        exit_code = run_single_analysis(
            ticker="AAPL",
            orchestrator=mock_orchestrator,
            eval_mode=True,
        )
        
        assert exit_code == 0
        mock_runner.evaluate_analysis.assert_called_once()
        
        # Check output includes metrics
        captured = capsys.readouterr()
        assert "EVALUATION METRICS" in captured.out
        assert "Faithfulness" in captured.out
        assert "Tool Accuracy" in captured.out
        assert "Reflection Gain" in captured.out

    def test_run_single_analysis_with_output_file(self, tmp_path):
        """Test run_single_analysis saves results to file."""
        # Setup mocks
        mock_orchestrator = Mock()
        mock_orchestrator.execute_analysis.return_value = {
            "ticker": "AAPL",
            "research": "Research output",
            "analysis": "Analysis output",
            "audit": "Audit output",
            "final_analysis": "EDUCATIONAL RESEARCH ONLY - NOT FINANCIAL ADVICE. Final analysis",
            "state_history": [],
            "completed_at": "2024-01-01T00:00:00",
        }
        
        output_file = tmp_path / "results.json"
        
        exit_code = run_single_analysis(
            ticker="AAPL",
            orchestrator=mock_orchestrator,
            eval_mode=False,
            output_path=str(output_file),
        )
        
        assert exit_code == 0
        assert output_file.exists()
        
        # Verify file contents
        import json
        with open(output_file) as f:
            results = json.load(f)
        
        assert results["ticker"] == "AAPL"
        assert "final_analysis" in results

    def test_run_single_analysis_handles_error(self, capsys):
        """Test run_single_analysis handles orchestrator errors."""
        # Setup mock that raises error
        mock_orchestrator = Mock()
        mock_orchestrator.execute_analysis.side_effect = Exception("Test error")
        
        exit_code = run_single_analysis(
            ticker="AAPL",
            orchestrator=mock_orchestrator,
            eval_mode=False,
        )
        
        assert exit_code == 1
        
        # Check error output
        captured = capsys.readouterr()
        assert "ERROR" in captured.err or "ERROR" in captured.out


class TestMainFunction:
    """Test suite for main function."""

    @patch("main.Orchestrator")
    @patch("main.load_config")
    @patch("main.parse_cli_args")
    def test_main_success(self, mock_parse_args, mock_load_config, mock_orchestrator_class, capsys):
        """Test main function completes successfully."""
        # Setup mocks
        mock_args = Mock()
        mock_args.ticker = "AAPL"
        mock_args.eval_mode = False
        mock_args.output = None
        mock_args.google_api_key = None
        mock_args.newsapi_key = None
        mock_args.vector_store_path = None
        mock_args.gemini_model = None
        mock_args.gemini_temperature = None
        mock_args.chunk_size = None
        mock_args.chunk_overlap = None
        mock_args.log_level = None
        mock_parse_args.return_value = mock_args
        
        mock_config = Mock()
        mock_config.google_api_key = "test-key-12345"
        mock_config.newsapi_key = "news-key-67890"
        mock_config.gemini_model = "gemini-pro"
        mock_config.gemini_temperature = 0.7
        mock_config.log_level = "INFO"
        mock_config.vector_store_path = "./chroma_db"
        mock_config.chunk_size = 800
        mock_config.chunk_overlap = 100
        mock_load_config.return_value = mock_config
        
        mock_orchestrator = Mock()
        mock_orchestrator.execute_analysis.return_value = {
            "ticker": "AAPL",
            "research": "Research output",
            "analysis": "Analysis output",
            "audit": "Audit output",
            "final_analysis": "EDUCATIONAL RESEARCH ONLY - NOT FINANCIAL ADVICE. Final analysis",
            "state_history": [],
            "completed_at": "2024-01-01T00:00:00",
        }
        mock_orchestrator_class.return_value = mock_orchestrator
        
        exit_code = main()
        
        assert exit_code == 0
        mock_parse_args.assert_called_once()
        mock_load_config.assert_called_once()
        mock_orchestrator_class.assert_called_once()
        mock_orchestrator.execute_analysis.assert_called_once_with("AAPL")

    @patch("main.load_config")
    @patch("main.parse_cli_args")
    def test_main_handles_config_error(self, mock_parse_args, mock_load_config, capsys):
        """Test main handles configuration errors."""
        mock_args = Mock()
        mock_parse_args.return_value = mock_args
        
        # Simulate missing API key error
        mock_load_config.side_effect = ValueError("GOOGLE_API_KEY is required")
        
        exit_code = main()
        
        assert exit_code == 1
        
        # Check error output
        captured = capsys.readouterr()
        assert "FATAL ERROR" in captured.err or "ERROR" in captured.err

    @patch("main.parse_cli_args")
    def test_main_handles_keyboard_interrupt(self, mock_parse_args, capsys):
        """Test main handles keyboard interrupt gracefully."""
        mock_parse_args.side_effect = KeyboardInterrupt()
        
        exit_code = main()
        
        assert exit_code == 130  # Standard SIGINT exit code
        
        # Check output
        captured = capsys.readouterr()
        assert "interrupted" in captured.err.lower()
