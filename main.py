#!/usr/bin/env python3
"""
EquityInsight: AI-Powered Stock Analysis System

Main CLI entry point for running stock analysis with multi-agent workflow.
"""

# Disable ChromaDB telemetry BEFORE any imports to prevent PostHog errors
import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"

import sys
import logging
import json
from typing import Optional

from agent.config import (
    load_config,
    parse_cli_args,
    cli_args_to_dict,
    get_config_summary,
)
from agent.orchestrator import Orchestrator
from eval.benchmark_runner import BenchmarkRunner


def setup_logging(log_level: str = "INFO") -> None:
    """
    Configure logging with structured format.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
    """
    logging.basicConfig(
        level=getattr(logging, log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )
    
    # Suppress noisy third-party loggers
    logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)


def run_single_analysis(
    ticker: str,
    orchestrator: Orchestrator,
    eval_mode: bool = False,
    output_path: Optional[str] = None,
) -> int:
    """
    Run analysis for a single ticker.
    
    Args:
        ticker: Stock ticker symbol
        orchestrator: Orchestrator instance
        eval_mode: Whether to compute evaluation metrics
        output_path: Optional path to save results
        
    Returns:
        Exit code (0 for success, 1 for failure)
    """
    logger = logging.getLogger(__name__)
    
    try:
        logger.info(f"Starting analysis for ticker: {ticker}")
        
        # Execute analysis
        results = orchestrator.execute_analysis(ticker)
        
        # Print final analysis
        print("\n" + "=" * 80)
        print("FINAL ANALYSIS")
        print("=" * 80)
        print(results["final_analysis"])
        print("=" * 80 + "\n")
        
        # Compute evaluation metrics if requested
        if eval_mode:
            logger.info("Computing evaluation metrics...")
            
            runner = BenchmarkRunner()
            metrics = runner.evaluate_analysis(
                research_output=results["research"],
                initial_analysis=results["analysis"],
                final_analysis=results["final_analysis"],
                test_case_id=ticker,
            )
            
            print("\nEVALUATION METRICS")
            print("-" * 80)
            print(f"Faithfulness:     {metrics.faithfulness:.3f}")
            print(f"Tool Accuracy:    {metrics.tool_accuracy:.3f}")
            print(f"Reflection Gain:  {metrics.reflection_gain:.3f}")
            print("-" * 80 + "\n")
            
            # Add metrics to results
            results["metrics"] = {
                "faithfulness": metrics.faithfulness,
                "tool_accuracy": metrics.tool_accuracy,
                "reflection_gain": metrics.reflection_gain,
            }
        
        # Save results if output path provided
        if output_path:
            logger.info(f"Saving results to {output_path}")
            with open(output_path, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"Results saved to: {output_path}\n")
        
        logger.info("Analysis completed successfully")
        return 0
        
    except Exception as e:
        logger.error(f"Analysis failed: {str(e)}", exc_info=True)
        print(f"\nERROR: Analysis failed - {str(e)}\n", file=sys.stderr)
        return 1


def main() -> int:
    """
    Main entry point for EquityInsight CLI.
    
    Returns:
        Exit code (0 for success, 1 for failure)
    """
    try:
        # Parse command-line arguments
        args = parse_cli_args()
        
        # Convert CLI args to config overrides
        cli_overrides = cli_args_to_dict(args)
        
        # Load configuration
        config = load_config(cli_args=cli_overrides)
        
        # Setup logging
        setup_logging(config.log_level)
        logger = logging.getLogger(__name__)
        
        # Log configuration summary
        logger.info("EquityInsight starting...")
        config_summary = get_config_summary(config)
        logger.debug(f"Configuration: {config_summary}")
        
        # Initialize orchestrator
        logger.info("Initializing orchestrator...")
        orchestrator = Orchestrator(
            google_api_key=config.google_api_key,
            model_name=config.gemini_model,
            temperature=config.gemini_temperature,
        )
        
        # Run analysis
        exit_code = run_single_analysis(
            ticker=args.ticker,
            orchestrator=orchestrator,
            eval_mode=args.eval_mode,
            output_path=args.output,
        )
        
        return exit_code
        
    except KeyboardInterrupt:
        print("\n\nAnalysis interrupted by user.\n", file=sys.stderr)
        return 130  # Standard exit code for SIGINT
        
    except Exception as e:
        logging.error(f"Fatal error: {str(e)}", exc_info=True)
        print(f"\nFATAL ERROR: {str(e)}\n", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
