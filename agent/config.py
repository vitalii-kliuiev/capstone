"""
Configuration management for EquityInsight.

This module handles loading configuration from environment variables,
providing defaults, and supporting command-line overrides.
"""

import os
import argparse
from typing import Optional, Dict, Any
from dotenv import load_dotenv

from agent.models import SystemConfig


def load_config(
    env_file: Optional[str] = None,
    cli_args: Optional[Dict[str, Any]] = None,
) -> SystemConfig:
    """
    Load configuration from environment variables with optional overrides.
    
    Configuration priority (highest to lowest):
    1. CLI arguments (if provided)
    2. Environment variables
    3. Default values
    
    Args:
        env_file: Optional path to .env file (defaults to .env in current directory)
        cli_args: Optional dictionary of CLI argument overrides
        
    Returns:
        SystemConfig with loaded configuration
        
    Raises:
        ValueError: If required configuration is missing
    """
    # Load environment variables from .env file
    if env_file:
        load_dotenv(env_file)
    else:
        load_dotenv()  # Load from .env in current directory
    
    # Get configuration from environment with defaults
    google_api_key = os.getenv("GOOGLE_API_KEY", "")
    newsapi_key = os.getenv("NEWSAPI_KEY", "")
    vector_store_path = os.getenv("VECTOR_STORE_PATH", "./chroma_db")
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-pro")
    gemini_temperature = float(os.getenv("GEMINI_TEMPERATURE", "0.7"))
    chunk_size = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "100"))
    log_level = os.getenv("LOG_LEVEL", "INFO")
    
    # Apply CLI overrides if provided
    if cli_args:
        google_api_key = cli_args.get("google_api_key", google_api_key)
        newsapi_key = cli_args.get("newsapi_key", newsapi_key)
        vector_store_path = cli_args.get("vector_store_path", vector_store_path)
        gemini_model = cli_args.get("gemini_model", gemini_model)
        gemini_temperature = cli_args.get("gemini_temperature", gemini_temperature)
        chunk_size = cli_args.get("chunk_size", chunk_size)
        chunk_overlap = cli_args.get("chunk_overlap", chunk_overlap)
        log_level = cli_args.get("log_level", log_level)
    
    # Validate required configuration
    if not google_api_key or not google_api_key.strip():
        raise ValueError(
            "GOOGLE_API_KEY is required. "
            "Set it in environment variables or .env file."
        )
    
    # Create and validate SystemConfig
    config = SystemConfig(
        google_api_key=google_api_key,
        newsapi_key=newsapi_key,
        vector_store_path=vector_store_path,
        gemini_model=gemini_model,
        gemini_temperature=gemini_temperature,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        log_level=log_level,
    )
    
    return config


def parse_cli_args(args: Optional[list] = None) -> argparse.Namespace:
    """
    Parse command-line arguments.
    
    Args:
        args: Optional list of arguments (defaults to sys.argv)
        
    Returns:
        Parsed arguments namespace
    """
    parser = argparse.ArgumentParser(
        description="EquityInsight: AI-Powered Stock Analysis System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    # Required arguments
    parser.add_argument(
        "ticker",
        type=str,
        help="Stock ticker symbol (e.g., AAPL, MSFT)",
    )
    
    # Optional configuration overrides
    parser.add_argument(
        "--google-api-key",
        type=str,
        help="Google API key for Gemini Pro (overrides environment variable)",
    )
    
    parser.add_argument(
        "--newsapi-key",
        type=str,
        help="NewsAPI key for sentiment analysis (overrides environment variable)",
    )
    
    parser.add_argument(
        "--vector-store-path",
        type=str,
        help="Path to ChromaDB vector store (default: ./chroma_db)",
    )
    
    parser.add_argument(
        "--gemini-model",
        type=str,
        help="Gemini model name (default: gemini-pro)",
    )
    
    parser.add_argument(
        "--gemini-temperature",
        type=float,
        help="LLM temperature (default: 0.7)",
    )
    
    parser.add_argument(
        "--chunk-size",
        type=int,
        help="Text chunk size for vector store (default: 800)",
    )
    
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        help="Text chunk overlap (default: 100)",
    )
    
    parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)",
    )
    
    # Evaluation mode
    parser.add_argument(
        "--eval-mode",
        action="store_true",
        help="Run in evaluation mode (compute metrics)",
    )
    
    parser.add_argument(
        "--output",
        type=str,
        help="Output file path for results (JSON format)",
    )
    
    return parser.parse_args(args)


def cli_args_to_dict(args: argparse.Namespace) -> Dict[str, Any]:
    """
    Convert CLI arguments namespace to dictionary for config overrides.
    
    Args:
        args: Parsed arguments namespace
        
    Returns:
        Dictionary with non-None argument values
    """
    overrides = {}
    
    if args.google_api_key:
        overrides["google_api_key"] = args.google_api_key
    
    if args.newsapi_key:
        overrides["newsapi_key"] = args.newsapi_key
    
    if args.vector_store_path:
        overrides["vector_store_path"] = args.vector_store_path
    
    if args.gemini_model:
        overrides["gemini_model"] = args.gemini_model
    
    if args.gemini_temperature is not None:
        overrides["gemini_temperature"] = args.gemini_temperature
    
    if args.chunk_size is not None:
        overrides["chunk_size"] = args.chunk_size
    
    if args.chunk_overlap is not None:
        overrides["chunk_overlap"] = args.chunk_overlap
    
    if args.log_level:
        overrides["log_level"] = args.log_level
    
    return overrides


def sanitize_api_key(api_key: str, visible_chars: int = 4) -> str:
    """
    Sanitize API key for logging by showing only first few characters.
    
    Args:
        api_key: The API key to sanitize
        visible_chars: Number of characters to show (default: 4)
        
    Returns:
        Sanitized API key string
    """
    if not api_key:
        return "<empty>"
    
    if len(api_key) <= visible_chars:
        return "*" * len(api_key)
    
    return api_key[:visible_chars] + "*" * (len(api_key) - visible_chars)


def get_config_summary(config: SystemConfig) -> Dict[str, str]:
    """
    Get a summary of configuration with sanitized API keys.
    
    Args:
        config: SystemConfig instance
        
    Returns:
        Dictionary with configuration summary
    """
    return {
        "google_api_key": sanitize_api_key(config.google_api_key),
        "newsapi_key": sanitize_api_key(config.newsapi_key) if config.newsapi_key else "<not set>",
        "vector_store_path": config.vector_store_path,
        "gemini_model": config.gemini_model,
        "gemini_temperature": str(config.gemini_temperature),
        "chunk_size": str(config.chunk_size),
        "chunk_overlap": str(config.chunk_overlap),
        "log_level": config.log_level,
    }
