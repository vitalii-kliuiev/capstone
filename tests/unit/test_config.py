"""
Unit tests for configuration management.
"""

import pytest
import os
from unittest.mock import patch, Mock
import tempfile

from agent.config import (
    load_config,
    parse_cli_args,
    cli_args_to_dict,
    sanitize_api_key,
    get_config_summary,
)
from agent.models import SystemConfig


class TestLoadConfig:
    """Test suite for load_config function."""

    @patch.dict(os.environ, {
        "GOOGLE_API_KEY": "test-google-key",
        "NEWSAPI_KEY": "test-news-key",
    }, clear=True)
    def test_load_config_from_environment(self):
        """Test load_config loads from environment variables."""
        config = load_config()
        
        assert config.google_api_key == "test-google-key"
        assert config.newsapi_key == "test-news-key"
        assert config.gemini_model == "gemini-pro"  # Default
        assert config.gemini_temperature == 0.7  # Default

    @patch.dict(os.environ, {}, clear=True)
    def test_load_config_missing_google_api_key_raises_error(self):
        """Test load_config raises error when GOOGLE_API_KEY is missing."""
        with pytest.raises(ValueError) as exc_info:
            load_config()
        
        assert "GOOGLE_API_KEY is required" in str(exc_info.value)

    @patch.dict(os.environ, {
        "GOOGLE_API_KEY": "test-key",
        "GEMINI_MODEL": "gemini-1.5-pro",
        "GEMINI_TEMPERATURE": "0.5",
        "CHUNK_SIZE": "1000",
        "LOG_LEVEL": "DEBUG",
    }, clear=True)
    def test_load_config_with_custom_values(self):
        """Test load_config with custom environment values."""
        config = load_config()
        
        assert config.gemini_model == "gemini-1.5-pro"
        assert config.gemini_temperature == 0.5
        assert config.chunk_size == 1000
        assert config.log_level == "DEBUG"

    @patch.dict(os.environ, {
        "GOOGLE_API_KEY": "test-key",
    }, clear=True)
    def test_load_config_with_cli_overrides(self):
        """Test load_config with CLI argument overrides."""
        cli_args = {
            "gemini_model": "gemini-1.5-flash",
            "gemini_temperature": 0.9,
            "log_level": "WARNING",
        }
        
        config = load_config(cli_args=cli_args)
        
        assert config.gemini_model == "gemini-1.5-flash"
        assert config.gemini_temperature == 0.9
        assert config.log_level == "WARNING"

    @patch.dict(os.environ, {
        "GOOGLE_API_KEY": "env-key",
    }, clear=True)
    def test_load_config_cli_overrides_environment(self):
        """Test CLI arguments override environment variables."""
        cli_args = {
            "google_api_key": "cli-key",
        }
        
        config = load_config(cli_args=cli_args)
        
        assert config.google_api_key == "cli-key"

    def test_load_config_with_env_file(self):
        """Test load_config loads from .env file."""
        # Create temporary .env file
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.env') as f:
            f.write("GOOGLE_API_KEY=file-key\n")
            f.write("GEMINI_MODEL=gemini-custom\n")
            env_file_path = f.name
        
        try:
            config = load_config(env_file=env_file_path)
            
            assert config.google_api_key == "file-key"
            assert config.gemini_model == "gemini-custom"
            
        finally:
            os.remove(env_file_path)


class TestParseCliArgs:
    """Test suite for parse_cli_args function."""

    def test_parse_cli_args_with_ticker_only(self):
        """Test parse_cli_args with only required ticker argument."""
        args = parse_cli_args(["AAPL"])
        
        assert args.ticker == "AAPL"
        assert args.google_api_key is None
        assert args.eval_mode is False

    def test_parse_cli_args_with_all_options(self):
        """Test parse_cli_args with all optional arguments."""
        args = parse_cli_args([
            "AAPL",
            "--google-api-key", "test-key",
            "--newsapi-key", "news-key",
            "--gemini-model", "gemini-1.5-pro",
            "--gemini-temperature", "0.5",
            "--chunk-size", "1000",
            "--log-level", "DEBUG",
            "--eval-mode",
            "--output", "results.json",
        ])
        
        assert args.ticker == "AAPL"
        assert args.google_api_key == "test-key"
        assert args.newsapi_key == "news-key"
        assert args.gemini_model == "gemini-1.5-pro"
        assert args.gemini_temperature == 0.5
        assert args.chunk_size == 1000
        assert args.log_level == "DEBUG"
        assert args.eval_mode is True
        assert args.output == "results.json"

    def test_parse_cli_args_eval_mode_flag(self):
        """Test parse_cli_args with eval-mode flag."""
        args = parse_cli_args(["AAPL", "--eval-mode"])
        
        assert args.eval_mode is True

    def test_parse_cli_args_invalid_log_level_raises_error(self):
        """Test parse_cli_args raises error for invalid log level."""
        with pytest.raises(SystemExit):
            parse_cli_args(["AAPL", "--log-level", "INVALID"])


class TestCliArgsToDict:
    """Test suite for cli_args_to_dict function."""

    def test_cli_args_to_dict_with_values(self):
        """Test cli_args_to_dict converts arguments to dictionary."""
        args = Mock()
        args.google_api_key = "test-key"
        args.newsapi_key = "news-key"
        args.vector_store_path = "./db"
        args.gemini_model = "gemini-1.5-pro"
        args.gemini_temperature = 0.5
        args.chunk_size = 1000
        args.chunk_overlap = 50
        args.log_level = "DEBUG"
        
        result = cli_args_to_dict(args)
        
        assert result["google_api_key"] == "test-key"
        assert result["newsapi_key"] == "news-key"
        assert result["gemini_model"] == "gemini-1.5-pro"
        assert result["gemini_temperature"] == 0.5
        assert result["chunk_size"] == 1000
        assert result["log_level"] == "DEBUG"

    def test_cli_args_to_dict_with_none_values(self):
        """Test cli_args_to_dict excludes None values."""
        args = Mock()
        args.google_api_key = None
        args.newsapi_key = None
        args.vector_store_path = None
        args.gemini_model = None
        args.gemini_temperature = None
        args.chunk_size = None
        args.chunk_overlap = None
        args.log_level = None
        
        result = cli_args_to_dict(args)
        
        assert result == {}

    def test_cli_args_to_dict_with_mixed_values(self):
        """Test cli_args_to_dict with mix of None and actual values."""
        args = Mock()
        args.google_api_key = "test-key"
        args.newsapi_key = None
        args.vector_store_path = None
        args.gemini_model = "gemini-1.5-pro"
        args.gemini_temperature = None
        args.chunk_size = None
        args.chunk_overlap = None
        args.log_level = None
        
        result = cli_args_to_dict(args)
        
        assert result == {
            "google_api_key": "test-key",
            "gemini_model": "gemini-1.5-pro",
        }


class TestSanitizeApiKey:
    """Test suite for sanitize_api_key function."""

    def test_sanitize_api_key_default_visible_chars(self):
        """Test sanitize_api_key with default visible characters."""
        api_key = "abcdefghijklmnop"
        sanitized = sanitize_api_key(api_key)
        
        assert sanitized == "abcd************"
        assert len(sanitized) == len(api_key)

    def test_sanitize_api_key_custom_visible_chars(self):
        """Test sanitize_api_key with custom visible characters."""
        api_key = "abcdefghijklmnop"
        sanitized = sanitize_api_key(api_key, visible_chars=6)
        
        assert sanitized == "abcdef**********"

    def test_sanitize_api_key_short_key(self):
        """Test sanitize_api_key with key shorter than visible chars."""
        api_key = "abc"
        sanitized = sanitize_api_key(api_key, visible_chars=4)
        
        assert sanitized == "***"

    def test_sanitize_api_key_empty_key(self):
        """Test sanitize_api_key with empty key."""
        sanitized = sanitize_api_key("")
        
        assert sanitized == "<empty>"


class TestGetConfigSummary:
    """Test suite for get_config_summary function."""

    def test_get_config_summary_with_all_values(self):
        """Test get_config_summary with complete configuration."""
        config = SystemConfig(
            google_api_key="google-key-12345",
            newsapi_key="news-key-67890",
            vector_store_path="./chroma_db",
            gemini_model="gemini-1.5-pro",
            gemini_temperature=0.7,
            chunk_size=800,
            chunk_overlap=100,
            log_level="INFO",
        )
        
        summary = get_config_summary(config)
        
        assert summary["google_api_key"] == "goog************"
        assert summary["newsapi_key"] == "news**********"
        assert summary["vector_store_path"] == "./chroma_db"
        assert summary["gemini_model"] == "gemini-1.5-pro"
        assert summary["gemini_temperature"] == "0.7"
        assert summary["log_level"] == "INFO"

    def test_get_config_summary_without_newsapi_key(self):
        """Test get_config_summary without NewsAPI key."""
        config = SystemConfig(
            google_api_key="google-key-12345",
            newsapi_key="",
            vector_store_path="./chroma_db",
        )
        
        summary = get_config_summary(config)
        
        assert summary["newsapi_key"] == "<not set>"

    def test_get_config_summary_sanitizes_keys(self):
        """Test get_config_summary sanitizes API keys."""
        config = SystemConfig(
            google_api_key="secret-key-123",
            newsapi_key="another-secret-456",
        )
        
        summary = get_config_summary(config)
        
        # Keys should be sanitized
        assert "secret" not in summary["google_api_key"]
        assert "another" not in summary["newsapi_key"]
        assert "*" in summary["google_api_key"]
        assert "*" in summary["newsapi_key"]
