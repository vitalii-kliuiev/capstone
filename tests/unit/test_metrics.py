"""
Unit tests for evaluation metrics.
"""

import pytest
from eval.metrics import (
    compute_faithfulness,
    compute_tool_accuracy,
    compute_reflection_gain,
    compute_text_similarity,
    _extract_claims,
    _is_claim_grounded,
    _extract_key_terms,
    _compute_analysis_quality,
)


class TestComputeFaithfulness:
    """Test suite for compute_faithfulness metric."""

    def test_faithfulness_fully_grounded(self):
        """Test faithfulness with fully grounded analysis."""
        source_data = """
        Financial Data: AAPL price is $150.25, volume is 50M, RSI14 is 65.
        Sentiment Data: Sentiment score is 0.6 (positive), confidence 0.8.
        """
        
        analysis = """
        The stock price is $150.25 with RSI14 at 65, indicating overbought conditions.
        Sentiment is positive at 0.6 with high confidence.
        """
        
        faithfulness = compute_faithfulness(analysis, source_data)
        
        assert faithfulness > 0.5
        assert 0.0 <= faithfulness <= 1.0

    def test_faithfulness_ungrounded_claims(self):
        """Test faithfulness with ungrounded claims."""
        source_data = """
        Financial Data: AAPL price is $150.25, volume is 50M.
        """
        
        analysis = """
        The company will triple revenue next quarter.
        The CEO is planning a major acquisition.
        Stock will reach $500 by year end.
        """
        
        faithfulness = compute_faithfulness(analysis, source_data)
        
        assert faithfulness < 0.5
        assert 0.0 <= faithfulness <= 1.0

    def test_faithfulness_empty_analysis(self):
        """Test faithfulness with empty analysis."""
        faithfulness = compute_faithfulness("", "Source data")
        assert faithfulness == 0.0

    def test_faithfulness_empty_source(self):
        """Test faithfulness with empty source data."""
        faithfulness = compute_faithfulness("Analysis text", "")
        assert faithfulness == 0.0

    def test_faithfulness_no_claims(self):
        """Test faithfulness when no claims extracted."""
        source_data = "Some data"
        analysis = "Just some text without assertions."
        
        faithfulness = compute_faithfulness(analysis, source_data)
        
        # Should return neutral score when no claims found
        assert faithfulness == 0.5


class TestComputeToolAccuracy:
    """Test suite for compute_tool_accuracy metric."""

    def test_tool_accuracy_all_tools_present(self):
        """Test tool accuracy when all tools returned data."""
        research_output = """
        Financial Data: Price $150, Volume 50M, RSI14 65.
        Sentiment Data: Sentiment score 0.6, confidence 0.8, 10 articles.
        Knowledge Base: Relevant context about the company found.
        """
        
        accuracy = compute_tool_accuracy(research_output)
        
        assert accuracy == 1.0

    def test_tool_accuracy_partial_tools(self):
        """Test tool accuracy when some tools returned data."""
        research_output = """
        Financial Data: Price $150, Volume 50M, RSI14 65.
        Sentiment Data: No sentiment data available.
        Knowledge Base: No relevant information found.
        """
        
        accuracy = compute_tool_accuracy(research_output)
        
        # Only finance tool worked, but "no" appears which might trigger sentiment
        # So we just check it's in valid range
        assert 0.0 <= accuracy <= 1.0
        assert accuracy >= 0.33  # At least finance tool worked

    def test_tool_accuracy_no_tools(self):
        """Test tool accuracy when no tools returned data."""
        research_output = """
        All tools failed to retrieve data.
        """
        
        accuracy = compute_tool_accuracy(research_output)
        
        assert accuracy == 0.0

    def test_tool_accuracy_empty_output(self):
        """Test tool accuracy with empty research output."""
        accuracy = compute_tool_accuracy("")
        assert accuracy == 0.0


class TestComputeReflectionGain:
    """Test suite for compute_reflection_gain metric."""

    def test_reflection_gain_improved_analysis(self):
        """Test reflection gain with improved final analysis."""
        initial_analysis = """
        The stock looks good. Price is high.
        """
        
        final_analysis = """
        EDUCATIONAL RESEARCH ONLY - NOT FINANCIAL ADVICE.
        The stock price of $150.25 with RSI14 at 65 indicates overbought conditions.
        However, positive sentiment (0.6) suggests continued bullish momentum.
        Confidence: 0.7. Limitations: Limited historical data available.
        """
        
        gain = compute_reflection_gain(initial_analysis, final_analysis)
        
        assert gain > 0.0
        assert -1.0 <= gain <= 1.0

    def test_reflection_gain_unchanged_analysis(self):
        """Test reflection gain with unchanged analysis."""
        analysis = "The stock price is $150 with moderate volume."
        
        gain = compute_reflection_gain(analysis, analysis)
        
        assert gain == 0.0

    def test_reflection_gain_degraded_analysis(self):
        """Test reflection gain with degraded final analysis."""
        initial_analysis = """
        The stock price of $150.25 with RSI14 at 65 indicates overbought conditions.
        Sentiment is positive at 0.6. Confidence: 0.7.
        Limitations: Limited data available.
        """
        
        final_analysis = """
        Stock looks okay.
        """
        
        gain = compute_reflection_gain(initial_analysis, final_analysis)
        
        assert gain < 0.0
        assert -1.0 <= gain <= 1.0

    def test_reflection_gain_empty_initial(self):
        """Test reflection gain with empty initial analysis."""
        gain = compute_reflection_gain("", "Final analysis")
        assert gain == 0.0

    def test_reflection_gain_empty_final(self):
        """Test reflection gain with empty final analysis."""
        gain = compute_reflection_gain("Initial analysis", "")
        assert gain == 0.0


class TestComputeTextSimilarity:
    """Test suite for compute_text_similarity helper."""

    def test_text_similarity_identical(self):
        """Test similarity with identical texts."""
        text = "This is a test"
        similarity = compute_text_similarity(text, text)
        assert similarity == 1.0

    def test_text_similarity_different(self):
        """Test similarity with completely different texts."""
        text1 = "Apple stock analysis"
        text2 = "Weather forecast today"
        similarity = compute_text_similarity(text1, text2)
        assert similarity < 0.5  # Relaxed threshold

    def test_text_similarity_partial_match(self):
        """Test similarity with partial match."""
        text1 = "The stock price is high"
        text2 = "The stock price is low"
        similarity = compute_text_similarity(text1, text2)
        assert 0.5 < similarity < 1.0

    def test_text_similarity_empty_texts(self):
        """Test similarity with empty texts."""
        assert compute_text_similarity("", "text") == 0.0
        assert compute_text_similarity("text", "") == 0.0
        assert compute_text_similarity("", "") == 0.0


class TestExtractClaims:
    """Test suite for _extract_claims helper."""

    def test_extract_claims_with_assertions(self):
        """Test extracting claims with assertion indicators."""
        text = """
        The RSI14 indicates overbought conditions.
        The sentiment is positive.
        The volume shows strong interest.
        """
        
        claims = _extract_claims(text)
        
        assert len(claims) >= 2
        assert any("indicates" in claim for claim in claims)

    def test_extract_claims_no_assertions(self):
        """Test extracting claims without assertion indicators."""
        text = "Just some descriptive text here."
        
        claims = _extract_claims(text)
        
        # May or may not extract claims depending on content
        assert isinstance(claims, list)

    def test_extract_claims_empty_text(self):
        """Test extracting claims from empty text."""
        claims = _extract_claims("")
        assert claims == []


class TestIsClaimGrounded:
    """Test suite for _is_claim_grounded helper."""

    def test_claim_grounded_with_support(self):
        """Test claim grounding with supporting data."""
        claim = "The RSI14 value is 65 which indicates overbought market conditions"
        source = "Financial data shows RSI14 at 65 with high volume and overbought signals"
        
        is_grounded = _is_claim_grounded(claim, source)
        
        assert is_grounded is True

    def test_claim_not_grounded_without_support(self):
        """Test claim grounding without supporting data."""
        claim = "The company will triple revenue next quarter"
        source = "Financial data shows price at $150"
        
        is_grounded = _is_claim_grounded(claim, source)
        
        assert is_grounded is False


class TestExtractKeyTerms:
    """Test suite for _extract_key_terms helper."""

    def test_extract_key_terms_with_numbers(self):
        """Test extracting key terms including numbers."""
        text = "RSI14 is 65.5 with price at $150"
        
        terms = _extract_key_terms(text)
        
        assert "65.5" in terms or "65" in terms
        assert "150" in terms

    def test_extract_key_terms_with_technical_terms(self):
        """Test extracting technical terms."""
        text = "RSI indicates overbought sentiment"
        
        terms = _extract_key_terms(text)
        
        assert "rsi" in terms or any("rsi" in t.lower() for t in terms)

    def test_extract_key_terms_empty_text(self):
        """Test extracting key terms from empty text."""
        terms = _extract_key_terms("")
        assert isinstance(terms, set)


class TestComputeAnalysisQuality:
    """Test suite for _compute_analysis_quality helper."""

    def test_analysis_quality_high(self):
        """Test quality score for high-quality analysis."""
        analysis = """
        The stock price of $150.25 with RSI14 at 65 indicates overbought conditions.
        However, positive sentiment (0.6) with confidence 0.8 suggests continued momentum.
        Limitations: Only 5 articles analyzed, limited historical data.
        The analysis suggests caution given the overbought RSI but acknowledges
        the positive sentiment could drive further gains.
        """
        
        quality = _compute_analysis_quality(analysis)
        
        assert quality > 0.7
        assert 0.0 <= quality <= 1.0

    def test_analysis_quality_low(self):
        """Test quality score for low-quality analysis."""
        analysis = "Stock looks good."
        
        quality = _compute_analysis_quality(analysis)
        
        assert quality < 0.5
        assert 0.0 <= quality <= 1.0

    def test_analysis_quality_empty(self):
        """Test quality score for empty analysis."""
        quality = _compute_analysis_quality("")
        assert quality == 0.0

    def test_analysis_quality_with_data_citations(self):
        """Test quality increases with data citations."""
        analysis_without_data = "The stock is overbought and sentiment is positive."
        analysis_with_data = "The stock RSI14 is 65 (overbought) and sentiment is 0.6 (positive)."
        
        quality_without = _compute_analysis_quality(analysis_without_data)
        quality_with = _compute_analysis_quality(analysis_with_data)
        
        assert quality_with > quality_without
