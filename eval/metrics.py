"""
Evaluation metrics for EquityInsight analysis quality assessment.

This module implements three key metrics:
1. Faithfulness: How well conclusions are grounded in source data
2. Tool Accuracy: Correctness of tool invocations and data retrieval
3. Reflection Gain: Improvement from initial to final analysis
"""

import re
from typing import List, Set
from difflib import SequenceMatcher


def compute_faithfulness(
    analysis: str,
    source_data: str,
) -> float:
    """
    Compute faithfulness metric measuring how well conclusions are grounded in source data.
    
    This metric measures the proportion of claims in the analysis that can be
    traced back to the source data. Higher scores indicate better grounding.
    
    Args:
        analysis: The analysis text containing conclusions
        source_data: The source research data
        
    Returns:
        Faithfulness score in range [0.0, 1.0]
        
    Algorithm:
    1. Extract claims from analysis (sentences with strong assertions)
    2. For each claim, check if supporting evidence exists in source data
    3. Return proportion of grounded claims
    """
    if not analysis or not analysis.strip():
        return 0.0
    
    if not source_data or not source_data.strip():
        return 0.0
    
    # Extract claims from analysis
    claims = _extract_claims(analysis)
    
    if not claims:
        # No claims found, return neutral score
        return 0.5
    
    # Check each claim for grounding in source data
    grounded_count = 0
    for claim in claims:
        if _is_claim_grounded(claim, source_data):
            grounded_count += 1
    
    # Return proportion of grounded claims
    faithfulness = grounded_count / len(claims)
    return round(faithfulness, 3)


def compute_tool_accuracy(
    research_output: str,
) -> float:
    """
    Compute tool accuracy metric measuring correct tool usage.
    
    This metric measures whether all expected tools were invoked and
    returned valid data. Higher scores indicate better tool usage.
    
    Args:
        research_output: The research output containing tool results
        
    Returns:
        Tool accuracy score in range [0.0, 1.0]
        
    Algorithm:
    1. Check for presence of financial data (OHLCV, RSI14)
    2. Check for presence of sentiment data (score, confidence)
    3. Check for presence of vector store results
    4. Return proportion of tools that returned valid data
    """
    if not research_output or not research_output.strip():
        return 0.0
    
    research_lower = research_output.lower()
    
    # Check for financial data indicators
    has_financial_data = any([
        "price" in research_lower,
        "volume" in research_lower,
        "rsi" in research_lower,
        "ohlc" in research_lower,
        "close" in research_lower,
    ])
    
    # Check for sentiment data indicators
    has_sentiment_data = any([
        "sentiment" in research_lower,
        "positive" in research_lower or "negative" in research_lower,
        "confidence" in research_lower,
        "articles" in research_lower or "news" in research_lower,
    ])
    
    # Check for vector store indicators
    has_vector_data = any([
        "knowledge base" in research_lower,
        "context" in research_lower,
        "relevant information" in research_lower,
        "vector store" in research_lower,
    ])
    
    # Count successful tools
    successful_tools = sum([
        has_financial_data,
        has_sentiment_data,
        has_vector_data,
    ])
    
    # Return proportion of successful tools
    tool_accuracy = successful_tools / 3.0
    return round(tool_accuracy, 3)


def compute_reflection_gain(
    initial_analysis: str,
    final_analysis: str,
) -> float:
    """
    Compute reflection gain metric measuring improvement from initial to final analysis.
    
    This metric measures the quality improvement achieved through the
    audit-correction reflection loop. Positive values indicate improvement.
    
    Args:
        initial_analysis: The initial analysis before audit
        final_analysis: The final analysis after audit and correction
        
    Returns:
        Reflection gain score in range [-1.0, 1.0]
        - Positive: Final analysis is better
        - Zero: No change
        - Negative: Final analysis is worse
        
    Algorithm:
    1. Compute quality indicators for initial analysis
    2. Compute quality indicators for final analysis
    3. Return normalized difference
    """
    if not initial_analysis or not initial_analysis.strip():
        return 0.0
    
    if not final_analysis or not final_analysis.strip():
        return 0.0
    
    # Compute quality scores for both analyses
    initial_quality = _compute_analysis_quality(initial_analysis)
    final_quality = _compute_analysis_quality(final_analysis)
    
    # Compute gain (difference in quality)
    gain = final_quality - initial_quality
    
    # Normalize to [-1.0, 1.0] range
    reflection_gain = max(-1.0, min(1.0, gain))
    return round(reflection_gain, 3)


# Helper functions

def _extract_claims(text: str) -> List[str]:
    """
    Extract claims from analysis text.
    
    Claims are sentences that contain strong assertions or conclusions.
    
    Args:
        text: The analysis text
        
    Returns:
        List of claim sentences
    """
    # Split into sentences
    sentences = re.split(r'[.!?]+', text)
    
    # Filter for sentences with assertion indicators
    assertion_indicators = [
        "indicates", "suggests", "shows", "demonstrates",
        "is", "are", "has", "have",
        "should", "could", "would", "may", "might",
        "likely", "unlikely", "probable",
        "bullish", "bearish", "overbought", "oversold",
    ]
    
    claims = []
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        
        sentence_lower = sentence.lower()
        
        # Check if sentence contains assertion indicators
        if any(indicator in sentence_lower for indicator in assertion_indicators):
            claims.append(sentence)
    
    return claims


def _is_claim_grounded(claim: str, source_data: str) -> bool:
    """
    Check if a claim is grounded in source data.
    
    A claim is considered grounded if key terms from the claim
    appear in the source data with sufficient similarity.
    
    Args:
        claim: The claim to check
        source_data: The source data
        
    Returns:
        True if claim is grounded, False otherwise
    """
    # Extract key terms from claim (nouns, numbers, technical terms)
    key_terms = _extract_key_terms(claim)
    
    if not key_terms:
        return False
    
    source_lower = source_data.lower()
    
    # Check how many key terms appear in source data
    grounded_terms = 0
    for term in key_terms:
        if term.lower() in source_lower:
            grounded_terms += 1
    
    # Claim is grounded if majority of key terms are in source
    grounding_threshold = 0.5
    return (grounded_terms / len(key_terms)) >= grounding_threshold


def _extract_key_terms(text: str) -> Set[str]:
    """
    Extract key terms from text.
    
    Key terms include:
    - Numbers (prices, percentages, RSI values)
    - Technical terms (RSI, sentiment, volume, etc.)
    - Stock-related terms
    
    Args:
        text: The text to extract terms from
        
    Returns:
        Set of key terms
    """
    key_terms = set()
    
    # Extract numbers
    numbers = re.findall(r'\b\d+\.?\d*\b', text)
    key_terms.update(numbers)
    
    # Extract technical terms (capitalized or specific keywords)
    technical_terms = [
        "rsi", "rsi14", "volume", "price", "sentiment",
        "overbought", "oversold", "bullish", "bearish",
        "confidence", "articles", "news", "data",
    ]
    
    text_lower = text.lower()
    for term in technical_terms:
        if term in text_lower:
            key_terms.add(term)
    
    # Extract words that are likely important (longer words, capitalized)
    words = re.findall(r'\b[A-Z][a-z]+\b|\b[a-z]{5,}\b', text)
    key_terms.update(words[:5])  # Limit to top 5 words
    
    return key_terms


def _compute_analysis_quality(analysis: str) -> float:
    """
    Compute quality score for an analysis.
    
    Quality indicators:
    - Presence of data citations (numbers, specific values)
    - Presence of limitations/caveats
    - Presence of confidence indicators
    - Length and detail
    
    Args:
        analysis: The analysis text
        
    Returns:
        Quality score in range [0.0, 1.0]
    """
    if not analysis or not analysis.strip():
        return 0.0
    
    analysis_lower = analysis.lower()
    score = 0.0
    
    # Check for data citations (numbers)
    numbers = re.findall(r'\b\d+\.?\d*\b', analysis)
    if len(numbers) >= 3:
        score += 0.25
    elif len(numbers) >= 1:
        score += 0.15
    
    # Check for limitations/caveats
    limitation_indicators = [
        "limitation", "caveat", "however", "but", "although",
        "may not", "might not", "could be", "uncertain",
    ]
    if any(indicator in analysis_lower for indicator in limitation_indicators):
        score += 0.25
    
    # Check for confidence indicators
    confidence_indicators = [
        "confidence", "likely", "probable", "suggests",
        "indicates", "appears", "seems",
    ]
    if any(indicator in analysis_lower for indicator in confidence_indicators):
        score += 0.25
    
    # Check for length and detail (longer is generally better)
    word_count = len(analysis.split())
    if word_count >= 100:
        score += 0.25
    elif word_count >= 50:
        score += 0.15
    
    return min(1.0, score)


def compute_text_similarity(text1: str, text2: str) -> float:
    """
    Compute similarity between two texts using sequence matching.
    
    Args:
        text1: First text
        text2: Second text
        
    Returns:
        Similarity score in range [0.0, 1.0]
    """
    if not text1 or not text2:
        return 0.0
    
    # Use SequenceMatcher for similarity
    similarity = SequenceMatcher(None, text1.lower(), text2.lower()).ratio()
    return round(similarity, 3)
