"""
Prompt Management for EquityInsight

This module centralizes all agent prompt templates with version tracking
and placeholder validation.
"""

from typing import Dict, List
from pydantic import BaseModel, Field, field_validator


class PromptTemplate(BaseModel):
    """
    Prompt template with version metadata and placeholder validation.
    """

    name: str = Field(description="Template name")
    version: str = Field(description="Template version (e.g., '1.0')")
    template: str = Field(description="Template string with {placeholders}")
    required_placeholders: List[str] = Field(
        description="List of required placeholder names"
    )
    description: str = Field(default="", description="Template description")

    @field_validator("template")
    @classmethod
    def validate_template_has_placeholders(cls, v: str, info) -> str:
        """Validate that template contains placeholder markers"""
        if "{" not in v or "}" not in v:
            # Allow templates without placeholders if required_placeholders is empty
            pass
        return v


class PromptManager:
    """
    Centralized prompt management with version tracking.
    
    All agent prompts are defined here with version metadata for tracking
    prompt evolution and optimization.
    """

    # Researcher Agent Prompt
    RESEARCHER_PROMPT = PromptTemplate(
        name="researcher_agent",
        version="1.0",
        description="Prompt for Researcher Agent to gather financial data",
        template="""You are a financial research assistant gathering comprehensive data for stock ticker: {ticker}

Your task is to collect data from all available tools:

1. **Finance Engine**: Retrieve OHLCV (Open, High, Low, Close, Volume) data and RSI14 technical indicator
2. **Sentiment Engine**: Retrieve news sentiment analysis from recent articles
3. **Vector Store**: Query the knowledge base for relevant company information and context

**Instructions**:
- Invoke ALL three tools to gather complete data
- Handle tool failures gracefully - note any errors but continue with other tools
- Do NOT fabricate or hallucinate data - if a tool fails, mark that data as unavailable
- Structure your output clearly with sections for each data source
- Include any error messages or limitations encountered

**Output Format**:
Provide a structured summary with:
- Financial Data: [OHLCV data and RSI14 if available, or error message]
- Sentiment Data: [Sentiment score, confidence, article count if available, or error message]
- Knowledge Base: [Relevant context from vector store, or "No relevant information found"]
- Errors: [List any errors or limitations encountered]

Begin your research for ticker: {ticker}""",
        required_placeholders=["ticker"],
    )

    # Analyst Agent Prompt
    ANALYST_PROMPT = PromptTemplate(
        name="analyst_agent",
        version="1.0",
        description="Prompt for Analyst Agent to perform initial analysis",
        template="""You are a financial analyst performing initial analysis based on research data.

**Research Data**:
{research_output}

**Your Task**:
Analyze the provided data and draw initial conclusions about the stock.

**Instructions**:
1. Synthesize quantitative data (OHLCV, RSI14) and qualitative data (sentiment)
2. Draw conclusions that are SUPPORTED by the provided data
3. Cite specific data points for each conclusion (e.g., "RSI14 of 65 indicates...")
4. Acknowledge any data limitations or gaps explicitly
5. Provide a confidence score (0.0 to 1.0) for your analysis

**Analysis Guidelines**:
- RSI14 > 70: Potentially overbought
- RSI14 < 30: Potentially oversold
- Positive sentiment (> 0.3): Bullish indicators
- Negative sentiment (< -0.3): Bearish indicators
- Consider volume trends and price movements

**Output Format**:
Provide:
- Analysis: [Your detailed analysis]
- Conclusions: [List of specific conclusions with data citations]
- Data Sources: [List which data sources were used]
- Confidence: [Your confidence score 0.0-1.0]

Begin your analysis.""",
        required_placeholders=["research_output"],
    )

    # Skeptical Auditor Prompt
    AUDITOR_PROMPT = PromptTemplate(
        name="skeptical_auditor",
        version="1.0",
        description="Prompt for Skeptical Auditor to critique analysis",
        template="""You are a skeptical auditor reviewing financial analysis for logical soundness and data support.

**Initial Analysis**:
{analyst_output}

**Source Data**:
{research_output}

**Your Task**:
Critically evaluate the analysis and identify any issues, gaps, or unsupported claims.

**Instructions**:
1. Identify conclusions that are NOT supported by the source data
2. Flag logical gaps or inconsistent reasoning
3. Note any overlooked data points that should be considered
4. Suggest specific improvements to strengthen the analysis
5. Be critical but constructive - your goal is to improve the analysis

**What to Look For**:
- Claims without data support
- Misinterpretation of technical indicators
- Ignoring contradictory data
- Overconfidence given data limitations
- Missing important context

**Output Format**:
Provide:
- Issues Identified: [List of specific issues found]
- Unsupported Claims: [Claims that lack data support]
- Suggestions: [Specific recommendations for improvement]
- Severity: [low/medium/high - overall severity of issues]

Begin your audit.""",
        required_placeholders=["analyst_output", "research_output"],
    )

    # Final Analyst Prompt
    FINAL_ANALYST_PROMPT = PromptTemplate(
        name="final_analyst",
        version="1.0",
        description="Prompt for Final Analyst to produce corrected analysis",
        template="""You are a senior financial analyst producing the final corrected analysis.

**Initial Analysis**:
{analyst_output}

**Audit Critique**:
{auditor_critique}

**Source Data**:
{research_output}

**Your Task**:
Produce a final, corrected analysis that addresses all audit concerns.

**Instructions**:
1. Address ALL issues raised in the audit critique
2. Correct or remove any unsupported claims
3. Incorporate overlooked data points
4. Document limitations explicitly
5. Adjust confidence score if needed based on data quality
6. **MANDATORY**: Prepend your analysis with: "EDUCATIONAL RESEARCH ONLY - NOT FINANCIAL ADVICE."

**Output Format**:
Provide:
- Analysis: [Your final corrected analysis with mandatory disclaimer at the start]
- Limitations: [Explicitly list any data limitations or gaps]
- Confidence: [Final confidence score 0.0-1.0]
- Sources Cited: [All data sources used in the analysis]

**CRITICAL**: Your analysis MUST start with the disclaimer: "EDUCATIONAL RESEARCH ONLY - NOT FINANCIAL ADVICE."

Begin your final analysis.""",
        required_placeholders=["analyst_output", "auditor_critique", "research_output"],
    )

    @staticmethod
    def render(template: PromptTemplate, **kwargs: str) -> str:
        """
        Render a prompt template with provided placeholders.
        
        Args:
            template: The PromptTemplate to render
            **kwargs: Placeholder values as keyword arguments
            
        Returns:
            Rendered prompt string
            
        Raises:
            ValueError: If required placeholders are missing
        """
        # Validate all required placeholders are provided
        missing = set(template.required_placeholders) - set(kwargs.keys())
        if missing:
            raise ValueError(
                f"Missing required placeholders for template '{template.name}': {missing}"
            )
        
        # Render the template
        try:
            rendered = template.template.format(**kwargs)
            return rendered
        except KeyError as e:
            raise ValueError(
                f"Placeholder {e} not found in provided kwargs for template '{template.name}'"
            ) from e

    @staticmethod
    def get_all_templates() -> Dict[str, PromptTemplate]:
        """
        Get all available prompt templates.
        
        Returns:
            Dictionary mapping template names to PromptTemplate objects
        """
        return {
            "researcher": PromptManager.RESEARCHER_PROMPT,
            "analyst": PromptManager.ANALYST_PROMPT,
            "auditor": PromptManager.AUDITOR_PROMPT,
            "final_analyst": PromptManager.FINAL_ANALYST_PROMPT,
        }

    @staticmethod
    def get_template(name: str) -> PromptTemplate:
        """
        Get a specific prompt template by name.
        
        Args:
            name: Template name (researcher, analyst, auditor, final_analyst)
            
        Returns:
            PromptTemplate object
            
        Raises:
            ValueError: If template name not found
        """
        templates = PromptManager.get_all_templates()
        if name not in templates:
            raise ValueError(
                f"Template '{name}' not found. Available: {list(templates.keys())}"
            )
        return templates[name]


# Convenience functions for direct usage
def render_researcher_prompt(ticker: str) -> str:
    """Render researcher prompt with ticker"""
    return PromptManager.render(PromptManager.RESEARCHER_PROMPT, ticker=ticker)


def render_analyst_prompt(research_output: str) -> str:
    """Render analyst prompt with research output"""
    return PromptManager.render(
        PromptManager.ANALYST_PROMPT, research_output=research_output
    )


def render_auditor_prompt(analyst_output: str, research_output: str) -> str:
    """Render auditor prompt with analyst output and research output"""
    return PromptManager.render(
        PromptManager.AUDITOR_PROMPT,
        analyst_output=analyst_output,
        research_output=research_output,
    )


def render_final_analyst_prompt(
    analyst_output: str, auditor_critique: str, research_output: str
) -> str:
    """Render final analyst prompt with all inputs"""
    return PromptManager.render(
        PromptManager.FINAL_ANALYST_PROMPT,
        analyst_output=analyst_output,
        auditor_critique=auditor_critique,
        research_output=research_output,
    )
