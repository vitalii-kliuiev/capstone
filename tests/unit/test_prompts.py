"""
Unit tests for Prompt Management
"""

import pytest
from pydantic import ValidationError

from agent.prompts import (
    PromptTemplate,
    PromptManager,
    render_researcher_prompt,
    render_analyst_prompt,
    render_auditor_prompt,
    render_final_analyst_prompt,
)


class TestPromptTemplate:
    """Tests for PromptTemplate model"""

    def test_valid_prompt_template(self) -> None:
        """Test creating valid prompt template"""
        template = PromptTemplate(
            name="test_template",
            version="1.0",
            template="Hello {name}!",
            required_placeholders=["name"],
            description="Test template",
        )
        
        assert template.name == "test_template"
        assert template.version == "1.0"
        assert "name" in template.required_placeholders

    def test_prompt_template_without_description(self) -> None:
        """Test prompt template with default description"""
        template = PromptTemplate(
            name="test",
            version="1.0",
            template="Test {value}",
            required_placeholders=["value"],
        )
        
        assert template.description == ""

    def test_prompt_template_with_multiple_placeholders(self) -> None:
        """Test template with multiple placeholders"""
        template = PromptTemplate(
            name="multi",
            version="1.0",
            template="Hello {name}, you are {age} years old",
            required_placeholders=["name", "age"],
        )
        
        assert len(template.required_placeholders) == 2
        assert "name" in template.required_placeholders
        assert "age" in template.required_placeholders


class TestPromptManager:
    """Tests for PromptManager class"""

    def test_researcher_prompt_exists(self) -> None:
        """Test that researcher prompt is defined"""
        assert PromptManager.RESEARCHER_PROMPT is not None
        assert PromptManager.RESEARCHER_PROMPT.name == "researcher_agent"
        assert PromptManager.RESEARCHER_PROMPT.version == "1.0"

    def test_analyst_prompt_exists(self) -> None:
        """Test that analyst prompt is defined"""
        assert PromptManager.ANALYST_PROMPT is not None
        assert PromptManager.ANALYST_PROMPT.name == "analyst_agent"
        assert PromptManager.ANALYST_PROMPT.version == "1.0"

    def test_auditor_prompt_exists(self) -> None:
        """Test that auditor prompt is defined"""
        assert PromptManager.AUDITOR_PROMPT is not None
        assert PromptManager.AUDITOR_PROMPT.name == "skeptical_auditor"
        assert PromptManager.AUDITOR_PROMPT.version == "1.0"

    def test_final_analyst_prompt_exists(self) -> None:
        """Test that final analyst prompt is defined"""
        assert PromptManager.FINAL_ANALYST_PROMPT is not None
        assert PromptManager.FINAL_ANALYST_PROMPT.name == "final_analyst"
        assert PromptManager.FINAL_ANALYST_PROMPT.version == "1.0"

    def test_all_prompts_have_version_metadata(self) -> None:
        """Test that all prompts have version metadata"""
        templates = PromptManager.get_all_templates()
        
        for name, template in templates.items():
            assert template.version is not None
            assert template.version != ""
            assert template.name is not None

    def test_researcher_prompt_has_required_placeholders(self) -> None:
        """Test researcher prompt has correct placeholders"""
        template = PromptManager.RESEARCHER_PROMPT
        assert "ticker" in template.required_placeholders

    def test_analyst_prompt_has_required_placeholders(self) -> None:
        """Test analyst prompt has correct placeholders"""
        template = PromptManager.ANALYST_PROMPT
        assert "research_output" in template.required_placeholders

    def test_auditor_prompt_has_required_placeholders(self) -> None:
        """Test auditor prompt has correct placeholders"""
        template = PromptManager.AUDITOR_PROMPT
        assert "analyst_output" in template.required_placeholders
        assert "research_output" in template.required_placeholders

    def test_final_analyst_prompt_has_required_placeholders(self) -> None:
        """Test final analyst prompt has correct placeholders"""
        template = PromptManager.FINAL_ANALYST_PROMPT
        assert "analyst_output" in template.required_placeholders
        assert "auditor_critique" in template.required_placeholders
        assert "research_output" in template.required_placeholders

    def test_render_with_valid_placeholders(self) -> None:
        """Test rendering template with valid placeholders"""
        template = PromptTemplate(
            name="test",
            version="1.0",
            template="Hello {name}!",
            required_placeholders=["name"],
        )
        
        rendered = PromptManager.render(template, name="Alice")
        
        assert "Alice" in rendered
        assert "{name}" not in rendered

    def test_render_with_missing_placeholder_raises_error(self) -> None:
        """Test that missing placeholder raises error"""
        template = PromptTemplate(
            name="test",
            version="1.0",
            template="Hello {name}!",
            required_placeholders=["name"],
        )
        
        with pytest.raises(ValueError) as exc_info:
            PromptManager.render(template)
        
        assert "Missing required placeholders" in str(exc_info.value)
        assert "name" in str(exc_info.value)

    def test_render_with_multiple_placeholders(self) -> None:
        """Test rendering with multiple placeholders"""
        template = PromptTemplate(
            name="test",
            version="1.0",
            template="Hello {name}, you are {age} years old",
            required_placeholders=["name", "age"],
        )
        
        rendered = PromptManager.render(template, name="Bob", age="30")
        
        assert "Bob" in rendered
        assert "30" in rendered
        assert "{name}" not in rendered
        assert "{age}" not in rendered

    def test_get_all_templates_returns_dict(self) -> None:
        """Test get_all_templates returns dictionary"""
        templates = PromptManager.get_all_templates()
        
        assert isinstance(templates, dict)
        assert len(templates) == 4
        assert "researcher" in templates
        assert "analyst" in templates
        assert "auditor" in templates
        assert "final_analyst" in templates

    def test_get_template_by_name(self) -> None:
        """Test getting template by name"""
        template = PromptManager.get_template("researcher")
        
        assert template.name == "researcher_agent"
        assert template.version == "1.0"

    def test_get_template_invalid_name_raises_error(self) -> None:
        """Test that invalid template name raises error"""
        with pytest.raises(ValueError) as exc_info:
            PromptManager.get_template("invalid_name")
        
        assert "not found" in str(exc_info.value)

    def test_render_researcher_prompt(self) -> None:
        """Test rendering researcher prompt"""
        rendered = PromptManager.render(
            PromptManager.RESEARCHER_PROMPT,
            ticker="AAPL"
        )
        
        assert "AAPL" in rendered
        assert "Finance Engine" in rendered
        assert "Sentiment Engine" in rendered
        assert "Vector Store" in rendered

    def test_render_analyst_prompt(self) -> None:
        """Test rendering analyst prompt"""
        research = "Test research data"
        rendered = PromptManager.render(
            PromptManager.ANALYST_PROMPT,
            research_output=research
        )
        
        assert research in rendered
        assert "financial analyst" in rendered.lower()

    def test_render_auditor_prompt(self) -> None:
        """Test rendering auditor prompt"""
        analyst = "Test analysis"
        research = "Test research"
        rendered = PromptManager.render(
            PromptManager.AUDITOR_PROMPT,
            analyst_output=analyst,
            research_output=research
        )
        
        assert analyst in rendered
        assert research in rendered
        assert "skeptical auditor" in rendered.lower()

    def test_render_final_analyst_prompt(self) -> None:
        """Test rendering final analyst prompt"""
        analyst = "Test analysis"
        critique = "Test critique"
        research = "Test research"
        rendered = PromptManager.render(
            PromptManager.FINAL_ANALYST_PROMPT,
            analyst_output=analyst,
            auditor_critique=critique,
            research_output=research
        )
        
        assert analyst in rendered
        assert critique in rendered
        assert research in rendered
        assert "EDUCATIONAL RESEARCH ONLY" in rendered


class TestConvenienceFunctions:
    """Tests for convenience functions"""

    def test_render_researcher_prompt_convenience(self) -> None:
        """Test researcher prompt convenience function"""
        rendered = render_researcher_prompt("AAPL")
        
        assert "AAPL" in rendered
        assert isinstance(rendered, str)

    def test_render_analyst_prompt_convenience(self) -> None:
        """Test analyst prompt convenience function"""
        rendered = render_analyst_prompt("Test research")
        
        assert "Test research" in rendered
        assert isinstance(rendered, str)

    def test_render_auditor_prompt_convenience(self) -> None:
        """Test auditor prompt convenience function"""
        rendered = render_auditor_prompt("Test analysis", "Test research")
        
        assert "Test analysis" in rendered
        assert "Test research" in rendered
        assert isinstance(rendered, str)

    def test_render_final_analyst_prompt_convenience(self) -> None:
        """Test final analyst prompt convenience function"""
        rendered = render_final_analyst_prompt(
            "Test analysis",
            "Test critique",
            "Test research"
        )
        
        assert "Test analysis" in rendered
        assert "Test critique" in rendered
        assert "Test research" in rendered
        assert isinstance(rendered, str)


class TestPromptContent:
    """Tests for prompt content and structure"""

    def test_final_analyst_prompt_includes_disclaimer_instruction(self) -> None:
        """Test that final analyst prompt includes disclaimer instruction"""
        template = PromptManager.FINAL_ANALYST_PROMPT
        
        assert "EDUCATIONAL RESEARCH ONLY" in template.template
        assert "NOT FINANCIAL ADVICE" in template.template

    def test_researcher_prompt_mentions_all_tools(self) -> None:
        """Test that researcher prompt mentions all three tools"""
        template = PromptManager.RESEARCHER_PROMPT
        
        assert "Finance Engine" in template.template
        assert "Sentiment Engine" in template.template
        assert "Vector Store" in template.template

    def test_analyst_prompt_mentions_data_synthesis(self) -> None:
        """Test that analyst prompt mentions data synthesis"""
        template = PromptManager.ANALYST_PROMPT
        
        assert "synthesize" in template.template.lower() or "analyze" in template.template.lower()

    def test_auditor_prompt_mentions_critical_evaluation(self) -> None:
        """Test that auditor prompt mentions critical evaluation"""
        template = PromptManager.AUDITOR_PROMPT
        
        assert "critical" in template.template.lower() or "audit" in template.template.lower()
