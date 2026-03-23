"""
Unit tests for agent components (critic.py).
"""

import pytest
from unittest.mock import Mock, patch, MagicMock

from agent.critic import AgentFactory, SimpleAgent


class TestSimpleAgent:
    """Test suite for SimpleAgent."""

    @pytest.fixture
    def mock_llm(self):
        """Create a mock LLM for testing."""
        llm = Mock()
        mock_response = Mock()
        mock_response.content = "Test response"
        llm.invoke.return_value = mock_response
        return llm

    def test_agent_initialization(self, mock_llm):
        """Test SimpleAgent initializes with correct parameters."""
        agent = SimpleAgent(
            role="Test Role",
            goal="Test Goal",
            backstory="Test Backstory",
            llm=mock_llm,
        )

        assert agent.role == "Test Role"
        assert agent.goal == "Test Goal"
        assert agent.backstory == "Test Backstory"
        assert agent.llm == mock_llm
        assert agent.tools == []

    def test_agent_with_tools(self, mock_llm):
        """Test SimpleAgent can be initialized with tools."""
        mock_tool = Mock()
        agent = SimpleAgent(
            role="Test Role",
            goal="Test Goal",
            backstory="Test Backstory",
            llm=mock_llm,
            tools=[mock_tool],
        )

        assert len(agent.tools) == 1
        assert agent.tools[0] == mock_tool

    def test_execute_basic_prompt(self, mock_llm):
        """Test agent can execute a basic prompt."""
        agent = SimpleAgent(
            role="Test Role",
            goal="Test Goal",
            backstory="Test Backstory",
            llm=mock_llm,
        )

        result = agent.execute("Test prompt")

        assert result == "Test response"
        mock_llm.invoke.assert_called_once()
        call_args = mock_llm.invoke.call_args[0][0]
        assert "Test Role" in call_args
        assert "Test prompt" in call_args

    def test_execute_with_context(self, mock_llm):
        """Test agent can execute with context."""
        agent = SimpleAgent(
            role="Test Role",
            goal="Test Goal",
            backstory="Test Backstory",
            llm=mock_llm,
        )

        result = agent.execute("Test prompt", {"key": "value"})

        assert result == "Test response"
        call_args = mock_llm.invoke.call_args[0][0]
        assert "Context:" in call_args


class TestAgentFactory:
    """Test suite for AgentFactory."""

    @pytest.fixture
    def factory(self):
        """Create an AgentFactory instance for testing."""
        return AgentFactory(
            google_api_key="test-api-key",
            model_name="gemini-1.5-pro",
            temperature=0.7,
        )

    def test_factory_initialization(self, factory):
        """Test AgentFactory initializes with correct parameters."""
        assert factory.google_api_key == "test-api-key"
        assert factory.model_name == "gemini-1.5-pro"
        assert factory.temperature == 0.7
        assert factory._llm is None
        assert factory._tools is None

    @patch("agent.critic.ChatGoogleGenerativeAI")
    def test_get_llm_creates_instance(self, mock_llm_class, factory):
        """Test _get_llm creates LLM instance with correct parameters."""
        mock_llm = Mock()
        mock_llm_class.return_value = mock_llm

        llm = factory._get_llm()

        assert llm == mock_llm
        mock_llm_class.assert_called_once_with(
            model="gemini-1.5-pro",
            google_api_key="test-api-key",
            temperature=0.7,
        )

    @patch("agent.critic.ChatGoogleGenerativeAI")
    def test_get_llm_caches_instance(self, mock_llm_class, factory):
        """Test _get_llm returns cached instance on subsequent calls."""
        mock_llm = Mock()
        mock_llm_class.return_value = mock_llm

        llm1 = factory._get_llm()
        llm2 = factory._get_llm()

        assert llm1 is llm2
        assert mock_llm_class.call_count == 1

    @patch("agent.critic.VectorStore")
    @patch("agent.critic.SentimentEngine")
    @patch("agent.critic.FinanceEngine")
    def test_get_tools_creates_instances(
        self, mock_finance, mock_sentiment, mock_vector, factory
    ):
        """Test _get_tools creates tool instances."""
        tools = factory._get_tools()

        assert len(tools) == 3
        assert "finance" in tools
        assert "sentiment" in tools
        assert "vector_store" in tools
        mock_finance.assert_called_once()
        mock_sentiment.assert_called_once()
        mock_vector.assert_called_once()

    @patch("agent.critic.VectorStore")
    @patch("agent.critic.SentimentEngine")
    @patch("agent.critic.FinanceEngine")
    def test_get_tools_caches_instances(
        self, mock_finance, mock_sentiment, mock_vector, factory
    ):
        """Test _get_tools returns cached instances on subsequent calls."""
        tools1 = factory._get_tools()
        tools2 = factory._get_tools()

        assert tools1 is tools2
        assert mock_finance.call_count == 1
        assert mock_sentiment.call_count == 1
        assert mock_vector.call_count == 1


class TestAgentCreation:
    """Test suite for agent creation methods."""

    @pytest.fixture
    def factory(self):
        """Create an AgentFactory instance for testing."""
        return AgentFactory(google_api_key="test-api-key")

    @patch("agent.critic.ChatGoogleGenerativeAI")
    @patch("agent.critic.VectorStore")
    @patch("agent.critic.SentimentEngine")
    @patch("agent.critic.FinanceEngine")
    def test_create_researcher_agent(
        self, mock_finance, mock_sentiment, mock_vector, mock_llm_class, factory
    ):
        """Test create_researcher_agent returns properly configured agent."""
        agent = factory.create_researcher_agent()

        assert isinstance(agent, SimpleAgent)
        assert agent.role == "Financial Data Researcher"
        assert "gather comprehensive financial data" in agent.goal.lower()
        assert len(agent.tools) == 3

    @patch("agent.critic.ChatGoogleGenerativeAI")
    def test_create_analyst_agent(self, mock_llm_class, factory):
        """Test create_analyst_agent returns properly configured agent."""
        agent = factory.create_analyst_agent()

        assert isinstance(agent, SimpleAgent)
        assert agent.role == "Financial Analyst"
        assert "synthesize" in agent.goal.lower()
        assert len(agent.tools) == 0

    @patch("agent.critic.ChatGoogleGenerativeAI")
    def test_create_auditor_agent(self, mock_llm_class, factory):
        """Test create_auditor_agent returns properly configured agent."""
        agent = factory.create_auditor_agent()

        assert isinstance(agent, SimpleAgent)
        assert agent.role == "Skeptical Auditor"
        assert "critically evaluate" in agent.goal.lower()
        assert len(agent.tools) == 0

    @patch("agent.critic.ChatGoogleGenerativeAI")
    def test_create_final_analyst_agent(self, mock_llm_class, factory):
        """Test create_final_analyst_agent returns properly configured agent."""
        agent = factory.create_final_analyst_agent()

        assert isinstance(agent, SimpleAgent)
        assert agent.role == "Final Analyst"
        assert "refined" in agent.goal.lower()
        assert "disclaimer" in agent.goal.lower()
        assert len(agent.tools) == 0


class TestWorkflowExecution:
    """Test suite for workflow execution methods."""

    @pytest.fixture
    def factory(self):
        """Create an AgentFactory instance for testing."""
        return AgentFactory(google_api_key="test-api-key")

    @patch("agent.critic.ChatGoogleGenerativeAI")
    @patch("agent.critic.VectorStore")
    @patch("agent.critic.SentimentEngine")
    @patch("agent.critic.FinanceEngine")
    def test_execute_research_task(
        self, mock_finance, mock_sentiment, mock_vector, mock_llm_class, factory
    ):
        """Test execute_research_task runs successfully."""
        mock_llm = Mock()
        mock_response = Mock()
        mock_response.content = "Research output"
        mock_llm.invoke.return_value = mock_response
        mock_llm_class.return_value = mock_llm

        result = factory.execute_research_task("AAPL")

        assert result == "Research output"
        mock_llm.invoke.assert_called_once()

    @patch("agent.critic.ChatGoogleGenerativeAI")
    def test_execute_analysis_task(self, mock_llm_class, factory):
        """Test execute_analysis_task runs successfully."""
        mock_llm = Mock()
        mock_response = Mock()
        mock_response.content = "Analysis output"
        mock_llm.invoke.return_value = mock_response
        mock_llm_class.return_value = mock_llm

        result = factory.execute_analysis_task("Research data")

        assert result == "Analysis output"
        mock_llm.invoke.assert_called_once()

    @patch("agent.critic.ChatGoogleGenerativeAI")
    def test_execute_audit_task(self, mock_llm_class, factory):
        """Test execute_audit_task runs successfully."""
        mock_llm = Mock()
        mock_response = Mock()
        mock_response.content = "Audit output"
        mock_llm.invoke.return_value = mock_response
        mock_llm_class.return_value = mock_llm

        result = factory.execute_audit_task("Analysis data", "Research data")

        assert result == "Audit output"
        mock_llm.invoke.assert_called_once()

    @patch("agent.critic.ChatGoogleGenerativeAI")
    def test_execute_final_analysis_task(self, mock_llm_class, factory):
        """Test execute_final_analysis_task runs successfully."""
        mock_llm = Mock()
        mock_response = Mock()
        mock_response.content = "Final analysis output"
        mock_llm.invoke.return_value = mock_response
        mock_llm_class.return_value = mock_llm

        result = factory.execute_final_analysis_task("Analysis", "Critique", "Research data")

        assert result == "Final analysis output"
        mock_llm.invoke.assert_called_once()

    @patch("agent.critic.ChatGoogleGenerativeAI")
    @patch("agent.critic.VectorStore")
    @patch("agent.critic.SentimentEngine")
    @patch("agent.critic.FinanceEngine")
    def test_execute_full_workflow(
        self, mock_finance, mock_sentiment, mock_vector, mock_llm_class, factory
    ):
        """Test execute_full_workflow runs all stages."""
        mock_llm = Mock()
        mock_responses = [
            Mock(content="Research output"),
            Mock(content="Analysis output"),
            Mock(content="Audit output"),
            Mock(content="Final output"),
        ]
        mock_llm.invoke.side_effect = mock_responses
        mock_llm_class.return_value = mock_llm

        result = factory.execute_full_workflow("AAPL")

        assert "research" in result
        assert "analysis" in result
        assert "audit" in result
        assert "final_analysis" in result
        assert result["research"] == "Research output"
        assert result["analysis"] == "Analysis output"
        assert result["audit"] == "Audit output"
        assert result["final_analysis"] == "Final output"
        assert mock_llm.invoke.call_count == 4

