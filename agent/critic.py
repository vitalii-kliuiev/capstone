"""
Agent components for EquityInsight using direct LangChain integration.

This module defines the four agents (Researcher, Analyst, Auditor, Final Analyst)
using LangChain and Google Gemini Pro without CrewAI dependency.
"""

from typing import Dict, Any, Optional
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import AgentExecutor, create_react_agent
from langchain.prompts import PromptTemplate
from langchain.schema import AgentAction, AgentFinish

from agent.prompts import (
    render_researcher_prompt,
    render_analyst_prompt,
    render_auditor_prompt,
    render_final_analyst_prompt,
)
from tools.finance_engine import FinanceEngine
from tools.sentiment_engine import SentimentEngine
from tools.vector_store import VectorStore


class AgentFactory:
    """Factory for creating CrewAI agents and tasks."""

    def __init__(
        self,
        google_api_key: str,
        model_name: str = "gemini-1.5-pro",
        temperature: float = 0.7,
    ):
        """
        Initialize the agent factory.

        Args:
            google_api_key: Google API key for Gemini Pro
            model_name: Name of the Gemini model to use
            temperature: Temperature for LLM generation
        """
        self.google_api_key = google_api_key
        self.model_name = model_name
        self.temperature = temperature
        self._llm: Optional[ChatGoogleGenerativeAI] = None
        self._tools: Optional[List] = None

class SimpleAgent:
    """
    Simple agent implementation without CrewAI.
    
    Each agent has a role, goal, backstory, and can execute tasks using an LLM.
    """
    
    def __init__(
        self,
        role: str,
        goal: str,
        backstory: str,
        llm: ChatGoogleGenerativeAI,
        tools: Optional[list] = None,
    ):
        """
        Initialize a simple agent.
        
        Args:
            role: The agent's role
            goal: The agent's goal
            backstory: The agent's backstory
            llm: The LLM to use for generation
            tools: Optional list of tools the agent can use
        """
        self.role = role
        self.goal = goal
        self.backstory = backstory
        self.llm = llm
        self.tools = tools or []
    
    def execute(self, prompt: str, context: Optional[Dict[str, Any]] = None) -> str:
        """
        Execute a task with the given prompt.
        
        Args:
            prompt: The task prompt
            context: Optional context dictionary
            
        Returns:
            The agent's response
        """
        # Build the full prompt with role and context
        full_prompt = f"""You are a {self.role}.

Goal: {self.goal}

Background: {self.backstory}

Task:
{prompt}
"""
        
        if context:
            full_prompt += f"\n\nContext:\n{context}"
        
        # If agent has tools, mention them
        if self.tools:
            tool_descriptions = "\n".join([
                f"- {tool.__class__.__name__}: {tool.__doc__ or 'No description'}"
                for tool in self.tools
            ])
            full_prompt += f"\n\nAvailable Tools:\n{tool_descriptions}"
        
        # Generate response
        response = self.llm.invoke(full_prompt)
        return response.content


class AgentFactory:
    """Factory for creating agents and executing multi-agent workflows."""

    def __init__(
        self,
        google_api_key: str,
        model_name: str = "gemini-1.5-pro",
        temperature: float = 0.7,
    ):
        """
        Initialize the agent factory.

        Args:
            google_api_key: Google API key for Gemini Pro
            model_name: Name of the Gemini model to use
            temperature: Temperature for LLM generation
        """
        self.google_api_key = google_api_key
        self.model_name = model_name
        self.temperature = temperature
        self._llm: Optional[ChatGoogleGenerativeAI] = None
        self._tools: Optional[Dict[str, Any]] = None

    def _get_llm(self) -> ChatGoogleGenerativeAI:
        """Get or create the LLM instance."""
        if self._llm is None:
            self._llm = ChatGoogleGenerativeAI(
                model=self.model_name,
                google_api_key=self.google_api_key,
                temperature=self.temperature,
                client_options={"api_endpoint": "generativelanguage.googleapis.com"}
            )
        return self._llm

    def _get_tools(self) -> Dict[str, Any]:
        """Get or create the tool instances."""
        if self._tools is None:
            self._tools = {
                "finance": FinanceEngine(),
                "sentiment": SentimentEngine(),
                "vector_store": VectorStore(),
            }
        return self._tools

    def create_researcher_agent(self) -> SimpleAgent:
        """
        Create the Researcher agent.

        The Researcher gathers data from Finance Engine, Sentiment Engine,
        and Vector Store tools.

        Returns:
            SimpleAgent configured as Researcher
        """
        tools_dict = self._get_tools()
        tools = [tools_dict["finance"], tools_dict["sentiment"], tools_dict["vector_store"]]
        
        return SimpleAgent(
            role="Financial Data Researcher",
            goal="Gather comprehensive financial data, market sentiment, and relevant context for stock analysis",
            backstory=(
                "You are an expert financial data researcher with deep knowledge of market data sources. "
                "Your specialty is collecting accurate, timely information from multiple sources including "
                "financial APIs, news sentiment analysis, and knowledge bases. You ensure data completeness "
                "and handle missing data gracefully."
            ),
            llm=self._get_llm(),
            tools=tools,
        )

    def create_analyst_agent(self) -> SimpleAgent:
        """
        Create the Analyst agent.

        The Analyst performs initial analysis on the research data.

        Returns:
            SimpleAgent configured as Analyst
        """
        return SimpleAgent(
            role="Financial Analyst",
            goal="Synthesize research data into coherent investment insights and recommendations",
            backstory=(
                "You are a seasoned financial analyst with 15 years of experience in equity research. "
                "You excel at identifying patterns in financial data, interpreting market sentiment, "
                "and formulating data-driven investment theses. You always ground your conclusions "
                "in the available data and clearly state your confidence levels."
            ),
            llm=self._get_llm(),
        )

    def create_auditor_agent(self) -> SimpleAgent:
        """
        Create the Skeptical Auditor agent.

        The Auditor critically evaluates the Analyst's conclusions.

        Returns:
            SimpleAgent configured as Auditor
        """
        return SimpleAgent(
            role="Skeptical Auditor",
            goal="Critically evaluate analysis for logical flaws, unsupported claims, and potential biases",
            backstory=(
                "You are a rigorous auditor and devil's advocate with expertise in identifying "
                "analytical weaknesses. Your role is to challenge assumptions, question unsupported "
                "claims, and ensure conclusions are properly grounded in evidence. You have a keen "
                "eye for confirmation bias and overgeneralization."
            ),
            llm=self._get_llm(),
        )

    def create_final_analyst_agent(self) -> SimpleAgent:
        """
        Create the Final Analyst agent.

        The Final Analyst produces the corrected analysis with mandatory disclaimer.

        Returns:
            SimpleAgent configured as Final Analyst
        """
        return SimpleAgent(
            role="Final Analyst",
            goal="Produce a refined, auditor-validated analysis with mandatory educational disclaimer",
            backstory=(
                "You are the final quality control analyst responsible for incorporating auditor "
                "feedback and producing the definitive analysis. You carefully address all critiques, "
                "correct any unsupported claims, and ensure the analysis is balanced and evidence-based. "
                "You always include the mandatory disclaimer that this is educational research only."
            ),
            llm=self._get_llm(),
        )

    def execute_research_task(self, ticker: str, context: Optional[str] = None) -> str:
        """
        Execute the research task by calling tools and passing real data to the LLM.

        Args:
            ticker: Stock ticker symbol
            context: Optional additional context

        Returns:
            Research results as string
        """
        import logging
        logger = logging.getLogger(__name__)
        
        tools = self._get_tools()
        tool_results = {}
        
        # 1. Get financial data
        try:
            financial_data = tools["finance"].get_stock_data(ticker)
            tool_results["financial_data"] = financial_data.model_dump_json(indent=2)
            logger.info(f"Finance data retrieved: close=${financial_data.close:.2f}, date={financial_data.timestamp}")
        except Exception as e:
            tool_results["financial_data"] = f"Error retrieving financial data: {str(e)}"
            logger.warning(f"Finance engine error: {e}")
        
        # 2. Get sentiment data
        try:
            sentiment_data = tools["sentiment"].get_sentiment(ticker)
            tool_results["sentiment_data"] = sentiment_data.model_dump_json(indent=2)
            logger.info(f"Sentiment data retrieved: score={sentiment_data.sentiment_score}")
        except Exception as e:
            tool_results["sentiment_data"] = f"Error retrieving sentiment data: {str(e)}"
            logger.warning(f"Sentiment engine error: {e}")
        
        # 3. Query vector store
        try:
            kb_results = tools["vector_store"].query(f"{ticker} stock analysis")
            tool_results["knowledge_base"] = "\n".join(kb_results) if kb_results else "No relevant information found in knowledge base."
        except Exception as e:
            tool_results["knowledge_base"] = f"Error querying knowledge base: {str(e)}"
            logger.warning(f"Vector store error: {e}")
        
        # Build research prompt with actual tool data
        agent = self.create_researcher_agent()
        research_context = f"""
TOOL RESULTS (use ONLY this data for your analysis - do NOT make up any numbers):

=== Financial Data (from FinanceEngine) ===
{tool_results['financial_data']}

=== Sentiment Data (from SentimentEngine) ===
{tool_results['sentiment_data']}

=== Knowledge Base (from VectorStore) ===
{tool_results['knowledge_base']}
"""
        
        prompt = render_researcher_prompt(ticker=ticker)
        return agent.execute(prompt, {"ticker": ticker, "context": context, "tool_data": research_context})

    def execute_analysis_task(self, research_data: str) -> str:
        """
        Execute the analysis task.

        Args:
            research_data: The research data from the researcher

        Returns:
            Analysis results as string
        """
        agent = self.create_analyst_agent()
        prompt = render_analyst_prompt(research_output=research_data)
        return agent.execute(prompt, {"research_data": research_data})

    def execute_audit_task(self, analysis: str, research_data: str) -> str:
        """
        Execute the audit task.

        Args:
            analysis: The analysis from the analyst
            research_data: The research data from the researcher

        Returns:
            Audit critique as string
        """
        agent = self.create_auditor_agent()
        prompt = render_auditor_prompt(analyst_output=analysis, research_output=research_data)
        return agent.execute(prompt, {"analysis": analysis, "research_data": research_data})

    def execute_final_analysis_task(self, initial_analysis: str, critique: str, research_data: str) -> str:
        """
        Execute the final analysis task.

        Args:
            initial_analysis: The initial analysis
            critique: The auditor's critique
            research_data: The research data from the researcher

        Returns:
            Final analysis as string
        """
        agent = self.create_final_analyst_agent()
        prompt = render_final_analyst_prompt(
            analyst_output=initial_analysis,
            auditor_critique=critique,
            research_output=research_data
        )
        return agent.execute(prompt, {
            "initial_analysis": initial_analysis,
            "critique": critique,
            "research_data": research_data
        })

    def execute_full_workflow(self, ticker: str, context: Optional[str] = None) -> Dict[str, str]:
        """
        Execute the complete multi-agent workflow.

        Args:
            ticker: Stock ticker symbol
            context: Optional additional context

        Returns:
            Dictionary with all outputs from each stage
        """
        # Stage 1: Research
        research_output = self.execute_research_task(ticker, context)
        
        # Stage 2: Analysis
        analysis_output = self.execute_analysis_task(research_output)
        
        # Stage 3: Audit
        audit_output = self.execute_audit_task(analysis_output, research_output)
        
        # Stage 4: Final Analysis
        final_output = self.execute_final_analysis_task(analysis_output, audit_output, research_output)
        
        return {
            "research": research_output,
            "analysis": analysis_output,
            "audit": audit_output,
            "final_analysis": final_output,
        }



