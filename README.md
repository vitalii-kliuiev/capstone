# EquityInsight

**EDUCATIONAL RESEARCH ONLY - NOT FINANCIAL ADVICE.**

A production-grade AI-Agentic system for stock analysis implementing a sophisticated Plan-Act-Reflect orchestration pattern using LangChain and Google Gemini Pro (no CrewAI dependency).

## Overview

EquityInsight is a capstone project for the AI Academy that demonstrates real-world foundations of AI-Agentic system development. The system coordinates multiple specialized agents through a state-based workflow, combining quantitative financial data, qualitative sentiment analysis, and RAG-based knowledge retrieval with a multi-stage critic-corrector reflection loop.

### Key Features

- **Multi-Agent Orchestration**: Four specialized agents (Researcher, Analyst, Skeptical Auditor, Final Analyst) using custom orchestration
- **Google Gemini Pro**: Powered by Google's Gemini Pro LLM for intelligent analysis
- **Plan-Act-Reflect Loop**: State-based workflow with explicit transitions and validation
- **Comprehensive Tools**: Financial data (yfinance + RSI14), sentiment analysis (NewsAPI), RAG knowledge base (ChromaDB)
- **Quality Metrics**: Faithfulness, Tool Accuracy, and Reflection Gain evaluation
- **Property-Based Testing**: 21 correctness properties validated with hypothesis framework
- **Type Safety**: Pydantic v2 validation throughout the system
- **No CrewAI Dependency**: Lightweight implementation using LangChain directly

## Architecture

The system implements a state-based Plan-Act-Reflect orchestration pattern with four specialized agents:

```
┌─────────────────────────────────────────────────────────────┐
│                    Orchestrator                              │
│              (State Machine Controller)                      │
│                                                              │
│  States: PLANNING → ACTING → REFLECTING → COMPLETED         │
└──────────────────┬──────────────────────────────────────────┘
                   │
        ┌──────────┴──────────┐
        │                     │
        ▼                     ▼
┌──────────────┐      ┌──────────────┐
│  Researcher  │      │   Analyst    │
│    Agent     │──────▶    Agent     │
└──────┬───────┘      └──────┬───────┘
       │                     │
       │ Tools:              │
       │ • Finance Engine    │
       │ • Sentiment Engine  │
       │ • Vector Store      │
       │                     │
       └─────────┬───────────┘
                 │
                 ▼
        ┌────────────────┐
        │   Skeptical    │
        │    Auditor     │
        │     Agent      │
        └────────┬───────┘
                 │
                 ▼
        ┌────────────────┐
        │ Final Analyst  │
        │     Agent      │
        └────────────────┘
```

### Workflow Stages

1. **PLANNING (Researcher Agent)**
   - Retrieves financial data via yfinance (OHLCV + RSI14)
   - Analyzes market sentiment via NewsAPI
   - Queries knowledge base for relevant context
   - Outputs: ResearcherOutput with structured data

2. **ACTING (Analyst Agent)**
   - Synthesizes research data into initial analysis
   - Generates investment thesis and risk assessment
   - Outputs: AnalystOutput with confidence score

3. **REFLECTING (Skeptical Auditor Agent)**
   - Critically evaluates the initial analysis
   - Identifies logical gaps and unsupported claims
   - Outputs: AuditorCritique with severity ratings

4. **COMPLETED (Final Analyst Agent)**
   - Incorporates audit feedback
   - Produces final corrected analysis
   - Enforces mandatory disclaimer
   - Outputs: FinalAnalysis with disclaimer validation

### Tools

- **Finance Engine**: yfinance integration with RSI14 calculation
- **Sentiment Engine**: NewsAPI integration with mock fallback
- **Vector Store**: ChromaDB with sentence-transformers embeddings

## Requirements

- **Python 3.12** (Required - Python 3.14+ has compatibility issues)
- Google API Key (for Gemini Pro) - [Get one here](https://makersuite.google.com/app/apikey)
- NewsAPI Key (optional, uses mock fallback if not provided) - [Get one here](https://newsapi.org/register)

## Installation

### Step 1: Verify Python Version

**IMPORTANT**: You must use Python 3.12. Python 3.14+ has compatibility issues with current LangChain versions.

```bash
python --version  # Should show Python 3.12.x
```

If you have Python 3.14+, install Python 3.12:
- **macOS**: `brew install python@3.12`
- **Ubuntu/Debian**: `sudo apt install python3.12 python3.12-venv`
- **Windows**: Download from [python.org](https://www.python.org/downloads/)

### Step 2: Clone and Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd equity-insight
```

2. Create virtual environment with Python 3.12:
```bash
# Use python3.12 explicitly if you have multiple versions
python3.12 -m venv venv

# Activate the virtual environment
source venv/bin/activate  # On macOS/Linux
# OR
venv\Scripts\activate  # On Windows
```

3. Upgrade pip (recommended):
```bash
pip install --upgrade pip
```

4. Install dependencies:
```bash
pip install -r requirements.txt
```

**Note**: Installation takes 5-10 minutes due to large dependencies (ChromaDB ~200MB, sentence-transformers ~500MB with ML models). This is normal.

**Common Installation Issues**:

- **Protobuf errors**: Run `pip install 'protobuf==5.29.3' --force-reinstall`
- **ChromaDB build fails**: Install C++ build tools:
  - macOS: `xcode-select --install`
  - Ubuntu: `sudo apt install build-essential`
  - Windows: Install Visual Studio Build Tools
- **Python version errors**: Verify `python --version` shows 3.12.x

### Step 3: Configure Environment

```bash
cp .env.example .env
# Edit .env and add your API keys:
# GOOGLE_API_KEY=your_google_api_key_here
# NEWSAPI_KEY=your_newsapi_key_here (optional)
```

## Usage

### Single Stock Analysis

```bash
python main.py --ticker AAPL
```

### Batch Evaluation

```bash
python main.py --eval --test-cases tests/fixtures/test_cases.json
```

### Configuration Overrides

```bash
python main.py --ticker AAPL --vector-store-path /custom/path --log-level DEBUG
```

## Testing

Run all tests:
```bash
pytest tests/
```

Run with coverage:
```bash
pytest --cov=. --cov-report=html tests/
```

Run property-based tests only:
```bash
pytest tests/property/
```

Run specific test file:
```bash
pytest tests/unit/test_models.py -v
```

Current test status: **233 tests passing** (224 unit tests + 9 integration tests)

## Project Structure

```
equity-insight/
├── agent/              # Orchestrator, agents, and prompts
│   ├── models.py       # Pydantic v2 data models
│   ├── prompts.py      # Centralized prompt templates
│   ├── critic.py       # Agent definitions (SimpleAgent, AgentFactory)
│   └── orchestrator.py # State machine orchestration
├── tools/              # Finance, sentiment, and vector store tools
│   ├── finance_engine.py    # yfinance integration + RSI14
│   ├── sentiment_engine.py  # NewsAPI + mock fallback
│   └── vector_store.py      # ChromaDB vector store
├── eval/               # Evaluation metrics and benchmark runner
│   ├── metrics.py
│   └── benchmark_runner.py
├── tests/              # Unit, property, and integration tests
│   ├── unit/           # 224 unit tests
│   ├── property/       # Property-based tests (21 properties)
│   └── integration/    # 9 integration tests
├── docs/               # Architecture diagrams and documentation
├── .env.example        # Example environment configuration
├── requirements.txt    # Python dependencies
└── main.py            # CLI entry point
```

## Dependencies

Key dependencies and their purposes:

- **langchain** (0.1.20): LLM orchestration framework
- **langchain-google-genai** (1.0.4): Google Gemini Pro integration
- **pydantic** (2.10.4): Data validation and settings management
- **yfinance** (0.2.50): Financial data retrieval
- **newsapi-python** (0.2.7): News sentiment data
- **chromadb** (0.5.23): Vector database for knowledge base
- **sentence-transformers** (3.3.1): Text embeddings (~500MB with models)
- **hypothesis** (6.122.3): Property-based testing
- **pytest** (8.3.4): Testing framework

**Total installation size**: ~700MB (includes ML models for embeddings)

## Development

### Code Quality

Format code:
```bash
black .
```

Lint code:
```bash
ruff check .
```

Type check:
```bash
mypy .
```

### Running Tests During Development

```bash
# Watch mode (requires pytest-watch)
pip install pytest-watch
ptw
```

## Troubleshooting

### Python Version Issues

**Error**: "Pydantic v1 functionality isn't compatible with Python 3.14"

**Solution**: Use Python 3.12:
```bash
python --version  # Must show 3.12.x
python3.12 -m venv venv  # Create new venv with 3.12
```

### Protobuf Errors

**Error**: "protobuf version incompatible"

**Solution**:
```bash
pip install 'protobuf==5.29.3' --force-reinstall
```

### ChromaDB Installation Fails

**Error**: "error: Microsoft Visual C++ 14.0 or greater is required"

**Solution**: Install C++ build tools:
- **macOS**: `xcode-select --install`
- **Ubuntu**: `sudo apt install build-essential python3.12-dev`
- **Windows**: Install [Visual Studio Build Tools](https://visualstudio.microsoft.com/downloads/)

### Import Errors

**Error**: "ModuleNotFoundError: No module named 'langchain'"

**Solution**: Ensure virtual environment is activated:
```bash
which python  # Should point to venv/bin/python
source venv/bin/activate  # Reactivate if needed
```

### Memory Issues During Installation

**Error**: "Killed" or out of memory during pip install

**Solution**: Install dependencies one at a time:
```bash
pip install langchain==0.1.20
pip install langchain-google-genai==1.0.4
pip install chromadb==0.5.23
pip install sentence-transformers==3.3.1
pip install -r requirements.txt  # Install remaining
```

## Documentation

- [Architecture Diagram](docs/architecture.mmd)
- [LinkedIn Post](docs/linkedin_post.md)

## Evaluation Metrics

The system computes three key metrics:

1. **Faithfulness**: How well conclusions are grounded in source data
2. **Tool Accuracy**: Correctness of tool invocations and data retrieval
3. **Reflection Gain**: Improvement from initial to final analysis

## Configuration

Environment variables (in `.env`):

- `GOOGLE_API_KEY`: **Required** - Google API key for Gemini Pro
- `NEWSAPI_KEY`: Optional - NewsAPI key (falls back to mock data)
- `VECTOR_STORE_PATH`: Optional - ChromaDB storage path (default: ./chroma_db)
- `MODEL_NAME`: Optional - Gemini model (default: gemini-1.5-pro)
- `TEMPERATURE`: Optional - LLM temperature (default: 0.7)

## License

This project is created as part of the AI Academy capstone assignment.

## Acknowledgments

Built as part of the AI Academy Engineering Track. Grateful to the AI Academy team for this incredible learning experience!

Special thanks to the open-source community for:
- LangChain for LLM orchestration
- Google for Gemini Pro API
- ChromaDB for vector storage
- The Python testing ecosystem

---

**EDUCATIONAL RESEARCH ONLY - NOT FINANCIAL ADVICE.**

This system is designed for educational purposes and research only. It does not provide financial advice. Always consult with qualified financial professionals before making investment decisions.
