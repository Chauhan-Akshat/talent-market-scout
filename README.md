# Talent Market Scout Agent

A human-in-the-loop AI agent that analyses job-market demand for a given hiring request.

Built with **LangGraph**, **LangChain**, and **Google Gemini**, the agent takes a request such as `Data Analyst, Bangalore`, identifies missing information, fetches real job postings through the Adzuna API, analyses the results, and generates an evidence-backed talent market brief.

The brief provides insights into:

- Relevant job posting volume
- Employers actively hiring
- In-demand technical skills
- Salary ranges and compensation disclosure
- Recent hiring activity
- Estimated hiring outlook

## Features

- **Natural-language hiring requests:** Accepts role and location in a simple text format.
- **Request clarification:** Identifies incomplete or ambiguous requests and asks follow-up questions.
- **Human-in-the-loop approval:** Supports an optional search-plan review before fetching jobs.
- **Real job data:** Retrieves job postings using the Adzuna API.
- **Search broadening:** Expands the search when too few relevant postings are found, with a maximum of two retries.
- **Duplicate removal:** Prevents duplicate postings from inflating market statistics.
- **Parallel analysis:** Uses LangGraph's `Send` API to analyse batches concurrently.
- **Structured extraction:** Uses Pydantic models to extract role relevance, skills, and explicitly mentioned salary information.
- **Evidence-backed reporting:** Generates structured JSON and readable Markdown market briefs.
- **Web interface:** Provides a Streamlit interface for running searches and reviewing results.

## Architecture

The agent is implemented as a stateful LangGraph workflow.

```mermaid
flowchart TD
    A[check_request] -->|Clear| P[plan_search]
    A -->|Ambiguous| C[clarify]
    C -->|Resume with answers| A

    P --> AP[approve_plan]
    AP --> F[fetch_postings]

    F -->|Insufficient relevant results| B[broaden]
    B --> F

    F -->|Results ready| PB[prepare_batches]
    PB -->|Parallel Send| AB[analyze_batch]

    AB --> S[compute_stats]
    S --> W[write_brief]
    W --> E[Market Brief]
```

### Workflow

1. **Request validation:** The agent interprets the hiring request and checks whether the role and location are specific enough.
2. **Clarification:** If essential information is missing, the graph pauses using LangGraph's `interrupt()` mechanism.
3. **Search planning:** The agent generates job-title variations, location details, and search parameters.
4. **Plan approval:** An optional human approval step allows the search plan to be reviewed or edited.
5. **Job retrieval:** The agent calls the Adzuna search tool to retrieve real job postings.
6. **Search broadening:** If the number of relevant postings is insufficient, the agent broadens the search, up to two additional attempts.
7. **Batch preparation:** Postings are deduplicated, sorted by recency, and divided into batches.
8. **Parallel analysis:** LangGraph's `Send` API distributes batches for analysis.
9. **Statistics:** Python calculates market metrics using the extracted information.
10. **Brief generation:** The agent produces a structured market brief with supporting evidence and confidence levels.

## Key Engineering Decisions

### 1. The LLM extracts; Python calculates

The LLM is responsible for interpreting individual job postings and extracting structured information.

Python performs all numerical calculations, including:

- Relevant posting counts
- Distinct employer counts
- Skill frequencies
- Salary medians and quartiles
- Salary disclosure rates
- Posting recency
- Confidence levels

This separation reduces the risk of hallucinated statistics and makes numerical findings reproducible.

### 2. Human-in-the-loop execution

The agent uses LangGraph's `interrupt()` and `Command(resume=...)` to pause and resume execution.

A `MemorySaver` checkpointer maintains workflow state during the interaction. The same thread is used when resuming a paused workflow.

### 3. Parallel processing

Job postings are divided into batches and analysed using LangGraph's `Send` API.

Analysis is performed concurrently rather than processing every posting sequentially. Each batch has its own structured extraction and retry handling.

### 4. Structured output

Pydantic schemas define the expected structure of hiring requests, search plans, posting extractions, and market briefs.

The final report is generated from structured facts, with Python validating supporting evidence and calculating confidence levels.

### 5. Deterministic hiring outlook

The hiring outlook is calculated using Python rules based on demand signals, including relevant posting volume, employer distribution, and concentration.

The categories are:

- Competitive
- Favourable
- Hard to fill

These are estimates based on observed job-market demand, not direct measurements of candidate availability.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Agent orchestration | LangGraph |
| LLM integration | LangChain |
| Language model | Google Gemini |
| Structured data validation | Pydantic |
| Job data provider | Adzuna API |
| Market statistics | Python |
| Web interface | Streamlit |
| Workflow checkpointing | LangGraph MemorySaver |
| Testing | Pytest |

## Getting Started

### Prerequisites

- Python 3.10 or later
- Google Gemini API key
- Adzuna API credentials

API credentials:

- [Google AI Studio](https://aistudio.google.com/apikey)
- [Adzuna Developer Portal](https://developer.adzuna.com)

### 1. Clone the repository

```powershell
git clone https://github.com/Chauhan-Akshat/talent-market-scout.git
cd talent-market-scout
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
```

Activate it:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create your local environment file:

```powershell
Copy-Item .env.example .env
```

Open `.env` and configure the following variables:

| Variable | Description |
|---|---|
| `GOOGLE_API_KEY` | Google Gemini API key |
| `LLM_MODEL` | Gemini model name |
| `LLM_REQUESTS_PER_SECOND` | Controls model request pacing |
| `FALLBACK_LLM_MODEL` | Optional fallback Gemini model |
| `ADZUNA_APP_ID` | Adzuna application ID |
| `ADZUNA_APP_KEY` | Adzuna application key |
| `APPROVE_PLAN` | Set to `1` to enable search-plan approval; otherwise `0` |

Example configuration:

```dotenv
LLM_MODEL=gemini-3.5-flash-lite
GOOGLE_API_KEY=your_google_api_key
LLM_REQUESTS_PER_SECOND=0.2
FALLBACK_LLM_MODEL=

ADZUNA_APP_ID=your_adzuna_app_id
ADZUNA_APP_KEY=your_adzuna_app_key

APPROVE_PLAN=0
```

Never commit your `.env` file or expose API credentials publicly.

## Running the Agent

### Command-line interface

Run a search directly:

```powershell
python cli.py "Data Analyst, Bangalore"
```

Try another role:

```powershell
python cli.py "Data Engineer, Bangalore"
```

Save a run's generated outputs:

```powershell
python cli.py "Data Analyst, Bangalore" --out samples/my-run
```

The CLI supports interactive clarification when the request is ambiguous.

### Streamlit interface

Start the web application:

```powershell
python -m streamlit run app.py
```

The interface allows users to:

- Submit hiring requests
- Answer clarification questions
- Review and approve search plans when enabled
- View the generated market brief
- Explore relevant and other discovered job postings separately
- Identify postings that could not be analysed

## Sample Runs

The repository includes four sample runs demonstrating different agent behaviours.

| Sample | Hiring request | What it demonstrates |
|---|---|---|
| [01 - Clear Data Analyst](samples/01-clear-data-analyst-bangalore/) | Data Analyst, Bangalore | Direct execution of a clear request |
| [02 - Ambiguous Engineer](samples/02-ambiguous-engineer-texas/) | Engineer, Texas | Clarification and human-in-the-loop execution |
| [03 - Data Engineer](samples/03-data-engineer-bangalore/) | Data Engineer, Bangalore | Generalisation across different job roles |
| [04 - Geospatial Engineer](samples/04-geospatial-engineer-iceland/) | Geospatial Data Engineer, Iceland | Handling a narrow-market search |

Each sample directory contains:

- `brief.json` — structured market brief
- `brief.md` — human-readable market report
- `questions.json` — clarification interaction and recorded answers

The sample outputs represent individual search runs. Job availability and market statistics may change as new postings become available.

## Market Brief and Confidence Levels

The generated brief contains findings supported by analysed job postings.

Each finding includes a confidence level based on the number of supporting postings.

| Confidence | Supporting postings | Interpretation |
|---|---:|---|
| High | 30 or more | Stronger evidence |
| Medium | 10–29 | Moderate evidence |
| Low | Fewer than 10 | Directional evidence |

Salary findings can be downgraded by one confidence level when the middle 50% of observed compensation values has a wide spread relative to the median.

Salary statistics are calculated using annualised compensation. Adzuna-predicted salaries are excluded.

## Testing

The project includes offline unit tests for posting utilities and market-statistics calculations.

Run the tests using:

```powershell
python -m pytest -q
```

The tests do not require live Adzuna or Gemini API credentials.

## Project Structure

```text
talent-market-scout/
│
├── app.py
├── cli.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
│
├── scout/
│   ├── __init__.py
│   ├── state.py
│   ├── schemas.py
│   ├── brief_schemas.py
│   ├── nodes.py
│   ├── approval.py
│   ├── analysis.py
│   ├── postings.py
│   ├── stats.py
│   ├── brief.py
│   ├── tools.py
│   ├── llm.py
│   └── graph.py
│
├── tests/
│   ├── __init__.py
│   ├── test_postings.py
│   └── test_stats.py
│
├── samples/
│   ├── 01-clear-data-analyst-bangalore/
│   ├── 02-ambiguous-engineer-texas/
│   ├── 03-data-engineer-bangalore/
│   └── 04-geospatial-engineer-iceland/
│
└── docs/
    └── WRITEUP.md
```

## Known Limitations

- **Short job descriptions:** Adzuna may return shortened descriptions, which can result in missing skills that appear only in the complete job posting.
- **Salary disclosure:** Not every employer publishes compensation. Salary statistics are based only on eligible disclosed values.
- **Hiring outlook:** The system evaluates demand-side indicators. It does not have candidate-supply or applicant-competition data.
- **Relevance classification:** The LLM's classification may occasionally include adjacent roles or exclude relevant variations.
- **Currency handling:** Compensation is calculated in the requested market's local currency. Other currencies are excluded rather than converted.
- **In-memory checkpointing:** `MemorySaver` stores paused workflow state in memory. A paused run cannot be recovered after the application process exits.
- **Analysis limit:** A maximum of 300 recent postings are analysed per run to control processing cost and latency.
- **API rate limits:** Gemini and Adzuna usage limits can affect execution time. Retries help handle temporary failures but cannot guarantee successful completion.

## Future Improvements

- Persistent checkpointing to recover interrupted sessions.
- Full job-description retrieval for deeper skill extraction.
- More advanced role, experience, and seniority matching.
- Historical market comparisons and trend analysis.
- Additional job data providers.
- Automated evaluation of relevance and extraction quality.

---

**Built to demonstrate practical agent engineering:** human-in-the-loop workflows, tool calling, structured extraction, parallel processing, deterministic analytics, and evidence-backed reporting.

## Author

**Akshat Chauhan**

- GitHub: [Chauhan-Akshat](https://github.com/Chauhan-Akshat)
- Email: akshatchauhan0809@gmail.com