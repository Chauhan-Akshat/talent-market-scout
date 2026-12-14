# Talent Market Scout Agent — Technical Write-up

## 1. Overview

Talent Market Scout is a human-in-the-loop AI agent that analyses job-market demand for a given hiring request. It accepts natural-language inputs, retrieves real job postings through the Adzuna API, identifies relevant opportunities, extracts hiring signals, and generates an evidence-backed market brief.

The application uses LangGraph for workflow orchestration, LangChain for model and tool integration, Google Gemini for language understanding, and Pydantic for structured outputs.

## 2. Architecture and Workflow

The application is implemented as a stateful LangGraph workflow. Its state maintains the hiring request, clarification responses, search plan, retrieved postings, analysis results, statistics, and final report.

The graph first checks whether the hiring request contains enough information. If clarification is needed, execution pauses using LangGraph's `interrupt()` mechanism. The user provides answers, and execution resumes using `Command(resume=...)` with the same thread configuration and checkpointer.

Once the request is sufficiently clear, the agent generates a search plan. An optional approval step allows the user to review or edit the plan before retrieval.

The agent then calls the Adzuna API through a LangChain tool. Results are deduplicated and checked for relevance. If too few relevant postings are found, the workflow broadens the search, with a maximum of two additional attempts.

## 3. Parallel Analysis and Structured Extraction

Retrieved postings are sorted by publication date, limited to a maximum of 300, and divided into batches.

LangGraph's `Send` API distributes these batches to parallel analysis nodes. Each node uses Gemini with Pydantic structured output to extract:

- Whether a posting matches the requested role.
- Relevant technical skills and tools.
- Explicitly disclosed salary information.

Extraction results are validated against their original posting identifiers and merged into the graph state using an append reducer.

## 4. Statistics and Reporting

A key design decision was separating LLM interpretation from numerical calculations.

The LLM extracts information from job descriptions, while Python calculates posting volume, employer distribution, skill frequency, salary ranges, salary disclosure rates, and posting recency.

Predicted salaries are excluded from compensation calculations. Eligible salary values are annualised, and other currencies are excluded rather than converted.

The hiring outlook is determined using explicit Python rules based on demand signals such as relevant posting volume and employer concentration. It is an estimate of hiring demand, not a direct measurement of candidate availability.

The final brief is generated in JSON and Markdown. Findings include supporting evidence and confidence levels based on the amount of available data.

## 5. Challenges and Engineering Decisions

Two practical challenges influenced the implementation:

- **API authentication:** During development, the Adzuna tool encountered authentication issues caused by differences in environment-variable loading. Explicitly loading the project's `.env` configuration in the tool resolved the issue.
- **Temporary model failures:** Parallel analysis occasionally encountered temporary API errors, including service-unavailable responses. Retry handling was added to analysis batches so transient failures could be recovered without immediately abandoning the entire workflow.

Other safeguards include duplicate removal, bounded search broadening, structured-output validation, and deterministic calculations for numerical findings.

## 6. Limitations and Future Improvements

Adzuna may return shortened job descriptions, which can result in missing skills. Salary findings are limited by compensation disclosure, and the hiring outlook only considers demand-side signals.

The current implementation uses `MemorySaver` for in-memory checkpointing, so interrupted workflows cannot be recovered after the application process exits. Analysis is also capped at 300 postings per run.

With more time, I would prioritise persistent checkpointing, full job-description retrieval, a labelled evaluation dataset to measure extraction accuracy, additional job data providers, and candidate-supply signals to improve the hiring outlook.

## 7. Conclusion

This project demonstrates a practical agent architecture combining tool use, human-in-the-loop execution, structured extraction, parallel processing, deterministic analytics, and evidence-backed reporting. The focus was on building a workflow that is useful, inspectable, and more reliable than relying on an LLM to generate market statistics directly.