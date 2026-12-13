"""Pydantic models for Step 4 (per-posting extraction) and Step 5 (the brief)."""
from typing import Literal, Optional
from pydantic import BaseModel, Field

Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill"]


# ---------------------------------------------------------------- Step 4: extraction (LLM)
class SalaryMention(BaseModel):
    """Pay quoted inside a posting's text (only used if the API gave no real salary)."""
    low: Optional[float] = None
    high: Optional[float] = None
    period: Literal["hour", "month", "year"] = "year"
    currency: Optional[str] = Field(default=None, description="ISO code such as INR or USD")


class PostingExtraction(BaseModel):
    id: str = Field(description="The posting id, copied exactly from the input")
    is_relevant: bool = Field(description="True if the posting is really for the target role")
    skills: list[str] = Field(
        default_factory=list,
        description="Concrete technical/professional skills or tools, canonical names",
    )
    salary_in_text: Optional[SalaryMention] = None


class BatchExtraction(BaseModel):
    items: list[PostingExtraction]


# ---------------------------------------------------------------- Step 5: brief (LLM draft)
class InsightDraft(BaseModel):
    fact_id: str = Field(description="One id taken from FACTS")
    finding: str = Field(description="One sentence stating the finding with its numbers")


class BriefDraft(BaseModel):
    """What the LLM writes. Code adds confidence tags, counts and the salary band."""
    summary: str = Field(description="2-3 sentences about the market for this role and location")
    insights: list[InsightDraft]
    suggested_title: str
    top_skills: list[str] = Field(description="5-8 skills, copied from the top_skills fact")
    outlook: Outlook
    outlook_reason: str = Field(description="One line explaining the rating")


# ---------------------------------------------------------------- Step 5: final brief
class Insight(BaseModel):
    finding: str
    fact_id: str
    confidence: Confidence
    n_postings: int


class Recommendations(BaseModel):
    suggested_title: str
    salary_band: str
    top_skills: list[str]


class HiringOutlook(BaseModel):
    rating: Outlook
    reason: str


class RunNotes(BaseModel):
    questions_and_answers: list[dict]
    postings_fetched: int
    postings_analysed: int
    relevant_postings: int
    search_retries: int
    assumptions_and_notes: list[str]


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes