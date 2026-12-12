"""Pydantic models the LLM must fill in (structured output, never parsed from free text).

Note: we avoid min/max constraints in the schemas because some providers reject them.
Limits are enforced in code instead (see nodes.py).
"""
from typing import Optional
from pydantic import BaseModel, Field


class HiringRequest(BaseModel):
    """The model's best current interpretation of what the user wants."""
    role: str = Field(description="Specific job role, e.g. 'Data Analyst'")
    location: str = Field(description="City, state or country, e.g. 'Bangalore'")
    country_code: str = Field(
        description="Adzuna country code, lowercase: in, us, gb, au, ca, de, fr, sg, nl ..."
    )
    seniority: Optional[str] = Field(default=None, description="e.g. junior, senior")
    remote: Optional[str] = Field(default=None, description="remote | on-site | hybrid")
    currency: Optional[str] = Field(default=None, description="e.g. INR, USD")


class ClarityCheck(BaseModel):
    """Result of the 'is this request clear enough?' decision."""
    is_clear: bool = Field(
        description="True only if BOTH role and location are specific enough to search."
    )
    questions: list[str] = Field(
        default_factory=list,
        description="1 to 3 short, targeted questions. Empty list when is_clear is true.",
    )
    request: HiringRequest
    assumptions: list[str] = Field(
        default_factory=list, description="Assumptions made for any optional detail"
    )


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(description="2 to 4 job-title variants to search")
    location: str
    country_code: str = Field(description="Adzuna country code, lowercase")
    max_days_old: int = Field(default=30, description="Only postings newer than this (1-365)")
    target_postings: int = Field(default=100, description="Roughly how many postings to collect")
    min_relevant: int = Field(
        default=25,
        description="If fewer relevant postings than this are found, the search is broadened",
    )