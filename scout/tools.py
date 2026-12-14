"""The jobs API exposed as a LangChain tool the model decides how to call."""
import os
import re
import time
from typing import Tuple

import requests
from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv(override=True)
BASE = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
RETRY_STATUS = {429, 500, 502, 503, 504}
# Countries Adzuna has job data for. Anything else would return HTTP 404.
ADZUNA_COUNTRIES = {"at", "au", "be", "br", "ca", "ch", "de", "es", "fr", "gb",
                    "in", "it", "mx", "nl", "nz", "pl", "sg", "us", "za"}


def _scrub(text: str) -> str:
    """Remove API credentials from any error text (URLs in exceptions contain them)."""
    return re.sub(r"(app_id|app_key)=[^&\s]+", r"\1=***", text)


def _get(url: str, params: dict, attempts: int = 3) -> requests.Response:
    """GET with exponential backoff on timeouts, rate limits and 5xx."""
    last_err = None
    for i in range(attempts):
        try:
            r = requests.get(url, params=params, timeout=15)
            if r.status_code in RETRY_STATUS:
                last_err = f"HTTP {r.status_code}"
                time.sleep(2 ** i)
                continue
            r.raise_for_status()
            return r
        except (requests.Timeout, requests.ConnectionError) as e:
            last_err = type(e).__name__
            time.sleep(2 ** i)
    raise RuntimeError(f"Adzuna failed after {attempts} attempts: {last_err}")


def _compact(j: dict) -> dict:
    """Keep only the fields we need. NOTE: Adzuna salaries can be *predicted*;
    we keep the flag so analysis can treat predicted pay as 'not disclosed'."""
    return {
        "id": str(j.get("id")),
        "title": j.get("title", ""),
        "company": (j.get("company") or {}).get("display_name", ""),
        "location": (j.get("location") or {}).get("display_name", ""),
        "salary_min": j.get("salary_min"),
        "salary_max": j.get("salary_max"),
        "salary_is_predicted": str(j.get("salary_is_predicted", "0")) == "1",
        "created": j.get("created"),
        "contract_time": j.get("contract_time"),
        "description": (j.get("description") or "")[:1500],
        "url": j.get("redirect_url"),
    }


@tool(response_format="content_and_artifact")
def search_jobs(
    what: str, where: str, country: str, max_days_old: int = 30, page: int = 1
) -> Tuple[str, list]:
    """Search real job postings on Adzuna.

    Args:
        what: job title / keywords, e.g. 'data analyst'
        where: city or state, e.g. 'Bangalore' or 'Texas'
        country: Adzuna country code in lowercase (in, us, gb, au, ca ...)
        max_days_old: only postings newer than this many days
        page: result page, starting at 1 (50 results per page)
    """
    country = (country or "").lower()
    if country not in ADZUNA_COUNTRIES:
        return (f"ERROR: Adzuna does not cover country '{country}'. "
                f"Supported codes: {', '.join(sorted(ADZUNA_COUNTRIES))}.", [])
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        return "ERROR: ADZUNA_APP_ID / ADZUNA_APP_KEY not set.", []
    params = {
        "app_id": app_id, "app_key": app_key, "results_per_page": 50,
        "what": what, "where": where, "max_days_old": max_days_old,
        "content-type": "application/json",
    }
    try:
        data = _get(BASE.format(country=country, page=page), params).json()
    except requests.HTTPError as e:   # the raw exception text contains the URL and your keys
        code = e.response.status_code if e.response is not None else "unknown"
        return f"ERROR: Adzuna returned HTTP {code} (check credentials, country and location).", []
    except Exception as e:            # graceful failure: the model sees the error, run continues
        return f"ERROR: {_scrub(str(e))}", []
    postings = [_compact(j) for j in data.get("results", [])]
    summary = (
        f"Fetched {len(postings)} postings for '{what}' in '{where}' "
        f"(page {page}, {data.get('count', '?')} total matches on Adzuna)."
    )
    return summary, postings  # model sees summary; code gets the full artifact