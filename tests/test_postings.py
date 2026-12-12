from scout.postings import count_relevant, dedupe


def p(id, title, company="Acme", location="Bangalore"):
    return {"id": id, "title": title, "company": company, "location": location}


def test_dedupe_by_id():
    assert len(dedupe([p("1", "Data Analyst"), p("1", "Data Analyst II", "Other")])) == 1


def test_dedupe_by_title_company_location():
    rows = [p("1", "Data Analyst"), p("2", "  data   analyst ", "ACME", "bangalore")]
    assert len(dedupe(rows)) == 1


def test_dedupe_keeps_different_postings():
    assert len(dedupe([p("1", "Data Analyst"), p("2", "Data Analyst", "Globex")])) == 2


def test_count_relevant():
    rows = [p("1", "Senior Data Analyst"), p("2", "Plumber"), p("3", "BI Analyst")]
    assert count_relevant(rows, ["data analyst"]) == 2   # 'BI Analyst' shares 1 of 2 words