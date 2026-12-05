
import os
import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import re

from datetime import date
from urllib.parse import urlparse
from typing import Optional, Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI


# ============================================================
# 1. CONFIGURATION
# ============================================================

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found. Check your .env file.")

today = date.today()

FESTIVAL_YEAR = (
    today.year if (today.month, today.day) <= (1, 15)
    else today.year + 1
)

STATES = [
    "Andhra Pradesh",
    "Telangana",
    "Tamil Nadu",
    "Kerala",
    "Karnataka"
]

FESTIVAL_TERMS = {
    "Andhra Pradesh": "Sankranti",
    "Telangana": "Sankranti",
    "Tamil Nadu": "Pongal",
    "Kerala": "Makara Sankranti Makaravilakku",
    "Karnataka": "Suggi Sankranti"
}

MAX_RESULTS_PER_STATE = 10
OUTPUT_FILE = "sankranti_sentiment_report.json"


# ============================================================
# 2. TRUSTED SOURCES
# ============================================================

TRUSTED_DOMAINS = [
    "pib.gov.in",
    "gov.in",
    "nic.in",
    "thehindu.com",
    "indianexpress.com",
    "business-standard.com",
    "economictimes.indiatimes.com",
    "financialexpress.com",
    "deccanherald.com",
    "thehindubusinessline.com",
    "moneycontrol.com",
    "timesofindia.indiatimes.com",
    "hindustantimes.com"
]


def is_trusted_source(url):
    try:
        domain = urlparse(url).netloc.lower()

        if domain.startswith("www."):
            domain = domain[4:]

        return any(
            domain == trusted or domain.endswith("." + trusted)
            for trusted in TRUSTED_DOMAINS
        )

    except Exception:
        return False


# ============================================================
# 3. GEMINI INITIALIZATION
# ============================================================

print("\nInitializing Gemini...")

llm = ChatGoogleGenerativeAI(
    model=MODEL_NAME,
    google_api_key=GOOGLE_API_KEY,
    max_retries=0
)

print("Gemini initialized successfully!")


# ============================================================
# 4. STRUCTURED OUTPUT MODELS
# ============================================================

SentimentType = Literal[
    "Positive",
    "Neutral",
    "Negative",
    "Insufficient Data"
]


class StateAnalysis(BaseModel):
    """Gemini analysis. Sources are returned as research numbers."""

    state: str

    cultural_sentiment: SentimentType

    harvesting_sentiment: SentimentType

    business_sentiment: SentimentType

    estimated_revenue_crore: Optional[float] = None

    revenue_scope: Optional[str] = None

    revenue_evidence: Optional[str] = None

    overall_sentiment: SentimentType

    source_indices: list[int] = Field(default_factory=list)

    key_observations: list[str] = Field(default_factory=list)


class StateSentiment(BaseModel):
    """Final state result with original source URLs."""

    state: str

    cultural_sentiment: SentimentType

    harvesting_sentiment: SentimentType

    business_sentiment: SentimentType

    estimated_revenue_crore: Optional[float] = None

    revenue_scope: Optional[str] = None

    revenue_evidence: Optional[str] = None

    overall_sentiment: SentimentType

    sources: list[str] = Field(default_factory=list)

    key_observations: list[str] = Field(default_factory=list)


class FinalReport(BaseModel):
    festival: str
    festival_year: int
    analysis_date: str
    states: list[StateSentiment]
    total_revenue_crore: Optional[float] = None
    overall_regional_sentiment: SentimentType
    research_limitations: list[str] = Field(default_factory=list)


structured_llm = llm.with_structured_output(StateAnalysis)


# ============================================================
# 5. GOOGLE NEWS RSS SEARCH
# ============================================================

def search_web(query):

    results = []

    try:
        search_url = (
            "https://news.google.com/rss/search?q="
            + urllib.parse.quote(query)
            + "&hl=en-IN&gl=IN&ceid=IN:en"
        )

        request = urllib.request.Request(
            search_url,
            headers={"User-Agent": "Mozilla/5.0"}
        )

        with urllib.request.urlopen(request, timeout=25) as response:
            xml_data = response.read()

        root = ET.fromstring(xml_data)

        for item in root.findall(".//item"):

            title = item.findtext("title", "").strip()
            link = item.findtext("link", "").strip()
            snippet = item.findtext("description", "").strip()
            published_date = item.findtext("pubDate", "").strip()

            source_element = item.find("source")

            publisher_url = ""
            publisher_name = ""

            if source_element is not None:
                publisher_url = source_element.get("url", "")
                publisher_name = source_element.text or ""

            if not title or not link:
                continue

            # Exclude results from known untrusted publishers.
            if publisher_url and not is_trusted_source(publisher_url):
                continue

            results.append({
                "title": title,
                "snippet": snippet[:500],
                "link": link,
                "publisher": publisher_name,
                "publisher_url": publisher_url,
                "published_date": published_date
            })

    except Exception as error:
        print("Search error:", error)

    return results


# ============================================================
# 6. COLLECT RESEARCH FOR EACH STATE
# ============================================================

def collect_research(state):

    all_results = []
    seen_urls = set()

    festival = FESTIVAL_TERMS[state]

    queries = [
        f"{state} {festival} 2027 festival celebrations news",
        f"{state} {festival} 2027 business market sales news",
        f"{state} 2026 2027 paddy harvest agriculture news",
        f"{state} 2026 2027 sugarcane production farmer news",
        f"{state} {festival} textile retail food tourism business",
        f"{state} Sankranti Pongal 2027 agricultural market news"
    ]

    print(f"\nCollecting research for {state}...")

    for query in queries:

        print("Searching:", query)

        results = search_web(query)

        for item in results:

            if item["link"] not in seen_urls:
                seen_urls.add(item["link"])
                all_results.append(item)

            if len(all_results) >= MAX_RESULTS_PER_STATE:
                break

        if len(all_results) >= MAX_RESULTS_PER_STATE:
            break

    print(
        f"Research collected for {state}: "
        f"{len(all_results)} results"
    )

    return all_results


# ============================================================
# 7. REVENUE CLASSIFICATION
# ============================================================

def classify_revenue(revenue):

    if revenue is None:
        return "Insufficient Data"

    if revenue > 10:
        return "Positive"

    if revenue >= 5:
        return "Neutral"

    return "Negative"


# ============================================================
# 8. INSUFFICIENT DATA RESULT
# ============================================================

def insufficient_data_result(state, research=None):

    sources = [
        item["link"] for item in (research or [])
        if item.get("link")
    ]

    return StateSentiment(
        state=state,
        cultural_sentiment="Insufficient Data",
        harvesting_sentiment="Insufficient Data",
        business_sentiment="Insufficient Data",
        estimated_revenue_crore=None,
        revenue_scope=None,
        revenue_evidence=None,
        overall_sentiment="Insufficient Data",
        sources=sources,
        key_observations=[
            "There was not enough reliable evidence to complete this analysis."
        ]
    )


# ============================================================
# 9. ANALYZE ONE STATE USING GEMINI
# ============================================================

def analyze_state(state, research):

    print(f"\nAnalyzing {state} using Gemini...")

    if not research:
        print("No research results available.")
        return insufficient_data_result(state)

    # Give every research result a number.
    numbered_research = []

    for index, item in enumerate(research):
        numbered_research.append({
            "source_index": index,
            "title": item["title"],
            "snippet": item["snippet"],
            "publisher": item["publisher"],
            "published_date": item["published_date"],
            "url": item["link"]
        })

    research_text = json.dumps(
        numbered_research,
        ensure_ascii=False,
        indent=2
    )

    prompt = f"""
You are an expert research analyst.

Analyze cultural, harvesting and business sentiment for
the upcoming {FESTIVAL_TERMS[state]} festival in {state}.

Festival year: {FESTIVAL_YEAR}

Use ONLY the research supplied below.

RESEARCH:
{research_text}

ANALYSIS:

1. CULTURAL SENTIMENT:
Analyze traditions, celebrations and public participation.

2. HARVESTING SENTIMENT:
Analyze paddy, sugarcane, agricultural production and farmer activity.

3. BUSINESS SENTIMENT:
Analyze festival-related retail, textiles, food, tourism and markets.

4. REVENUE:
Estimate festival-linked revenue in Indian Rupees crore ONLY
when the supplied research clearly supports the figure.

Revenue classification:
- Above 10 crore: Positive.
- 5 to 10 crore: Neutral.
- Below 5 crore: Negative.

Never invent revenue.
Do not use unrelated economic figures, illegal betting,
seized money, contraband or unrelated business revenue.

If revenue is unsupported, return null for:
estimated_revenue_crore, revenue_scope and revenue_evidence.

5. OVERALL SENTIMENT:
Use the available cultural, harvesting and business evidence.
If there is not enough evidence, return Insufficient Data.

6. SOURCE SELECTION:
Return source_indices as a list of the research numbers
that support your observations.

IMPORTANT:
- Use only the source numbers supplied above.
- Do not return URLs.
- Do not invent source numbers.
- If no source supports an observation, do not make that claim.
- Prefer information relevant to the requested state.
- Clearly distinguish 2027 information from older background information.
- Older information must not be presented as confirmed 2027 facts.
- If evidence is weak or unrelated, use Insufficient Data.

Return the required structured result.
"""

    result = None

    for attempt in range(2):

        try:
            print(f"Gemini attempt: {attempt + 1}/2")

            result = structured_llm.invoke(prompt)
            break

        except Exception as error:

            error_message = str(error).upper()
            print("Gemini error:", error)

            if (
                "429" in error_message
                or "RESOURCE_EXHAUSTED" in error_message
            ):
                if attempt == 0:
                    print("Rate limit reached. Waiting 45 seconds...")
                    time.sleep(45)

            elif (
                "503" in error_message
                or "UNAVAILABLE" in error_message
            ):
                if attempt == 0:
                    print("Gemini is busy. Waiting 10 seconds...")
                    time.sleep(10)

            else:
                break

    if result is None:
        print(f"Gemini analysis unavailable for {state}.")
        return insufficient_data_result(state, research)

    if result.state.strip().lower() != state.strip().lower():
        print("State validation failed.")
        return insufficient_data_result(state, research)

    # Convert Gemini's source numbers into original URLs.
    verified_sources = []

    for index in result.source_indices:

        if (
            isinstance(index, int)
            and 0 <= index < len(research)
        ):
            url = research[index]["link"]

            if url not in verified_sources:
                verified_sources.append(url)

    if not verified_sources:
        print("Gemini did not identify supporting research sources.")
        return insufficient_data_result(state, research)

    # Revenue must have a figure, scope and evidence.
    revenue = result.estimated_revenue_crore
    revenue_scope = result.revenue_scope
    revenue_evidence = result.revenue_evidence

    if (
        revenue is None
        or revenue < 0
        or not revenue_scope
        or not revenue_evidence
    ):
        revenue = None
        revenue_scope = None
        revenue_evidence = None

    else:
        # Require the evidence quote to appear in supplied research.
        research_content = " ".join(
            item["title"] + " " + item["snippet"]
            for item in research
        )

        if revenue_evidence.strip().lower() not in research_content.lower():
            revenue = None
            revenue_scope = None
            revenue_evidence = None

    # If all three sentiment categories lack evidence,
    # do not accept an overall classification.
    sentiments = [
        result.cultural_sentiment,
        result.harvesting_sentiment,
        result.business_sentiment
    ]

    if all(value == "Insufficient Data" for value in sentiments):
        overall = "Insufficient Data"
    else:
        overall = result.overall_sentiment

    final_result = StateSentiment(
        state=state,
        cultural_sentiment=result.cultural_sentiment,
        harvesting_sentiment=result.harvesting_sentiment,
        business_sentiment=result.business_sentiment,
        estimated_revenue_crore=revenue,
        revenue_scope=revenue_scope,
        revenue_evidence=revenue_evidence,
        overall_sentiment=overall,
        sources=verified_sources,
        key_observations=result.key_observations
    )

    print(f"{state} analysis completed: {final_result.overall_sentiment}")

    return final_result


# ============================================================
# 10. GENERATE FINAL REGIONAL REPORT
# ============================================================

def generate_report(state_results):

    available_results = [
        item for item in state_results
        if item.overall_sentiment != "Insufficient Data"
    ]

    # Calculate total revenue only when all five states
    # have comparable, verified revenue estimates.

    revenue_values = [
        item.estimated_revenue_crore for item in state_results
    ]

    revenue_scopes = [
        item.revenue_scope for item in state_results
    ]

    total_revenue = None

    if (
        len(state_results) == len(STATES)
        and all(value is not None for value in revenue_values)
        and all(scope is not None for scope in revenue_scopes)
        and len(set(revenue_scopes)) == 1
    ):
        total_revenue = sum(revenue_values)

    # Require at least three analyzed states before
    # assigning a regional sentiment.

    if len(available_results) < 3:
        regional_sentiment = "Insufficient Data"

    else:

        sentiment_counts = {
            "Positive": 0,
            "Neutral": 0,
            "Negative": 0
        }

        for item in available_results:
            if item.overall_sentiment in sentiment_counts:
                sentiment_counts[item.overall_sentiment] += 1

        highest_count = max(sentiment_counts.values())

        winners = [
            sentiment
            for sentiment, count in sentiment_counts.items()
            if count == highest_count
        ]

        regional_sentiment = (
            winners[0] if len(winners) == 1 else "Neutral"
        )

    # Record limitations.

    limitations = []

    for item in state_results:

        if item.overall_sentiment == "Insufficient Data":
            limitations.append(
                f"Insufficient reliable analysis for {item.state}."
            )

        if item.estimated_revenue_crore is None:
            limitations.append(
                f"Festival-linked revenue was not verified for {item.state}."
            )

    if len(available_results) < 3:
        limitations.append(
            "Fewer than three states had sufficient analysis "
            "for a reliable regional sentiment classification."
        )

    if total_revenue is None:
        limitations.append(
            "Regional revenue was not calculated because comparable "
            "verified revenue estimates for all five states were unavailable."
        )

    return FinalReport(
        festival="Sankranti and Pongal",
        festival_year=FESTIVAL_YEAR,
        analysis_date=str(today),
        states=state_results,
        total_revenue_crore=total_revenue,
        overall_regional_sentiment=regional_sentiment,
        research_limitations=limitations
    )


# ============================================================
# 11. SAVE JSON REPORT
# ============================================================

def save_report(report):

    report_data = report.model_dump()

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            report_data,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nReport saved successfully!")
    print("Output file:", OUTPUT_FILE)


# ============================================================
# 12. MAIN PROGRAM
# ============================================================

def main():

    print("\n========================================")
    print(" SANKRANTI BUSINESS SENTIMENT ANALYSIS ")
    print("========================================")

    print("Festival year:", FESTIVAL_YEAR)

    state_results = []

    for state in STATES:

        print("\n----------------------------------------")
        print("STATE:", state)
        print("----------------------------------------")

        research = collect_research(state)

        analysis = analyze_state(state, research)

        state_results.append(analysis)

        print("\nState result:")
        print(
            json.dumps(
                analysis.model_dump(),
                indent=4,
                ensure_ascii=False
            )
        )

        time.sleep(2)

    final_report = generate_report(state_results)

    save_report(final_report)

    print("\n========================================")
    print(" FINAL REGIONAL SENTIMENT")
    print("========================================")

    print(final_report.overall_regional_sentiment)

    print(
        "\nTotal revenue (crore):",
        final_report.total_revenue_crore
    )

    print("\nAnalysis completed!")


# ============================================================
# 13. PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
