import os
import re
import json
import time
import html
import urllib.request
import urllib.parse
import urllib.error
import xml.etree.ElementTree as ET

from datetime import datetime, timezone, date
from difflib import SequenceMatcher
from email.utils import parsedate_to_datetime
from typing import Optional, Literal, List

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from google import genai
from google.genai import types


# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

FESTIVAL_YEAR = 2027
MAX_RESULTS_PER_QUERY = 5
MAX_SOURCES_PER_STATE = 12
REQUEST_DELAY_SECONDS = 1.2
MAX_RETRIES = 3
MIN_ARTICLE_DATE = date(2025, 1, 1)
# Evidence published from this date onward is considered current pre-festival context.
# It is still not realized 2027 revenue unless the strict revenue checks pass.
CURRENT_EVIDENCE_START = date(2026, 10, 1)
OUTPUT_FILE = "sankranti_business_sentiment_report.json"

STATES = {
    "Andhra Pradesh": ["Sankranti", "Makar Sankranti"],
    "Telangana": ["Sankranti", "Makar Sankranti"],
    "Tamil Nadu": ["Pongal", "Thai Pongal"],
    "Kerala": ["Makara Sankranti", "Makaravilakku"],
    "Karnataka": ["Suggi Sankranti", "Sankranti"],
}

# State names are not always present in article snippets. These aliases
# help identify articles about major cities/markets in each project state.
STATE_ALIASES = {
    "Andhra Pradesh": ["andhra pradesh", "ap", "vijayawada", "visakhapatnam", "vizag", "tirupati", "guntur", "rajahmundry", "kakinada", "nellore"],
    "Telangana": ["telangana", "hyderabad", "warangal", "karimnagar", "nizamabad", "khammam"],
    "Tamil Nadu": ["tamil nadu", "tasmac", "chennai", "coimbatore", "madurai", "salem", "tiruchirappalli", "trichy", "tiruppur", "erode"],
    "Kerala": ["kerala", "sabarimala", "thiruvananthapuram", "trivandrum", "kochi", "ernakulam", "kollam", "kottayam", "thrissur", "palakkad"],
    "Karnataka": ["karnataka", "bengaluru", "bangalore", "mysuru", "mysore", "hubballi", "dharwad", "belagavi", "mangaluru", "udupi"],
}

BUSINESS_TERMS = [
    "sales", "sale", "demand", "market", "retail", "shopping", "consumer",
    "spending", "purchase", "purchases", "business", "revenue", "turnover",
    "trade", "trader", "traders", "price", "prices", "sugarcane", "clothing",
    "textile", "garment", "sweet", "sweets", "grocery", "festival season",
    "buyers", "customers", "bookings", "occupancy", "transactions", "kite",
    "cattle", "livestock", "agriculture", "harvest", "footfall", "procurement"
]

IRRELEVANT_TERMS = [
    "accident", "killed", "death", "dead", "injured", "injury", "hospitalized",
    "manja cuts", "manja string", "bank holiday", "bank holidays", "holiday list",
    "greeting cards", "festival wishes", "happy pongal", "travel guide", "places to visit"
]

REVENUE_THRESHOLDS = {"positive_above": 10.0, "neutral_minimum": 5.0}


# ============================================================
# PYDANTIC DATA MODELS
# ============================================================

class EvidenceFinding(BaseModel):
    source_id: int = Field(description="ID of the source supporting this finding")
    finding: str = Field(description="A concise business-related finding")
    exact_quote: str = Field(description="Exact excerpt copied from source title or snippet")


class StateBusinessAnalysis(BaseModel):
    consumer_spending: List[EvidenceFinding] = Field(default_factory=list)
    market_demand: List[EvidenceFinding] = Field(default_factory=list)
    sales_trends: List[EvidenceFinding] = Field(default_factory=list)
    qualitative_business_outlook: Literal["Positive", "Neutral", "Negative", "Insufficient Data"]
    business_summary: str
    revenue_quote: Optional[str] = None
    revenue_source_id: Optional[int] = None
    revenue_period: Optional[str] = None
    revenue_scope: Optional[str] = None
    revenue_is_festival_specific: bool = False
    revenue_is_actual_not_forecast: bool = False


# ============================================================
# GEMINI INITIALIZATION
# ============================================================

def initialize_gemini():
    """Initialize the official Google GenAI SDK client."""
    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY is missing. Add it to your .env file.")

    print("Initializing Google Gemini...")
    client = genai.Client(api_key=GOOGLE_API_KEY)
    print("Gemini client initialized successfully!")
    return client


def generate_structured_analysis(client, prompt):
    """Generate and validate structured output with the official Google GenAI SDK."""
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",
            response_schema=StateBusinessAnalysis,
        ),
    )

    # The SDK may parse the Pydantic response automatically.
    if response.parsed is not None:
        if isinstance(response.parsed, StateBusinessAnalysis):
            return response.parsed
        return StateBusinessAnalysis.model_validate(response.parsed)

    # Fallback: validate the JSON text returned by Gemini.
    if not response.text:
        raise ValueError("Gemini returned an empty response.")

    return StateBusinessAnalysis.model_validate_json(response.text)


# ============================================================
# TEXT AND RELEVANCE HELPERS
# ============================================================

def repair_mojibake(value):
    """Repair common UTF-8 text that was decoded with the wrong encoding."""
    replacements = {
        "â‚¹": "₹",
        "â€˜": "‘",
        "â€™": "’",
        "â€œ": "“",
        "â€": "”",
        "â€“": "–",
        "â€”": "—",
        "â€¦": "…",
        "â€‹": "",
        "Â": "",
    }
    for wrong, right in replacements.items():
        value = value.replace(wrong, right)
    return value


def clean_text(value):
    if not value:
        return ""
    value = html.unescape(value)
    value = repair_mojibake(value)
    value = re.sub(r"<[^>]+>", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def normalized_text(value):
    value = clean_text(value).casefold()
    value = re.sub(r"[^\w₹]+", " ", value, flags=re.UNICODE)
    return re.sub(r"\s+", " ", value).strip()


def contains_alias(text, aliases):
    """Match whole words so short aliases such as AP do not match inside words."""
    for alias in aliases:
        alias = alias.casefold().strip()
        if not alias:
            continue
        if re.search(r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])", text):
            return True
    return False


def is_relevant_article(item, state):
    """Require the correct local festival, a business signal and state evidence."""
    text = normalized_text(item.get("title", "") + " " + item.get("snippet", ""))
    festival_terms = [normalized_text(term) for term in STATES[state]]
    has_festival = any(term and term in text for term in festival_terms)
    has_business_context = any(term in text for term in BUSINESS_TERMS)
    has_location = contains_alias(text, STATE_ALIASES[state])
    has_irrelevant_context = any(term in text for term in IRRELEVANT_TERMS)

    # All three positive checks are required. This prevents a general Sankranti
    # article from being attributed to a state just because it appeared in a query.
    return has_festival and has_business_context and has_location and not has_irrelevant_context


def is_recent_article(item):
    published = parse_published_date(item.get("published_date", ""))
    if published is None:
        return False
    published_date = date.fromisoformat(published)
    return MIN_ARTICLE_DATE <= published_date <= date.today()


def is_duplicate_article(candidate, existing_items):
    candidate_title = normalized_text(candidate.get("title", ""))
    candidate_url = candidate.get("url", "").split("?")[0].rstrip("/")
    for existing in existing_items:
        existing_url = existing.get("url", "").split("?")[0].rstrip("/")
        if candidate_url and candidate_url == existing_url:
            return True
        existing_title = normalized_text(existing.get("title", ""))
        if candidate_title and existing_title:
            if candidate_title == existing_title:
                return True
            if SequenceMatcher(None, candidate_title, existing_title).ratio() >= 0.88:
                return True
    return False

def parse_published_date(value):
    if not value:
        return None
    try:
        parsed = parsedate_to_datetime(value)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.date().isoformat()
    except (TypeError, ValueError, OverflowError):
        return None



def classify_source_evidence(item):
    """Label evidence by date and whether it reports activity or only a proposal."""
    published = parse_published_date(item.get("published_date", ""))
    if not published:
        return "Undated Context"

    published_day = date.fromisoformat(published)
    text = normalized_text(item.get("title", "") + " " + item.get("snippet", ""))

    proposal_terms = [
        "proposes", "proposal", "weighs", "considering", "considers",
        "plans to", "planned", "may introduce", "could introduce",
        "subsidised", "subsidized", "under consideration"
    ]
    if any(term in text for term in proposal_terms):
        return "Policy Proposal"

    commercial_activity_terms = [
        "sales", "sale", "sold", "revenue", "turnover", "purchases",
        "buyers", "customers", "demand", "market activity", "markets",
        "footfall", "bookings", "occupancy", "transactions", "prices",
        "traders", "shopping", "retail", "procurement", "harvest"
    ]
    has_activity = any(term in text for term in commercial_activity_terms)

    if published_day >= CURRENT_EVIDENCE_START and has_activity:
        return "Current Business Indicator"
    if published_day < CURRENT_EVIDENCE_START and has_activity:
        return "Historical Business Indicator"
    return "Context Only"


def determine_research_status(sources):
    """Describe the evidence window without implying that historical sources are current."""
    if not sources:
        return "Insufficient Data"
    if any(source.get("evidence_type") == "Current Business Indicator" for source in sources):
        return "Current Business Evidence Available"
    if any(source.get("evidence_type") in {
        "Historical Business Indicator", "Policy Proposal", "Context Only", "Undated Context"
    } for source in sources):
        return "Historical Indicators Available"
    return "Insufficient Data"


# ============================================================
# GOOGLE NEWS RSS SEARCH
# ============================================================

def search_google_news(query):
    encoded_query = urllib.parse.quote(query)
    url = (
        "https://news.google.com/rss/search?"
        f"q={encoded_query}&hl=en-IN&gl=IN&ceid=IN:en"
    )
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})

    for attempt in range(MAX_RETRIES):
        try:
            with urllib.request.urlopen(request, timeout=25) as response:
                xml_data = response.read()

            root = ET.fromstring(xml_data)
            results = []

            for item in root.findall(".//item"):
                title = clean_text(item.findtext("title", ""))
                link = (item.findtext("link", "") or "").strip()
                published = item.findtext("pubDate", "") or ""
                description = clean_text(item.findtext("description", ""))
                source_element = item.find("source")
                publisher = clean_text(source_element.text) if source_element is not None else "Unknown publisher"

                if not title or not link:
                    continue

                results.append({
                    "title": title,
                    "url": link,
                    "publisher": publisher,
                    "published_date": published,
                    "snippet": description,
                })
                if len(results) >= MAX_RESULTS_PER_QUERY:
                    break

            return results

        except urllib.error.HTTPError as error:
            retry_after = error.headers.get("Retry-After") if error.headers else None
            wait_seconds = int(retry_after) if retry_after and retry_after.isdigit() else (2 ** (attempt + 1))
            print(f"Google News HTTP error {error.code} (attempt {attempt + 1}/{MAX_RETRIES}).")
            if attempt < MAX_RETRIES - 1:
                time.sleep(min(wait_seconds, 30))
        except (urllib.error.URLError, TimeoutError, ET.ParseError, OSError) as error:
            print(f"News search failed (attempt {attempt + 1}/{MAX_RETRIES}): {error}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** (attempt + 1))

    return []


# ============================================================
# COLLECT BUSINESS RESEARCH
# ============================================================

def collect_state_research(state):
    all_results = []
    print("\nResearching:", state)

    for festival in STATES[state]:
        queries = [
            f'"{festival}" "{state}" (sales OR market OR demand OR shopping) after:2024-12-31',
            f'"{festival}" "{state}" (retail OR consumer spending OR traders OR turnover) after:2024-12-31',
            f'"{festival}" "{state}" (sugarcane OR clothing OR sweets OR grocery OR procurement) after:2024-12-31',
        ]

        for query in queries:
            print("Searching:", query)
            results = search_google_news(query)

            for result in results:
                if not is_recent_article(result):
                    continue
                if not is_relevant_article(result, state):
                    continue
                if is_duplicate_article(result, all_results):
                    continue
                all_results.append(result)

            time.sleep(REQUEST_DELAY_SECONDS)

    all_results.sort(
        key=lambda item: parse_published_date(item.get("published_date")) or "0000-00-00",
        reverse=True,
    )
    return all_results[:MAX_SOURCES_PER_STATE]


# ============================================================
# VALIDATE SOURCE QUOTES
# ============================================================

def validate_findings(findings, sources):
    valid_findings = []
    source_map = {source["source_id"]: source for source in sources}

    for finding in findings:
        source = source_map.get(finding.source_id)
        if not source:
            continue

        source_text = normalized_text(source["title"] + " " + source["snippet"])
        quote = normalized_text(finding.exact_quote)

        if quote and len(quote) >= 10 and quote in source_text:
            valid_findings.append({
                "source_id": finding.source_id,
                "finding": finding.finding,
                "evidence_reference": finding.exact_quote,
            })

    return valid_findings


# ============================================================
# EXTRACT VERIFIED REVENUE
# ============================================================

def extract_revenue_in_crores(quote):
    if not quote:
        return None

    # Explicit Indian currency is mandatory. \u20B9 is the rupee symbol.
    currency_pattern = r"(?:\u20B9|rs\.?|inr)"
    if not re.search(currency_pattern, quote, re.IGNORECASE):
        return None

    amount_pattern = re.compile(
        r"(?:\u20B9|rs\.?|inr)\s*"
        r"([0-9][0-9,]*(?:\.[0-9]+)?)\s*"
        r"(lakh\s+crores?|crores?|cr\b|lakhs?|millions?|billions?)\b",
        re.IGNORECASE,
    )
    match = amount_pattern.search(quote)
    if not match:
        return None

    number = float(match.group(1).replace(",", ""))
    unit = re.sub(r"\s+", " ", match.group(2).lower()).strip()

    if unit.startswith("lakh crore"):
        return number * 100000
    if unit in ("crore", "crores", "cr"):
        return number
    if unit in ("lakh", "lakhs"):
        return number * 0.01
    if unit in ("million", "millions"):
        return number * 0.1
    if unit in ("billion", "billions"):
        return number * 100
    return None


def classify_revenue(revenue):
    if revenue is None:
        return "Insufficient Data"
    if revenue > REVENUE_THRESHOLDS["positive_above"]:
        return "Positive"
    if revenue >= REVENUE_THRESHOLDS["neutral_minimum"]:
        return "Neutral"
    return "Negative"


# ============================================================
# VERIFY FESTIVAL-SPECIFIC REVENUE
# ============================================================

def validate_revenue_claim(analysis, sources, state):
    quote = analysis.revenue_quote
    source_id = analysis.revenue_source_id

    if not quote or source_id is None:
        return None
    if not analysis.revenue_is_festival_specific or not analysis.revenue_is_actual_not_forecast:
        return None

    source_map = {source["source_id"]: source for source in sources}
    source = source_map.get(source_id)
    if not source:
        return None

    # A historical amount must never be counted as realized 2027 revenue.
    published = parse_published_date(source.get("published_date", ""))
    if published is None or int(published[:4]) < FESTIVAL_YEAR:
        return None
    if not analysis.revenue_period or str(FESTIVAL_YEAR) not in analysis.revenue_period:
        return None

    source_text = normalized_text(source["title"] + " " + source["snippet"])
    quote_text = normalized_text(quote)
    if not quote_text or quote_text not in source_text:
        return None

    # The source must be associated with the target state or one of its cities.
    if not contains_alias(source_text, STATE_ALIASES[state]):
        return None

    # The exact evidence must explicitly name the relevant festival.
    festival_keywords = [normalized_text(word) for word in STATES[state]]
    if not any(word in quote_text for word in festival_keywords):
        return None

    amount = extract_revenue_in_crores(quote)
    if amount is None:
        return None

    return {
        "amount_crores": round(amount, 2),
        "source_id": source_id,
        "exact_quote": quote,
        "period": analysis.revenue_period,
        "scope": analysis.revenue_scope,
        "classification": classify_revenue(amount),
    }


def extract_historical_revenue_mentions(sources, state):
    """List explicitly reported older revenue figures without treating them as 2027 revenue."""
    mentions = []
    currency_amount_pattern = re.compile(
        r"(?:₹|rs\.?|inr)\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*"
        r"(lakh\s+crores?|crores?|cr\b|lakhs?|millions?|billions?)\b",
        re.IGNORECASE,
    )

    for source in sources:
        source_text = clean_text(source.get("title", "") + " " + source.get("snippet", ""))
        normalized = normalized_text(source_text)
        festival_terms = [normalized_text(term) for term in STATES[state]]
        if not any(term in normalized for term in festival_terms):
            continue

        match = currency_amount_pattern.search(source_text)
        if not match:
            continue

        amount = extract_revenue_in_crores(match.group(0))
        if amount is None:
            continue

        published = parse_published_date(source.get("published_date", ""))
        published_year = int(published[:4]) if published else None
        state_attribution = contains_alias(normalized, STATE_ALIASES[state])
        mentions.append({
            "source_id": source["source_id"],
            "reported_amount_text": match.group(0),
            "reported_amount_crores": round(amount, 2),
            "published_year": published_year,
            "source_title": source["title"],
            "state_attribution_in_source": state_attribution,
            "counts_toward_2027_revenue": False,
            "note": "Historical reported figure only; not 2027 revenue and not included in regional consolidation.",
        })

    return mentions


# ============================================================
# AI BUSINESS ANALYSIS
# ============================================================

def analyze_state(model, state, research):
    if not research:
        return {
            "state": state,
            "status": "Insufficient Data",
            "current_business_indicator_count": 0,
            "independent_current_publishers": 0,
            "consumer_spending": [],
            "market_demand": [],
            "sales_trends": [],
            "qualitative_business_outlook": "Insufficient Data",
            "business_summary": "No relevant festival-related business sources were collected.",
            "verified_revenue": None,
            "historical_revenue_mentions": [],
            "sources": [],
        }

    sources = []
    for index, item in enumerate(research, start=1):
        sources.append({
            "source_id": index,
            **item,
            "evidence_type": classify_source_evidence(item),
        })

    prompt_sources = [
        {
            "source_id": item["source_id"],
            "title": item["title"],
            "publisher": item["publisher"],
            "published_date": item["published_date"],
            "snippet": item["snippet"],
            "url": item["url"],
        }
        for item in sources
    ]

    prompt = f"""
You are a careful business research analyst. Analyze Sankranti/Pongal-related
business evidence for {state}, India, for the 2027 festival.
Analysis date: {datetime.now().date()}.

The 2027 festival is upcoming. Historical reports and pre-festival indicators
must be labelled with their actual dates/periods and must not be described as
realized 2027 sales.

Analyze only these areas:
1. Consumer spending: reported festival shopping and consumer purchases.
2. Market demand: clothing, textiles, groceries, sweets, gifts, agricultural
   products, festival services and related market activity.
3. Sales trends: reported sales, turnover, transactions and year-on-year changes.

Evidence rules:
- Use only the supplied sources; do not invent data, dates, percentages or amounts.
- Each finding must cite a source_id and quote an exact excerpt from that source's
  title or snippet.
- Reject unrelated festivals, accident reports, holiday notices, greeting articles,
  generic travel guides and generic festive-season claims.
- For Kerala, Makaravilakku is in scope only when the source explicitly names it;
  Sabarimala seasonal business evidence must be tied to that named observance.
- Do not treat national figures as state-level figures.
- Demand, price increases, production values and forecasts are not realized revenue.
- If the supplied evidence is weak or indirect, say so in business_summary.
- A source published before 1 October 2026 is a historical indicator for this
  analysis, not current pre-festival evidence for the 2027 festival.
- A policy proposal, subsidy proposal or government consideration is not proof
  of realized sales or consumer spending.
- Do not infer a Positive, Neutral or Negative outlook from a single article,
  a cultural tradition, a crowd photograph/video, a proposed policy, or
  historical sales alone. Use Insufficient Data unless there are at least two
  independent, current, state-specific commercial indicators.
- Treat source headlines/snippets as evidence references, not verified full
  article quotations unless the exact text is present in the supplied source.

Revenue rules:
- Return revenue_quote only if a source published in or after {FESTIVAL_YEAR}
  explicitly states an actual, realized Indian Rupee revenue amount specifically
  attributable to the {FESTIVAL_YEAR} Sankranti/Pongal period in {state}.
- The quote must include the festival name, currency amount and unit, and
  evidence that the amount is actual realized revenue.
- Never infer revenue from demand, prices, sales growth percentages or estimates.
- If no source meets every condition, set revenue fields to null/false.

qualitative_business_outlook must be based on supported qualitative evidence,
not the revenue thresholds. Use Insufficient Data if evidence is too weak.

Return structured output matching the requested schema.

SOURCES:
{json.dumps(prompt_sources, ensure_ascii=False, indent=2)}
"""

    print(f"\nAnalyzing business sentiment for {state}...")
    try:
        analysis = generate_structured_analysis(model, prompt)

        consumer = validate_findings(analysis.consumer_spending, sources)
        demand = validate_findings(analysis.market_demand, sources)
        sales = validate_findings(analysis.sales_trends, sources)
        verified_revenue = validate_revenue_claim(analysis, sources, state)

        has_findings = bool(consumer or demand or sales)
        current_sources = [
            source for source in sources
            if source.get("evidence_type") == "Current Business Indicator"
        ]
        finding_source_ids = {
            item["source_id"] for item in (consumer + demand + sales)
        }
        current_finding_ids = {
            source_id for source_id in finding_source_ids
            if any(
                source["source_id"] == source_id
                and source.get("evidence_type") == "Current Business Indicator"
                for source in sources
            )
        }
        independent_publishers = {
            source.get("publisher", "").casefold().strip()
            for source in current_sources
            if source.get("source_id") in current_finding_ids
            and source.get("publisher")
        }

        # Require two independently published current commercial sources before
        # assigning a directional 2027 outlook. Otherwise keep it conservative.
        enough_current_evidence = (
            len(current_finding_ids) >= 2 and len(independent_publishers) >= 2
        )
        outlook = (
            analysis.qualitative_business_outlook
            if enough_current_evidence
            else "Insufficient Data"
        )
        research_status = determine_research_status(sources)
        summary = analysis.business_summary
        if not enough_current_evidence:
            summary = (
                summary.rstrip()
                + " The 2027 qualitative outlook is classified as Insufficient Data "
                  "because at least two independent current commercial indicators "
                  "were not available in the supplied evidence."
            )

        result = {
            "state": state,
            "status": research_status,
            "current_business_indicator_count": len(current_finding_ids),
            "independent_current_publishers": len(independent_publishers),
            "consumer_spending": consumer,
            "market_demand": demand,
            "sales_trends": sales,
            "qualitative_business_outlook": outlook,
            "business_summary": summary,
            "verified_revenue": verified_revenue,
            "historical_revenue_mentions": extract_historical_revenue_mentions(sources, state),
            "sources": sources,
        }

        print("Analysis completed:", state)
        if verified_revenue:
            print("Verified revenue:", verified_revenue["amount_crores"], "crores")
        else:
            print("No verified festival-specific revenue.")
        return result

    except Exception as error:
        print(f"Analysis failed for {state}: {error}")
        return {
            "state": state,
            "status": "Analysis Error",
            "current_business_indicator_count": 0,
            "independent_current_publishers": 0,
            "consumer_spending": [],
            "market_demand": [],
            "sales_trends": [],
            "qualitative_business_outlook": "Insufficient Data",
            "business_summary": str(error),
            "verified_revenue": None,
            "historical_revenue_mentions": extract_historical_revenue_mentions(sources, state),
            "sources": sources,
        }


# ============================================================
# REGIONAL REVENUE CONSOLIDATION
# ============================================================

def calculate_regional_revenue(state_results):
    verified = []
    for result in state_results:
        revenue = result.get("verified_revenue")
        if revenue is not None:
            verified.append({"state": result["state"], "amount_crores": revenue["amount_crores"]})

    partial_total = round(sum(item["amount_crores"] for item in verified), 2)
    if len(verified) != len(STATES):
        return {
            "total_revenue_crores": None,
            "partial_verified_revenue_crores": partial_total if verified else None,
            "partial_total_note": "Partial sum only; not the complete five-state regional revenue.",
            "classification": "Insufficient Data",
            "verified_states": len(verified),
            "required_states": len(STATES),
            "verified_state_amounts": verified,
            "reason": "A complete regional total requires verified festival-specific revenue for all five project states.",
        }

    total = round(sum(item["amount_crores"] for item in verified), 2)
    return {
        "total_revenue_crores": total,
        "partial_verified_revenue_crores": total,
        "partial_total_note": "All five project states have verified figures; this is the complete project-region total.",
        "classification": classify_revenue(total),
        "verified_states": len(verified),
        "required_states": len(STATES),
        "verified_state_amounts": verified,
        "reason": "Total includes one verified state-specific festival revenue figure for each project state.",
    }


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():
    print("=" * 65)
    print("SANKRANTI BUSINESS SENTIMENT ANALYSIS")
    print("=" * 65)
    print("Festival year:", FESTIVAL_YEAR)
    print("Analysis date:", datetime.now().strftime("%Y-%m-%d"))
    print("Research scope:", ", ".join(STATES.keys()))
    print("=" * 65)

    try:
        model = initialize_gemini()
    except Exception as error:
        print("Gemini initialization failed:", error)
        return

    state_results = []
    for state in STATES:
        research = collect_state_research(state)
        print(f"Relevant research sources collected for {state}: {len(research)}")
        result = analyze_state(model, state, research)
        state_results.append(result)

    regional_revenue = calculate_regional_revenue(state_results)
    report = {
        "project_name": "Sankranti Business Sentiment Analysis",
        "festival": "Sankranti and Pongal",
        "festival_year": FESTIVAL_YEAR,
        "analysis_date": datetime.now().isoformat(),
        "currency": "INR",
        "revenue_unit": "Crores",
        "research_scope": "Five South Indian states: Andhra Pradesh, Telangana, Tamil Nadu, Kerala and Karnataka",
        "research_method": "Date-filtered Google News RSS collection, strict festival/state/business relevance checks, duplicate removal, historical/current evidence labeling and structured Google Gemini analysis using the official Google GenAI SDK",
        "classification_thresholds": {
            "positive": "Above ₹10 crore",
            "neutral": "₹5 crore to ₹10 crore inclusive",
            "negative": "Below ₹5 crore",
            "unavailable": "Insufficient Data",
        },
        "states": state_results,
        "regional_revenue": regional_revenue,
        "important_limitation": (
            "The 2027 festival is upcoming. Historical revenue mentions are listed separately and never counted as 2027 revenue. "
            "Verified 2027 revenue requires a source published in or after the festival year, an explicit 2027 period, "
            "a currency amount and unit, and state/festival attribution. Historical sales and pre-festival demand indicators "
            "are not realized 2027 festival revenue. A partial verified sum, if present, is not classified as the complete "
            "five-state regional total. Sources are filtered to 2025 onward and require a state/city alias, festival term "
            "and business indicator; duplicate and clearly unrelated articles are removed. Evidence published before "
            "1 October 2026 is labeled historical for the 2027 outlook. Policy proposals are not treated as realized "
            "commercial activity. A directional qualitative outlook requires at least two independent current "
            "state-specific commercial sources with validated findings. Finding evidence_reference values are excerpts "
            "from supplied headlines/snippets, not independently verified full-article quotations."
        ),
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\n" + "=" * 65)
    print("FINAL REGIONAL BUSINESS REVENUE")
    print("=" * 65)
    print("Total revenue:", regional_revenue["total_revenue_crores"])
    print("Classification:", regional_revenue["classification"])
    print("Verified states:", regional_revenue["verified_states"], "/", regional_revenue["required_states"])
    print("\nReport saved successfully:")
    print(OUTPUT_FILE)
    print("=" * 65)


if __name__ == "__main__":
    main()
