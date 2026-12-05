# Sankranti Sentiment Analysis

## Project Overview

Sankranti Sentiment Analysis is a Python-based project that analyzes cultural, harvesting, and business sentiment related to the upcoming 2027 Sankranti and Pongal festivals across five South Indian states.

The project uses LangChain and Google Gemini to analyze news information and generate a structured sentiment report.

## States Covered

- Andhra Pradesh
- Telangana
- Tamil Nadu
- Kerala
- Karnataka

## Key Features

- Cultural sentiment analysis
- Harvesting and agricultural sentiment analysis
- Business and market sentiment analysis
- Google News RSS-based research collection
- AI-powered analysis using Google Gemini
- Structured JSON report generation
- Source references for research findings
- Evidence-based revenue reporting

## Technologies Used

- Python
- LangChain
- Google Gemini API
- Pydantic
- Google News RSS
- JSON
- python-dotenv

## Sentiment Classification

| Revenue | Sentiment |
|---|---|
| Above ₹10 crore | Positive |
| ₹5 crore – ₹10 crore | Neutral |
| Below ₹5 crore | Negative |

Revenue is reported only when supporting evidence is available. Unverified figures are not fabricated.

## Project Files

- `sankranti_sentiment.py` – Main Python program
- `sankranti_sentiment_report.json` – Generated analysis report
- `.gitignore` – Excludes private and unnecessary files

## Installation

1. Clone this repository.
2. Create and activate a Python virtual environment.
3. Install the required dependencies.
4. Add your Google Gemini API key to a `.env` file.
5. Run `python sankranti_sentiment.py`.

## Output

The program generates `sankranti_sentiment_report.json`, containing state-wise sentiment, observations, source references, and supported revenue estimates.

## Limitations

Results depend on the availability and relevance of collected news. Festival-specific revenue data may not be publicly available, so some revenue estimates may remain unavailable.

## Author

**Gunti Sridevi**

GitHub: https://github.com/sridevigunti18