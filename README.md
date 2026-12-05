# Sankranti Sentiment Analysis

## Project Overview

Sankranti Sentiment Analysis is a Python-based project that analyzes the cultural, harvesting, and business sentiment surrounding the upcoming 2027 Sankranti and Pongal festivals across five South Indian states.

The project uses LangChain and Google Gemini to analyze collected news information and generate a structured sentiment report.

## States Covered

- Andhra Pradesh – Sankranti
- Telangana – Sankranti
- Tamil Nadu – Pongal
- Kerala – Makara Sankranti
- Karnataka – Suggi Sankranti

## Key Features

- Collects festival-related news using Google News RSS.
- Analyzes cultural sentiment.
- Evaluates harvesting and agricultural sentiment.
- Examines business and market sentiment.
- Uses Google Gemini through LangChain for AI-based analysis.
- Generates structured JSON output.
- Includes source references for collected research.
- Avoids calculating revenue when reliable supporting evidence is unavailable.

## Technologies Used

- Python
- LangChain
- Google Gemini API
- Pydantic
- Google News RSS
- JSON
- python-dotenv

## Sentiment Classification

The project uses the following revenue-based classification criteria when reliable revenue evidence is available:

| Revenue | Classification |
|---|---|
| More than ₹10 crore | Positive |
| ₹5 crore to ₹10 crore | Neutral |
| Less than ₹5 crore | Negative |

**Note:** Revenue is reported only when supporting evidence is available. Missing or unverified revenue figures are represented as `null`, rather than being fabricated.

## Project Structure

```text
Sankranti-Sentiment-Analysis/
│
├── sankranti_sentiment.py
├── sankranti_sentiment_report.json
├── .gitignore
└── README.md
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/sridevigunti18/Sankranti-Sentiment-Analysis.git
```

### 2. Open the project folder

```bash
cd Sankranti-Sentiment-Analysis
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install langchain langchain-google-genai python-dotenv pydantic
```

### 6. Configure the API key

Create a `.env` file in the project directory:

```env
GOOGLE_API_KEY=your_google_api_key
```

Replace the placeholder with your own Google Gemini API key.

**Security:** Never upload your `.env` file or expose your API key on GitHub.

### 7. Run the project

```bash
python sankranti_sentiment.py
```

The generated analysis report is saved as:

```text
sankranti_sentiment_report.json
```

## Output

The JSON report contains:

- State-wise sentiment classification
- Cultural sentiment
- Harvesting sentiment
- Business sentiment
- Research observations
- Source references
- Revenue estimates, when supported by evidence
- Overall regional sentiment

## Limitations

- Results depend on the availability and relevance of collected news.
- Some sources may contain historical or indirect information.
- Festival-specific revenue data may not be publicly available.
- Sentiment results should be interpreted in the context of the available evidence.

## Future Enhancements

- Improve regional news coverage.
- Integrate more reliable agricultural and market data sources.
- Add a dashboard for sentiment visualization.
- Improve source verification and revenue estimation.

## Author

**Gunti Sridevi**

GitHub: https://github.com/sridevigunti18

---

*This project was developed for analyzing cultural, agricultural, and business trends associated with South Indian harvest festivals.*
