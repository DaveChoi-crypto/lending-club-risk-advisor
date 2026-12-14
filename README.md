# Loan Default Risk Advisor

A Streamlit app that estimates the probability that a consumer loan will default, explains what drives the score, and writes a plain-language explanation for a loan officer with an LLM (Groq).

QM 38900 Using AI for Business Analytics, Purdue University. Individual project by Injae (Dave) Choi.

Live app: https://lending-club-risk-advisor.streamlit.app/

## What it does

| Tab | Purpose |
|---|---|
| Key findings | The answer first: four findings from the 2015 test loans and three actions for a lender. |
| Loan assessment | Enter an application (or load one of three real 2015 loans), get the probability of default, risk band, expected loss and the groups of details that move the score. "Explain this result" asks the LLM for a short explanation. |
| Portfolio insights | Default rates by grade, by borrower variable (FICO, debt-to-income, income, revolving utilization, inquiries), overlap between grade, interest rate and FICO, and the trend by year. |
| Model performance | Answers to the three research questions, model comparison, a lending policy simulator, calibration and variable importance. |

## Research questions

1. How well can origination-time information separate defaulted loans from fully paid loans?
2. What do borrower variables achieve without Lending Club's own grade and interest rate?
3. Does a model built on 2012-2014 loans still work on 2015 loans?

## Data

Lending Club accepted loans 2007-2018Q4 (Kaggle, `accepted_2007_to_2018Q4.csv`, shared by wordsforthewise). Loans issued 2012-2015 with a final outcome: 786,820 loans, 18.6% defaulted. Train 2012-2013, validation 2014, test 2015; final models are refit on 2012-2014.

## Model

`HistGradientBoostingClassifier` (scikit-learn) on 20 borrower variables (borrower-only model) or 23 variables including Lending Club grade, sub-grade and interest rate (platform model). Location (`addr_state`) and `installment` are excluded. Full training code: `lending_club_final_modeling.ipynb`.

## Files

```
app.py                      Streamlit app
requirements.txt            pinned versions (the models need scikit-learn 1.9.1)
prompts/system_prompt.txt   engineered system prompt for the LLM explanation
model/                      trained models (joblib) and meta.json
data/                       small summary tables used by the dashboard
.streamlit/config.toml      theme
```

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

Add a Groq key in `.streamlit/secrets.toml` (never commit this file):

```
GROQ_API_KEY = "your key"
GROQ_MODEL = "openai/gpt-oss-120b"
```

Without a key the app still works and shows a standard template explanation.

## Limitations

The model only sees approved loans, uses 2012-2015 data, and supports a lending decision rather than making one.
