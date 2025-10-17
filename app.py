# app.py
import os
import json
from datetime import datetime
from typing import Dict, Any, List

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

# Load environment variables from .env (if present)
load_dotenv()

# Optional: lazy import openai (only used when an API key is present)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if OPENAI_API_KEY:
    import openai
    openai.api_key = OPENAI_API_KEY

# ---------- Helper functions ----------
def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure Date is datetime and sort."""
    df = df.copy()
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date')
    return df

def basic_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Return aggregate summary numbers."""
    income = df[df['Amount'] > 0]['Amount'].sum()
    expenses = df[df['Amount'] < 0]['Amount'].sum()
    balance = income + expenses
    top_expense_categories = (
        df[df['Amount'] < 0]
        .groupby('Category')['Amount']
        .sum()
        .abs()
        .sort_values(ascending=False)
        .head(5)
        .to_dict()
    )
    return {
        "total_income": round(float(income), 2),
        "total_expenses": round(float(expenses), 2),
        "balance": round(float(balance), 2),
        "top_expense_categories": top_expense_categories
    }

def category_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Return expenses by category (absolute values)."""
    breakdown = (
        df[df['Amount'] < 0]
        .groupby('Category')['Amount']
        .sum()
        .abs()
        .reset_index()
        .rename(columns={'Amount': 'TotalSpent'})
    )
    return breakdown

def generate_insights_with_gpt(summary: Dict[str, Any], transactions_sample: List[Dict[str, Any]]) -> str:
    """Call OpenAI to generate plain-English advice. If API key missing, return a mock suggestion."""
    if not OPENAI_API_KEY:
        return ("[Mock Advice] No OPENAI_API_KEY set. Example advice:\n"
                "- You spent a lot on Rent and Food. Consider reducing dining out.\n"
                "- Subscriptions are small but add up; review recurring charges.\n"
                "- Aim to save 15% of net income monthly.")
    prompt = f"""
You are a friendly financial coach. Given the JSON summary and a short sample of transactions, give concise,
practical, prioritized advice (3-6 bullets). Mention simple next steps and one small saving trick.

Summary JSON:
{json.dumps(summary, indent=2)}

Transactions sample (most recent 6):
{json.dumps(transactions_sample, indent=2)}
"""
    # Use ChatCompletion style for future-proofing
    try:
        response = openai.ChatCompletion.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=300,
            temperature=0.6
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"[Error calling OpenAI: {e}]"

# ---------- Streamlit UI ----------
st.set_page_config(page_title="Auto-Financial Coach", layout="wide")

st.title("AI Auto-Financial Coach — MVP")
st.write("Upload your transactions CSV (or use the sample). This demo uses GPT for friendly, prioritized advice.")

col1, col2 = st.columns([2, 1])

with col1:
    uploaded = st.file_uploader("Upload transactions CSV", type=["csv"])
    use_sample = st.button("Use sample CSV")
    if uploaded:
        df = pd.read_csv(uploaded)
    elif use_sample:
        df = pd.read_csv("transactions.csv")
    else:
        st.info("Upload a CSV or click 'Use sample CSV' to continue.")
        st.stop()

    # Basic cleaning
    df = parse_dates(df)
    # Ensure required columns exist; if not, show error
    required = {'Date', 'Description', 'Amount', 'Category'}
    if not required.issubset(set(df.columns)):
        st.error(f"CSV must contain columns: {', '.join(required)}")
        st.stop()

    # Show head
    st.subheader("Recent transactions")
    st.dataframe(df.tail(10))

with col2:
    st.subheader("Quick stats")
    summary = basic_summary(df)
    st.metric("Total income (month)", f"${summary['total_income']}")
    st.metric("Total expenses (month)", f"${summary['total_expenses']}")
    st.metric("Balance", f"${summary['balance']}")
    st.markdown("*Top expense categories*")
    for cat, amt in summary['top_expense_categories'].items():
        st.write(f"- {cat}: ${amt:.2f}")

# Charts
st.subheader("Spending by category")
breakdown = category_breakdown(df)
if breakdown.empty:
    st.info("No expenses found in the uploaded file.")
else:
    fig = px.pie(breakdown, values='TotalSpent', names='Category', title='Expense breakdown')
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Cash flow over time")
df_month = df.set_index('Date').resample('W')['Amount'].sum().reset_index()
fig2 = px.bar(df_month, x='Date', y='Amount', title='Weekly cashflow')
st.plotly_chart(fig2, use_container_width=True)

# AI Insights
st.subheader("AI Insights & Recommendations")
sample_recent = df.tail(6).to_dict(orient='records')
with st.spinner("Generating insights..."):
    advice = generate_insights_with_gpt(summary, sample_recent)
st.markdown(advice)

# Export/Download suggestions
st.subheader("Export")
if st.button("Download summary JSON"):
    st.download_button("Download summary.json", data=json.dumps(summary, indent=2), file_name="summary.json")