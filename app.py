import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Financial Insight Pro", layout="wide")

st.title("Financial Insight Pro")
st.caption("ACC102 - Interactive Financial Statement Analysis Tool")

st.markdown(
    """
## Problem Definition
This tool helps users compare a listed company's recent two-year financial performance.
It focuses on key indicators required by ACC102:
- Revenue
- Net Income
- Total Assets
- Total Liabilities
- Gross Margin (%)
- Debt Ratio (%)

Users can input a stock ticker (for example, `AAPL`) and get a quick but structured
financial comparison and year-over-year (YoY) interpretation.
"""
)

ticker = st.text_input("Enter a stock ticker (e.g., AAPL, MSFT, TSLA):", value="AAPL").strip().upper()


def _pick_row(df: pd.DataFrame, candidates: list[str]) -> pd.Series:
    """
    Return the first matched row from a statement DataFrame based on candidate names.
    yfinance labels can vary slightly across companies and reporting standards,
    so we try multiple aliases to make extraction robust.
    """
    if df is None or df.empty:
        return pd.Series(dtype=float)

    for name in candidates:
        if name in df.index:
            return df.loc[name]
    return pd.Series(dtype=float)


def _safe_number(val: float) -> float:
    """Convert values to numeric safely; return NaN if conversion fails."""
    try:
        return float(val)
    except (TypeError, ValueError):
        return np.nan


def _yoy(new_val: float, old_val: float) -> float:
    """
    Compute YoY growth:
    (new - old) / abs(old) * 100
    Using abs(old) avoids sign flips when old value is negative.
    """
    if pd.isna(new_val) or pd.isna(old_val) or old_val == 0:
        return np.nan
    return (new_val - old_val) / abs(old_val) * 100


if ticker:
    try:
        company = yf.Ticker(ticker)
        income_stmt = company.income_stmt
        balance_sheet = company.balance_sheet

        # --------------------------- Data Validation ---------------------------
        # We require both statements to be available and have at least 2 columns
        # (2 recent annual periods) for year-on-year comparison.
        if (
            income_stmt is None
            or balance_sheet is None
            or income_stmt.empty
            or balance_sheet.empty
            or income_stmt.shape[1] < 2
            or balance_sheet.shape[1] < 2
        ):
            st.error(
                "Unable to retrieve enough financial statement data for this ticker. "
                "Please check the ticker symbol or try another company."
            )
            st.stop()

        # ----------------------- Keep Most Recent 2 Years ----------------------
        # yfinance usually returns columns as date objects (newest first). We
        # sort columns descending by date and then keep the latest two periods.
        income_stmt = income_stmt.reindex(sorted(income_stmt.columns, reverse=True), axis=1).iloc[:, :2]
        balance_sheet = balance_sheet.reindex(sorted(balance_sheet.columns, reverse=True), axis=1).iloc[:, :2]

        # ---------------------- Extract Required Raw Fields --------------------
        # Revenue and net income from income statement.
        revenue = _pick_row(income_stmt, ["Total Revenue", "Revenue", "Operating Revenue"])
        net_income = _pick_row(income_stmt, ["Net Income", "Net Income Common Stockholders"])
        gross_profit = _pick_row(income_stmt, ["Gross Profit"])

        # Assets and liabilities from balance sheet.
        total_assets = _pick_row(balance_sheet, ["Total Assets"])
        total_liabilities = _pick_row(
            balance_sheet,
            ["Total Liabilities Net Minority Interest", "Total Liab", "Total Liabilities"],
        )

        # --------------------- Align on Common Reporting Dates -----------------
        # To avoid mismatched periods between statements, we align using common
        # dates and keep two most recent aligned periods.
        common_cols = [
            col
            for col in income_stmt.columns
            if col in balance_sheet.columns
        ][:2]

        if len(common_cols) < 2:
            st.error(
                "The income statement and balance sheet periods do not align well enough "
                "for a two-year comparison. Please try another ticker."
            )
            st.stop()

        # Construct cleaned table with one row per metric and one column per year.
        cleaned = pd.DataFrame(
            {
                "Revenue": revenue[common_cols].apply(_safe_number),
                "Net Income": net_income[common_cols].apply(_safe_number),
                "Total Assets": total_assets[common_cols].apply(_safe_number),
                "Total Liabilities": total_liabilities[common_cols].apply(_safe_number),
                "Gross Profit": gross_profit[common_cols].apply(_safe_number),
            }
        ).T

        # Rename date columns to plain year strings for readability.
        cleaned.columns = [pd.to_datetime(c).strftime("%Y") for c in cleaned.columns]
        cleaned = cleaned.reindex(
            ["Revenue", "Gross Profit", "Net Income", "Total Assets", "Total Liabilities"]
        )

        latest_year = cleaned.columns[0]
        previous_year = cleaned.columns[1]

        # ------------------------ Derived Ratio Indicators ---------------------
        # Gross Margin (%) = Gross Profit / Revenue
        # Debt Ratio (%)   = Total Liabilities / Total Assets
        gross_margin_latest = (
            cleaned.loc["Gross Profit", latest_year] / cleaned.loc["Revenue", latest_year] * 100
            if cleaned.loc["Revenue", latest_year] not in [0, np.nan]
            else np.nan
        )
        gross_margin_previous = (
            cleaned.loc["Gross Profit", previous_year] / cleaned.loc["Revenue", previous_year] * 100
            if cleaned.loc["Revenue", previous_year] not in [0, np.nan]
            else np.nan
        )

        debt_ratio_latest = (
            cleaned.loc["Total Liabilities", latest_year] / cleaned.loc["Total Assets", latest_year] * 100
            if cleaned.loc["Total Assets", latest_year] not in [0, np.nan]
            else np.nan
        )
        debt_ratio_previous = (
            cleaned.loc["Total Liabilities", previous_year] / cleaned.loc["Total Assets", previous_year] * 100
            if cleaned.loc["Total Assets", previous_year] not in [0, np.nan]
            else np.nan
        )

        # ------------------------ YoY Growth Calculations ----------------------
        yoy_revenue = _yoy(cleaned.loc["Revenue", latest_year], cleaned.loc["Revenue", previous_year])
        yoy_net_income = _yoy(cleaned.loc["Net Income", latest_year], cleaned.loc["Net Income", previous_year])
        yoy_assets = _yoy(cleaned.loc["Total Assets", latest_year], cleaned.loc["Total Assets", previous_year])
        yoy_liabilities = _yoy(
            cleaned.loc["Total Liabilities", latest_year],
            cleaned.loc["Total Liabilities", previous_year],
        )
        yoy_gross_margin = _yoy(gross_margin_latest, gross_margin_previous)
        yoy_debt_ratio = _yoy(debt_ratio_latest, debt_ratio_previous)

        # ---------------------------- Metric Cards -----------------------------
        st.subheader("Core Financial Metrics")
        c1, c2, c3 = st.columns(3)
        c4, c5, c6 = st.columns(3)

        c1.metric(
            f"Revenue ({latest_year})",
            f"{cleaned.loc['Revenue', latest_year]:,.0f}",
            delta=f"{yoy_revenue:.2f}%" if pd.notna(yoy_revenue) else "N/A",
        )
        c2.metric(
            f"Net Income ({latest_year})",
            f"{cleaned.loc['Net Income', latest_year]:,.0f}",
            delta=f"{yoy_net_income:.2f}%" if pd.notna(yoy_net_income) else "N/A",
        )
        c3.metric(
            f"Total Assets ({latest_year})",
            f"{cleaned.loc['Total Assets', latest_year]:,.0f}",
            delta=f"{yoy_assets:.2f}%" if pd.notna(yoy_assets) else "N/A",
        )
        c4.metric(
            f"Total Liabilities ({latest_year})",
            f"{cleaned.loc['Total Liabilities', latest_year]:,.0f}",
            delta=f"{yoy_liabilities:.2f}%" if pd.notna(yoy_liabilities) else "N/A",
        )
        c5.metric(
            "Gross Margin (%)",
            f"{gross_margin_latest:.2f}%" if pd.notna(gross_margin_latest) else "N/A",
            delta=f"{yoy_gross_margin:.2f}%" if pd.notna(yoy_gross_margin) else "N/A",
        )
        c6.metric(
            "Debt Ratio (%)",
            f"{debt_ratio_latest:.2f}%" if pd.notna(debt_ratio_latest) else "N/A",
            delta=f"{yoy_debt_ratio:.2f}%" if pd.notna(yoy_debt_ratio) else "N/A",
        )

        # ----------------------------- Bar Chart -------------------------------
        st.subheader("Revenue vs Net Income (Two-Year Comparison)")
        chart_df = pd.DataFrame(
            {
                "Year": [previous_year, latest_year, previous_year, latest_year],
                "Metric": ["Revenue", "Revenue", "Net Income", "Net Income"],
                "Value": [
                    cleaned.loc["Revenue", previous_year],
                    cleaned.loc["Revenue", latest_year],
                    cleaned.loc["Net Income", previous_year],
                    cleaned.loc["Net Income", latest_year],
                ],
            }
        )

        fig = px.bar(
            chart_df,
            x="Year",
            y="Value",
            color="Metric",
            barmode="group",
            title=f"{ticker}: Revenue and Net Income Comparison",
        )
        st.plotly_chart(fig, use_container_width=True)

        # ---------------------- Cleaned Raw Statement Data ---------------------
        st.subheader("Cleaned Financial Statement Data")
        st.dataframe(cleaned, use_container_width=True)

        # --------------------------- Insight Section ---------------------------
        st.subheader("Insight Highlights")
        insight_lines = []
        if pd.notna(yoy_revenue):
            insight_lines.append(f"- Revenue changed by **{yoy_revenue:.2f}%** YoY.")
        if pd.notna(yoy_net_income):
            insight_lines.append(f"- Net income changed by **{yoy_net_income:.2f}%** YoY.")
        if pd.notna(yoy_gross_margin):
            insight_lines.append(f"- Gross margin moved by **{yoy_gross_margin:.2f}%** YoY.")
        if pd.notna(yoy_debt_ratio):
            insight_lines.append(f"- Debt ratio moved by **{yoy_debt_ratio:.2f}%** YoY.")

        if insight_lines:
            st.markdown("\n".join(insight_lines))
        else:
            st.info("Some YoY indicators are unavailable due to missing or zero baseline data.")

        # -------------------- Limitation & Responsible AI Note -----------------
        st.markdown(
            """
## Limitation and Responsible AI Disclosure
- This tool relies on Yahoo Finance (`yfinance`) and may contain reporting delays or mapping differences.
- Some companies use different accounting labels; the app uses best-effort field matching.
- The analysis compares only two annual periods, so it should not be treated as complete valuation advice.
- AI-assisted coding was used to build this educational tool; outputs should be validated before formal submission.
"""
        )

    except Exception as e:
        st.error(
            "An error occurred while processing this ticker. "
            "Please verify the symbol and try again."
        )
        st.exception(e)

