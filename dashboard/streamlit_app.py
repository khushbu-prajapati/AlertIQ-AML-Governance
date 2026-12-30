import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import os
import requests
import json
import math
import sys
import uuid
from html import escape
from datetime import datetime

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.drift import detect_drift
from app.model_service import FEATURE_NAMES



# -----------------------------------------
# ALERTIQ DISPLAY LABEL SYSTEM
# -----------------------------------------

DISPLAY_LABELS = {
    "fraud_rate_pct": "Fraud Rate (%)",
    "fraud_cases": "Fraud Cases",
    "transactions": "Total Transactions",
    "country": "Country",
    "merchant_category": "Merchant Category",
    "channel": "Transaction Channel",
    "hour": "Transaction Hour",
    "amount": "Transaction Amount",
    "fraud_probability": "Fraud Probability",
    "risk_score": "Risk Score",
    "individual_risk_band": "Individual Risk Level",
    "fraud_recall": "Fraud Recall",
    "false_alerts": "False Alerts",
    "review_workload": "Review Workload",
    "capacity_label": "Review Capacity",
    "policy": "Review Strategy",
    "priority": "Priority",
    "status": "Alert Status",
    "investigator": "Assigned Investigator",
    "decision": "Investigation Decision",
    "transaction_id": "Transaction ID",
    "alert_id": "Alert ID",
    "distance_from_home_km": "Distance from Home (km)",
    "txn_count_24h": "Transactions in Last 24 Hours",
    "txn_count_1h": "Transactions in Last Hour",
    "account_age_days": "Account Age (Days)",
    "failed_logins_24h": "Failed Logins in Last 24 Hours",
    "avg_amount_30d": "Average Transaction Amount (30 Days)",
    "home_country": "Home Country",
    "merchant": "Merchant",
    "risk_level": "Risk Level",
    "normal": "Normal Transactions",
    "fraud": "Fraud Transactions",
    "drift_score": "Drift Score",
    "precision": "Precision",
    "recall": "Recall",
    "transactions_reviewed": "Transactions Reviewed",
    "fraud_caught": "Fraud Cases Detected",
    "missed_fraud": "Missed Fraud Cases",
    "total_cost": "Total Cost",
    "model": "Model",
    "model_name": "Model Name",
}

DISPLAY_LABELS.update({'normal': 'Normal Transactions', 'fraud': 'Fraud Transactions', 'amount': 'Transaction Amount', 'avg_amount_30d': 'Average Transaction Amount (30 Days)', 'account_age_days': 'Account Age (Days)', 'distance_from_home_km': 'Distance from Home (km)', 'failed_logins_24h': 'Failed Login Attempts (24 Hours)', 'txn_count_1h': 'Transactions in Last Hour', 'txn_count_24h': 'Transactions in Last 24 Hours', 'device_type': 'Device Type', 'primary_device': 'Primary Device', 'home_country': 'Registered Home Country', 'fraud_probability': 'Fraud Probability', 'individual_risk_band': 'Individual Risk Level', 'risk_score': 'Risk Score', 'transaction_id': 'Transaction ID', 'alert_id': 'Alert Reference', 'investigation_notes': 'Investigation Notes', 'created_at': 'Alert Created', 'updated_at': 'Last Updated', 'fraud_recall': 'Fraud Detection Recall', 'review_workload': 'Review Capacity Used', 'false_alerts': 'False Alerts', 'missed_fraud': 'Missed Fraud Cases', 'fraud_caught': 'Fraud Cases Detected', 'transactions_reviewed': 'Transactions Reviewed', 'capacity': 'Review Capacity (%)', 'policy': 'Review Strategy', 'model_name': 'Model Name', 'model_used': 'Active Model', 'fallback_used': 'Fallback Model Used', 'drift_score': 'Feature Drift Score', 'hour': 'Transaction Hour', 'country': 'Country', 'channel': 'Transaction Channel', 'merchant_category': 'Merchant Category', 'priority': 'Alert Priority', 'status': 'Alert Status', 'investigator': 'Assigned Investigator', 'decision': 'Investigation Decision'})


def alertiq_display_label(column):
    key = str(column)
    if key in DISPLAY_LABELS:
        return DISPLAY_LABELS[key]

    return key.replace("_", " ").strip().title()




def alertiq_display_dataframe(dataframe):
    """Return a presentation-only copy with friendly column names."""
    display_df = dataframe.copy()
    display_df.columns = [
        alertiq_display_label(column)
        for column in display_df.columns
    ]
    return display_df

def alertiq_style_chart(fig):
    # Keep the original chart data and only change presentation.
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#131f33",
        plot_bgcolor="#131f33",
        font=dict(
            family="Inter, Arial, sans-serif",
            color="#dce7f5",
            size=12
        ),
        title_font=dict(
            color="#edf3fc",
            size=17
        ),
        legend=dict(
            bgcolor="rgba(19,31,51,0.75)",
            font=dict(color="#c3d0e2")
        ),
        margin=dict(l=45, r=25, t=65, b=45),
        hoverlabel=dict(
            bgcolor="#1b2b43",
            bordercolor="#25d0bd",
            font=dict(color="#ffffff")
        )
    )

    # Human-friendly axis titles.
    for axis_name in ["xaxis", "yaxis"]:
        axis = getattr(fig.layout, axis_name, None)

        if axis is not None and axis.title.text:
            original_title = axis.title.text
            fig.update_layout({
                axis_name: {
                    "title": alertiq_display_label(original_title)
                }
            })

    fig.update_xaxes(
        gridcolor="#263751",
        zerolinecolor="#344761",
        linecolor="#344761"
    )

    fig.update_yaxes(
        gridcolor="#263751",
        zerolinecolor="#344761",
        linecolor="#344761"
    )

    return fig



def alertiq_validation_error(message):
    """Render validation and processing errors in AlertIQ red styling."""
    safe_message = escape(str(message))
    st.markdown(
        f'<div class="alertiq-validation-error">{safe_message}</div>',
        unsafe_allow_html=True
    )



# Match Plotly charts to the dark navy dashboard theme.
px.defaults.template = "plotly_dark"

DATA_PATH = (BASE_DIR/ "data"/ "generator_v2"/ "transactions_generator_v2_experimental.csv")
try:
    API_URL = st.secrets["API_URL"].rstrip("/")
except Exception:
    API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="AlertIQ | AML Transaction Monitoring",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown(
    """
    <style>
    :root {
        --aq-bg: #0b1120;
        --aq-sidebar: #0e1728;
        --aq-panel: #131f33;
        --aq-panel-hover: #192941;
        --aq-border: #263751;
        --aq-text: #edf3fc;
        --aq-muted: #91a2ba;
        --aq-accent: #25d0bd;
        --aq-accent-soft: rgba(37,208,189,.12);
    }

    .stApp {
        background: var(--aq-bg);
        color: var(--aq-text);
    }

    [data-testid="stHeader"] {
        background: rgba(11,17,32,.92);
    }

    [data-testid="stSidebar"] {
        background: var(--aq-sidebar);
        border-right: 1px solid var(--aq-border);
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.3rem;
    }

    [data-testid="stSidebarNav"] {
        display: none !important;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: var(--aq-muted);
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] > label {
        display: none;
    }

    [data-testid="stSidebar"] [role="radiogroup"] {
        gap: 6px;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label {
        background: transparent;
        border: 1px solid transparent;
        border-radius: 10px;
        padding: 10px 12px;
        margin: 0;
        color: #b9c7da !important;
        transition: all .18s ease;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: var(--aq-panel-hover);
        border-color: var(--aq-border);
        color: white !important;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: var(--aq-accent-soft);
        border-color: rgba(37,208,189,.4);
        color: white !important;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label p {
        color: inherit !important;
        font-weight: 600;
        font-size: .89rem;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {
        display: none;
    }

    section.main > div {
        max-width: 100% !important;
    }

    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 3rem;
        max-width: none !important;
        width: 100% !important;
    }

    h1, h2, h3 {
        color: var(--aq-text) !important;
        letter-spacing: -.025em;
    }

    p, label, .stMarkdown,
    [data-testid="stCaptionContainer"] {
        color: var(--aq-muted);
    }

    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #172940, #111d30);
        border: 1px solid var(--aq-border);
        border-radius: 15px;
        padding: 19px 20px;
        box-shadow: 0 7px 24px rgba(0,0,0,.15);
        transition: transform .18s ease, border-color .18s ease;
    }

    [data-testid="stMetric"]:hover {
        border-color: rgba(37,208,189,.55);
        transform: translateY(-2px);
    }

    [data-testid="stMetricLabel"] {
        color: #a9bad0 !important;
        font-size: .86rem;
    }

    [data-testid="stMetricValue"] {
        color: #f2f7ff !important;
        font-weight: 700;
    }

    [data-testid="stMetricDelta"] {
        color: var(--aq-accent) !important;
    }

    [data-testid="stPlotlyChart"] {
        background: var(--aq-panel);
        border: 1px solid var(--aq-border);
        border-radius: 14px;
        padding: 8px;
    }

    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
        border: 1px solid var(--aq-border);
        border-radius: 12px;
        overflow: hidden;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--aq-panel);
        border-color: var(--aq-border);
        border-radius: 14px;
    }

    .stButton > button,
    .stDownloadButton > button {
        background: #0f766e;
        color: white;
        border: 1px solid #20b9a8;
        border-radius: 10px;
        font-weight: 650;
        padding: .48rem 1rem;
        transition: all .18s ease;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        background: #0d9488;
        border-color: #5eead4;
        color: white;
    }

    [data-testid="stAlert"] {
        border-radius: 11px;
    }

    /* AlertIQ validation and processing errors: red on dark navy */
    .alertiq-validation-error {
        color: #ff6b6b !important;
        background: rgba(127, 29, 29, 0.18);
        border: 1px solid rgba(255, 107, 107, 0.55);
        border-left: 4px solid #ff5c5c;
        border-radius: 9px;
        padding: 0.7rem 0.9rem;
        margin: 0.35rem 0 0.65rem 0;
        font-size: 0.92rem;
        font-weight: 600;
        line-height: 1.5;
        white-space: pre-wrap;
    }

    .alertiq-validation-error p {
        color: #ff6b6b !important;
    }

    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input,
    [data-testid="stSelectbox"] div[data-baseweb="select"] {
        border-radius: 9px;
    }

    hr {
        border-color: var(--aq-border);
    }

    /* Plotly chart frame */
    [data-testid="stPlotlyChart"] {
        background: #131f33 !important;
        border: 1px solid #263751 !important;
        border-radius: 14px !important;
        padding: 8px !important;
    }






    /* AlertIQ: use all available main content width */

    .block-container,
    [data-testid="stAppViewBlockContainer"] {
        max-width: none !important;
        width: 100% !important;
        padding-left: 1.5rem !important;
        padding-right: 1.5rem !important;
    }


    /* Hide Streamlit's default Running indicator */
    [data-testid="stStatusWidget"] {
        display: none !important;
    }

    /* AlertIQ custom loading spinner */
    [data-testid="stSpinner"] {
        color: #25d0bd !important;
    }

    [data-testid="stSpinner"] svg {
        stroke: #25d0bd !important;
    }

    [data-testid="stSpinner"] p {
        color: #25d0bd !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
    }

</style>
    """,

    unsafe_allow_html=True
)

# -----------------------------------------
# ALERTIQ GIF LOADING OVERLAY
# -----------------------------------------
import base64

ALERTIQ_LOADER_GIF = (
    Path(__file__).resolve().parent
    / "assets"
    / "alertiq_gradient_loader.gif"
)

with open(ALERTIQ_LOADER_GIF, "rb") as loader_file:
    alertiq_loader_base64 = base64.b64encode(
        loader_file.read()
    ).decode("ascii")

alertiq_loader_placeholder = st.empty()

alertiq_loader_placeholder.markdown(
    f"""
    <style>
        .alertiq-loader-overlay {{
            position: fixed;
            inset: 0;
            width: 100vw;
            height: 100vh;
            background: rgba(11, 17, 32, 0.97);
            z-index: 999999;
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: center;
            gap: 18px;
        }}

        .alertiq-loader-overlay img {{
            width: 250px;
            max-width: 65vw;
            height: auto;
            object-fit: contain;
        }}

        .alertiq-loader-text {{
            color: #25d0bd;
            font-size: 17px;
            font-weight: 600;
        }}

        .alertiq-loader-subtext {{
            color: #91a2ba;
            font-size: 12px;
        }}
    </style>

    <div class="alertiq-loader-overlay">
        <img
            src="data:image/gif;base64,{alertiq_loader_base64}"
            alt="AlertIQ loading animation"
        />
        <div class="alertiq-loader-text">
            Preparing AlertIQ Workspace
        </div>
        <div class="alertiq-loader-subtext">
            Please wait while your dashboard loads...
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

@st.cache_data
def load_data(path):
    return pd.read_csv(path)

with st.spinner("Preparing AlertIQ dashboard and loading transaction data..."):
    df = load_data(str(DATA_PATH))



# -----------------------------------------
# ALERTIQ BRANDING & NAVIGATION
# -----------------------------------------

st.sidebar.markdown(
    """
    <div style="display:flex;align-items:center;gap:12px;
                padding:8px 4px 20px 4px;">
        <div style="width:42px;height:42px;border-radius:12px;
                    background:linear-gradient(135deg,#167d80,#25d0bd);
                    display:flex;align-items:center;justify-content:center;
                    font-size:23px;">
            🛡️
        </div>
        <div>
            <div style="font-size:21px;font-weight:800;
                        color:#edf3fc;letter-spacing:-.5px;">
                AlertIQ
            </div>
            <div style="font-size:9px;color:#91a2ba;
                        letter-spacing:1.1px;">
                FINANCIAL RISK INTELLIGENCE
            </div>
        </div>
    </div>
    <div style="height:1px;background:#263751;
                margin:0 0 18px 0;"></div>
    <div style="font-size:10px;font-weight:750;
                letter-spacing:1.3px;color:#72849e;
                padding:0 10px 10px 10px;">
        WORKSPACE
    </div>
    """,
    unsafe_allow_html=True
)

# Internal keys are intentionally unchanged.
navigation = {
    "Overview": "▦  Overview",
    "Live Risk Feed": "◉  Transaction Monitoring",
    "Fraud Analytics": "⌁  Fraud Analytics",
    "Transaction Scoring": "✦  Risk Assessment",
    "Model Performance": "▥  Model Performance",
    "Flagged Accounts": "⚑  Alert Management",
    "RL Policy Comparison": "◈  Intelligent Review Strategies",
    "Generator V2 Model": "◎  Fraud Detection Engine",
    "Batch Review": "▤  Risk Review Queue"
}

selected_navigation = st.sidebar.radio(
    "Workspace navigation",
    options=list(navigation.keys()),
    format_func=lambda item: navigation[item],
    label_visibility="collapsed",
    key="alertiq_primary_navigation"
)

page_titles = {
    "Overview": "Overview",
    "Live Risk Feed": "Transaction Monitoring",
    "Fraud Analytics": "Fraud Analytics",
    "Transaction Scoring": "Risk Assessment",
    "Model Performance": "Model Performance & Governance",
    "Flagged Accounts": "Alert Management",
    "RL Policy Comparison": "Intelligent Review Strategies",
    "Generator V2 Model": "Fraud Detection Engine",
    "Batch Review": "Risk Review Queue"
}

st.title("🛡️ AlertIQ")
st.caption(
    page_titles[selected_navigation]
    + "  ·  Financial Crime & Transaction Risk Intelligence"
)

# --------------------------------
# API HEALTH - LEGACY + GENERATOR V2
# --------------------------------

# Legacy Baseline API
try:
    health = requests.get(
        f"{API_URL}/health", timeout=3
    ).json()


except Exception:
    health = None


# Generator V2 API
try:
    generator_v2_health = requests.get(
        f"{API_URL}/health/generator-v2", timeout=3
    ).json()

except Exception:
    generator_v2_health = None

# Dataset-wide KPIs
total = len(df)
fraud = int(df["is_fraud"].sum())
normal = total - fraud
fraud_rate = fraud / total * 100
total_amount = df["amount"].sum()

# Sidebar navigation routes to the existing dashboard modules without
# changing their underlying scoring, governance, alert or audit logic.

# --------------------------------
# TAB 1: OVERVIEW
# --------------------------------
if selected_navigation == "Overview":

    # st.info(
    #     "Active Dataset: Generator V2 | "
    #     "Type: Synthetic Experimental | "
    #     "Split: Account-wise"
    # )
    # Generator V2 Dataset KPIs
    total = len(df)
    fraud = int(df["is_fraud"].sum())
    normal = total - fraud
    fraud_rate = (fraud / total * 100) if total > 0 else 0

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Transactions", f"{total:,}")
    c2.metric("Fraud Transactions", f"{fraud:,}")
    c3.metric("Normal Transactions", f"{normal:,}")
    c4.metric("Fraud Rate", f"{fraud_rate:.4f}%")

    left, right = st.columns(2)

    with left:
        st.subheader("Normal vs Fraud")
        label_data = pd.DataFrame({
            "Type": ["Normal", "Fraud"],
            "Transactions": [normal, fraud]
        })
        fig = px.pie(
            label_data,
            names="Type",
            values="Transactions",
            hole=0.55
        )
        st.plotly_chart(alertiq_style_chart(fig), use_container_width=True, theme=None)

    with right:
        st.subheader("Transactions by Channel")
        channel_counts = (
            df.groupby("channel")
            .size()
            .reset_index(name="transactions")
        )
        fig = px.bar(
            channel_counts,
            x="channel",
            y="transactions",
            text="transactions",
            title="Transaction volume"
        )
        st.plotly_chart(alertiq_style_chart(fig), use_container_width=True, theme=None)

    st.subheader("Fraud Summary by Channel")
    channel_table = (
        df.groupby("channel")
        .agg(
            transactions=("is_fraud", "size"),
            fraud_cases=("is_fraud", "sum")
        ).reset_index()
    )
    channel_table["fraud_rate_pct"] = (
        channel_table["fraud_cases"] /
        channel_table["transactions"] * 100
    )
    st.dataframe(alertiq_display_dataframe(channel_table), use_container_width=True)

# --------------------------------
# TAB 2: TRANSACTION EXPLORER
# --------------------------------
if selected_navigation == "Live Risk Feed":
    st.subheader("Explore Transactions")

    f1, f2, f3, f4 = st.columns(4)

    countries = sorted(df["country"].dropna().unique().tolist())
    channels = sorted(df["channel"].dropna().unique().tolist())
    merchants = sorted(df["merchant_category"].dropna().unique().tolist())

    with f1:
        selected_country = st.selectbox(
            "Country", ["All"] + countries
        )
    with f2:
        selected_channel = st.selectbox(
            "Channel", ["All"] + channels
        )
    with f3:
        selected_merchant = st.selectbox(
            "Merchant Category", ["All"] + merchants
        )
    with f4:
        fraud_filter = st.selectbox(
            "Fraud Status",
            ["All", "Fraud", "Normal"]
        )

    filtered = df

    if selected_country != "All":
        filtered = filtered[filtered["country"] == selected_country]

    if selected_channel != "All":
        filtered = filtered[filtered["channel"] == selected_channel]

    if selected_merchant != "All":
        filtered = filtered[
            filtered["merchant_category"] == selected_merchant
        ]

    if fraud_filter == "Fraud":
        filtered = filtered[filtered["is_fraud"] == 1]
    elif fraud_filter == "Normal":
        filtered = filtered[filtered["is_fraud"] == 0]

    st.metric("Matching Transactions", f"{len(filtered):,}")

    search_id = st.text_input("Search by Transaction ID")

    if search_id.strip():
        filtered = filtered[
            filtered["transaction_id"].astype(str).str.contains(
                search_id.strip(), regex=False
            )
        ]

    st.dataframe(
        alertiq_display_dataframe(filtered.head(1000)),
        use_container_width=True,
        height=420
    )

    st.caption(
        f"Showing {min(len(filtered), 1000):,} of {len(filtered):,} matching records."
    )

    st.download_button(
        "Download Filtered Transactions",
        filtered.to_csv(index=False).encode("utf-8"),
        file_name="alertiq_filtered_transactions.csv",
        mime="text/csv"
    )

# --------------------------------
# TAB 3: FRAUD ANALYTICS
# --------------------------------
if selected_navigation == "Fraud Analytics":
    st.subheader("Country-wise Fraud Rate")

    country = (
        df.groupby("country")
        .agg(
            transactions=("is_fraud", "size"),
            fraud_cases=("is_fraud", "sum")
        ).reset_index()
    )
    country["fraud_rate_pct"] = (
        country["fraud_cases"] / country["transactions"] * 100
    )

    fig = px.bar(
        country.sort_values("fraud_rate_pct", ascending=False),
        x="country",
        y="fraud_rate_pct",
        color="fraud_rate_pct",
        hover_data=["transactions", "fraud_cases"],
        title="Observed fraud rate by country (%)"
    )
    st.plotly_chart(alertiq_style_chart(fig), use_container_width=True, theme=None)

    left, right = st.columns(2)

    with left:
        st.subheader("Merchant-wise Fraud")
        merchant = (
            df.groupby("merchant_category")
            .agg(
                transactions=("is_fraud", "size"),
                fraud_cases=("is_fraud", "sum")
            ).reset_index()
        )
        merchant["fraud_rate_pct"] = (
            merchant["fraud_cases"] / merchant["transactions"] * 100
        )
        fig = px.bar(
            merchant.sort_values("fraud_rate_pct", ascending=False),
            x="merchant_category",
            y="fraud_rate_pct",
            title="Fraud rate by merchant (%)"
        )
        st.plotly_chart(alertiq_style_chart(fig), use_container_width=True, theme=None)

    with right:
        st.subheader("Channel-wise Fraud")
        channel = (
            df.groupby("channel")
            .agg(
                transactions=("is_fraud", "size"),
                fraud_cases=("is_fraud", "sum")
            ).reset_index()
        )
        channel["fraud_rate_pct"] = (
            channel["fraud_cases"] / channel["transactions"] * 100
        )
        fig = px.bar(
            channel,
            x="channel",
            y="fraud_rate_pct",
            title="Fraud rate by channel (%)"
        )
        st.plotly_chart(alertiq_style_chart(fig), use_container_width=True, theme=None)

    st.subheader("Hourly Fraud Pattern")
    hourly = (
        df.groupby("hour")
        .agg(
            transactions=("is_fraud", "size"),
            fraud_cases=("is_fraud", "sum")
        ).reset_index()
    )
    hourly["fraud_rate_pct"] = (
        hourly["fraud_cases"] / hourly["transactions"] * 100
    )

    fig = px.line(
        hourly,
        x="hour",
        y="fraud_rate_pct",
        markers=True,
        title="Fraud rate by hour (%)"
    )
    st.plotly_chart(alertiq_style_chart(fig), use_container_width=True, theme=None)

    st.caption(
        "These are descriptive patterns in the supplied dataset. "
        "They do not establish causal relationships."
    )

# --------------------------------

# --------------------------------
# TAB 4: TRANSACTION SCORING
# --------------------------------

def _alertiq_json_safe(value):
    """Convert pandas/NumPy scalar values into JSON-safe Python values."""
    if hasattr(value, "item"):
        value = value.item()

    if pd.isna(value):
        return None

    return value


if selected_navigation == "Transaction Scoring":
    st.subheader("Batch Transaction Risk Scoring")

    st.write(
        "Upload a CSV containing all 21 engineered model features. "
        "transaction_id is optional. Do not include is_fraud."
    )

    uploaded = st.file_uploader(
        "Upload transaction CSV",
        type=["csv"],
        key="score_upload"
    )

    if uploaded:
        try:
            input_df = pd.read_csv(uploaded)

            required_columns = set(FEATURE_NAMES)
            allowed_columns = required_columns | {"transaction_id"}

            missing_columns = required_columns - set(input_df.columns)
            extra_columns = set(input_df.columns) - allowed_columns

            if input_df.columns.duplicated().any():
                alertiq_validation_error("The uploaded file contains duplicate column headers. Please correct the file and try again.")

            elif len(input_df) == 0:
                alertiq_validation_error("The uploaded file contains no transaction records.")

            elif len(input_df) > 1000:
                alertiq_validation_error("You can assess up to 1,000 transactions at a time.")

            elif missing_columns:
                alertiq_validation_error(
                    f"Missing required features: {sorted(missing_columns)}"
                )

            elif extra_columns:
                alertiq_validation_error(
                    f"Unsupported columns: {sorted(extra_columns)}. "
                    "Only the 21 model features and optional "
                    "transaction_id are accepted."
                )

            elif input_df[list(FEATURE_NAMES)].isna().any().any():
                alertiq_validation_error(
                    "CSV contains missing values in model features. "
                    "Please clean the input before scoring."
                )

            elif not health:
                alertiq_validation_error("The risk assessment service is unavailable. Please start the service and try again.")

            elif st.button("Score Transactions", key="score_transactions_btn"):

                results = []
                failed = False

                progress = st.progress(0)
                status_text = st.empty()

                for i, (_, row) in enumerate(input_df.iterrows()):

                    payload = {
                        column: _alertiq_json_safe(value)
                        for column, value in row.items()
                    }

                    response = requests.post(
                        f"{API_URL}/predict",
                        json={"transaction": payload},
                        timeout=20
                    )

                    if response.status_code != 200:
                        alertiq_validation_error(
                            f"API error on transaction {i + 1}: "
                            "The risk assessment service could not process the request. Please review the input and try again."
                        )
                        failed = True
                        break

                    results.append(response.json())

                    progress.progress((i + 1) / len(input_df))
                    status_text.write(
                        f"Scored {i + 1} of {len(input_df)} transactions"
                    )

                if not failed:

                    result_df = pd.DataFrame(results)

                    # Avoid duplicate transaction_id columns
                    if (
                        "transaction_id" in input_df.columns
                        and "transaction_id" in result_df.columns
                    ):
                        result_df = result_df.drop(
                            columns=["transaction_id"]
                        )

                    scored = pd.concat(
                        [
                            input_df.reset_index(drop=True),
                            result_df.reset_index(drop=True)
                        ],
                        axis=1
                    )

                    st.session_state["scored"] = scored
                    st.success(
                        f"Successfully scored {len(scored):,} transactions."
                    )

        except Exception as e:
            alertiq_validation_error("Transaction assessment could not be completed. Please try again.")

    if "scored" in st.session_state:

        scored = st.session_state["scored"]

        c1, c2, c3 = st.columns(3)

        c1.metric("Scored Transactions", f"{len(scored):,}")

        c2.metric(
            "Alerts Generated",
            f"{int(scored['is_fraud_alert'].sum()):,}"
        )

        c3.metric(
            "Normal Decisions",
            f"{int((~scored['is_fraud_alert']).sum()):,}"
        )

        st.dataframe(alertiq_display_dataframe(scored), use_container_width=True)

        st.download_button(
            "Download Scored Results",
            scored.to_csv(index=False).encode("utf-8"),
            file_name="alertiq_scored.csv",
            mime="text/csv"
        )


# --------------------------------
# TAB 5: MODEL GOVERNANCE
# --------------------------------

if selected_navigation == "Model Performance":

    st.header("Feature Drift Analysis")

    st.caption(
        "Compare an uploaded transaction sample with the baseline feature distributions."
    )

    st.caption(
        "Upload a comparison sample containing all 21 required transaction input columns. "
        "This diagnostic compares distributions; it is not proof of temporal drift."
    )
    drift_upload = st.file_uploader(
        "Upload feature sample CSV", type="csv", key="drift_upload"
    )
    if drift_upload:
        try:
            current = pd.read_csv(drift_upload)
            if set(FEATURE_NAMES) != set(current.columns):
                alertiq_validation_error("The uploaded file must contain all 21 required model input columns, with no extra columns.")
            elif len(current) < 20:
                st.warning("Please upload a sample containing at least 20 transactions.")
            elif current[list(FEATURE_NAMES)].isna().any().any():
                alertiq_validation_error("Some required values are missing. Please complete the file and upload it again.")
            else:
                drift_results = detect_drift(current)
                st.dataframe(
                    alertiq_display_dataframe(
                        drift_results.sort_values("drift_score", ascending=False)
                    ),
                    use_container_width=True,
                    hide_index=True
                )
                st.download_button(
                    "Download drift report",
                    drift_results.to_csv(index=False).encode("utf-8"),
                    file_name="alertiq_drift_report.csv",
                    mime="text/csv"
                )
        except Exception as error:
            alertiq_validation_error("Feature drift analysis could not be completed. Please check the uploaded file and try again.")



# TAB 6: ALERT MANAGEMENT
# ==========================================
if selected_navigation == "Flagged Accounts":
    st.header("🚨 Alert Management")
    st.caption("AML alert investigation and governance workflow")

    alert_file = BASE_DIR / "data" / "alerts.csv"
    audit_file = BASE_DIR / "data" / "alert_audit_log.csv"
    if not alert_file.exists():
        st.warning("No alert records were found. Please initialize the alert data before using this workspace.")
    else:
        alerts = pd.read_csv(alert_file)

        if alerts.empty:
            st.info("No alerts available.")
        else:
            # KPI metrics
            c1, c2, c3, c4 = st.columns(4)

            c1.metric("Total Alerts", len(alerts))
            c2.metric("New", (alerts["status"] == "New").sum())
            c3.metric("Under Review", (alerts["status"] == "Under Review").sum())
            c4.metric("Escalated", (alerts["status"] == "Escalated").sum())

            st.divider()
            st.subheader("Alert Queue")

            f1, f2 = st.columns(2)

            with f1:
                priority_filter = st.selectbox(
                    "Alert Priority",
                    ["All", "High", "Medium", "Low"],
                    key="alert_priority_filter"
                )

            with f2:
                status_filter = st.selectbox(
                    "Alert Status",
                    ["All", "New", "Under Review", "Escalated", "Closed"],
                    key="alert_status_filter"
                )

            filtered = alerts.copy()

            if priority_filter != "All":
                filtered = filtered[
                    filtered["priority"] == priority_filter
                ]

            if status_filter != "All":
                filtered = filtered[
                    filtered["status"] == status_filter
                ]

            st.dataframe(
                alertiq_display_dataframe(
                    filtered[[
                        "alert_id", "transaction_id", "risk_score",
                        "priority", "status", "investigator", "decision"
                    ]]
                ),
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download Alert Queue",
                filtered.to_csv(index=False).encode("utf-8"),
                "alert_queue.csv",
                "text/csv"
            )

            st.divider()
            st.subheader("Investigation Workspace")

            if not filtered.empty:
                selected_id = st.selectbox(
                    "Select Alert to Investigate",
                    filtered["alert_id"].astype(str).tolist(),
                    key="selected_alert"
                )

                row = alerts[
                    alerts["alert_id"].astype(str) == selected_id
                ].iloc[0]

                st.write("Transaction ID:", row["transaction_id"])
                st.metric("Risk Score", f'{row["risk_score"]:.4f}%')
                st.write("Priority:", row["priority"])

                with st.form("alert_investigation_form"):
                    investigator = st.text_input(
                        "Assigned Investigator",
                        value=str(row["investigator"])
                    )

                    status = st.selectbox(
                        "Status",
                        ["New", "Under Review", "Escalated", "Closed"],
                        index=[
                            "New", "Under Review", "Escalated", "Closed"
                        ].index(row["status"])
                        if row["status"] in [
                            "New", "Under Review", "Escalated", "Closed"
                        ] else 0
                    )

                    decision_options = [
                        "Pending",
                        "Confirmed Fraud",
                        "False Positive",
                        "Unable to Determine"
                    ]

                    decision = st.selectbox(
                        "Investigation Outcome",
                        decision_options,
                        index=decision_options.index(row["decision"])
                        if row["decision"] in decision_options else 0
                    )

                    notes = st.text_area(
                        "Investigation Notes",
                        value=str(row["investigation_notes"]),
                        height=120
                    )

                    save = st.form_submit_button("Save Investigation Updates")

                if save:
                    if not investigator.strip():
                        alertiq_validation_error(
                            "Please enter the name of the person handling this alert."
                        )
                    else:
                        mask = alerts["alert_id"].astype(str) == selected_id

                        if not mask.any():
                            alertiq_validation_error(
                                "Selected alert was not found."
                            )
                        else:
                            old_row = alerts.loc[mask].iloc[0]

                            new_values = {
                                "investigator": investigator.strip(),
                                "status": status,
                                "decision": decision,
                                "investigation_notes": notes
                            }

                            changed_fields = []

                            for field, new_value in new_values.items():
                                old_value = old_row.get(field, "")
                                old_value = (
                                    "" if pd.isna(old_value)
                                    else str(old_value)
                                )
                                new_value = str(new_value)

                                if old_value != new_value:
                                    changed_fields.append(
                                        (field, old_value, new_value)
                                    )

                            if not changed_fields:
                                st.info("No changes detected. Nothing to save.")
                            else:
                                changed_at = datetime.now().isoformat(
                                    timespec="seconds"
                                )

                                for field, _, new_value in changed_fields:
                                    alerts.loc[mask, field] = new_value

                                alerts.loc[mask, "updated_at"] = changed_at

                                audit_columns = [
                                    "audit_id", "alert_id", "transaction_id",
                                    "action", "field_name", "old_value",
                                    "new_value", "changed_by", "changed_at"
                                ]

                                if audit_file.exists():
                                    audit_df = pd.read_csv(audit_file)
                                else:
                                    audit_df = pd.DataFrame(
                                        columns=audit_columns
                                    )

                                new_audit_records = []

                                for field, old_value, new_value in changed_fields:
                                    new_audit_records.append({
                                        "audit_id": (
                                            "AUD-" +
                                            uuid.uuid4().hex[:12].upper()
                                        ),
                                        "alert_id": selected_id,
                                        "transaction_id": str(
                                            old_row["transaction_id"]
                                        ),
                                        "action": "Investigation Updated",
                                        "field_name": field,
                                        "old_value": old_value,
                                        "new_value": new_value,
                                        "changed_by": investigator.strip(),
                                        "changed_at": changed_at
                                    })

                                new_audit_df = pd.DataFrame(
                                    new_audit_records,
                                    columns=audit_columns
                                )

                                alerts.to_csv(alert_file, index=False)

                                audit_df = pd.concat(
                                    [audit_df, new_audit_df],
                                    ignore_index=True
                                )
                                audit_df.to_csv(audit_file, index=False)

                                st.success(
                                    f"Investigation saved successfully! "
                                    f"{len(new_audit_records)} audit entries created."
                                )
                                st.rerun()

            else:
                st.info("No alerts match the selected filters.")

            st.caption(
                "Model-generated alerts are potential fraud cases, "
                "not confirmed fraud."
            )
            st.divider()
            st.subheader("📋 Alert Audit History")

            if audit_file.exists():
                audit_history = pd.read_csv(audit_file)

                if not audit_history.empty:
                    if not filtered.empty:
                        selected_history = audit_history[
                            audit_history["alert_id"].astype(str) == selected_id
                        ].copy()

                        if not selected_history.empty:
                            selected_history = selected_history.sort_values(
                                "changed_at",
                                ascending=False
                            )

                            st.metric(
                                "Recorded Changes",
                                len(selected_history)
                            )

                            st.dataframe(
                                selected_history[
                                    [
                                        "changed_at",
                                        "changed_by",
                                        "field_name",
                                        "old_value",
                                        "new_value",
                                        "action"
                                    ]
                                ],
                                use_container_width=True,
                                hide_index=True
                            )
                        else:
                            st.info(
                                "No audit history available for this alert yet."
                            )
                    else:
                        st.info(
                            "Select an alert by adjusting the filters to view its audit history."
                        )
                else:
                    st.info("Audit log is currently empty.")
            else:
                st.info("Audit log file has not been created yet.")


# ==========================================
# TAB 7: RL POLICY COMPARISON
# ==========================================

if selected_navigation == "RL Policy Comparison":
    st.header("🤖 RL Policy Comparison")
    st.caption(
        "Compare Probability-Based Baseline, Contextual Bandit "
        "and DQN under different review capacity constraints."
    )

    comparison_file = (
        BASE_DIR / "artifacts" / "final_three_policy_comparison.csv"
    )

    if not comparison_file.exists():
        st.warning(
            "RL comparison results not found. "
            "Please generate final_three_policy_comparison.csv "
            "from the Jupyter Notebook."
        )

    else:
        try:
            comparison = pd.read_csv(comparison_file)

            required_columns = [
                "capacity", "policy", "transactions",
                "fraud_caught", "false_alerts", "missed_fraud",
                "fraud_recall", "precision", "review_workload"
            ]

            missing_columns = [
                col for col in required_columns
                if col not in comparison.columns
            ]

            if missing_columns:
                alertiq_validation_error(
                    f"Comparison file is missing columns: {missing_columns}"
                )
                st.stop()

            # Normalize capacity values
            comparison["capacity"] = pd.to_numeric(
                comparison["capacity"].astype(str)
                .str.replace("%", "", regex=False),
                errors="coerce"
            )

            if comparison["capacity"].isna().any():
                alertiq_validation_error("Invalid capacity values in comparison file.")
                st.stop()

            comparison["capacity_label"] = (
                comparison["capacity"].map(lambda x: f"{x:.0f}%")
            )

            comparison = comparison.sort_values(
                ["capacity", "policy"]
            )

            # --------------------------------
                        # --------------------------------
            # 2. Fraud recall comparison
            # --------------------------------


            # --------------------------------

            st.subheader("Fraud Recall by Review Capacity")

            recall_fig = px.bar(
                comparison,
                x="capacity_label",
                y="fraud_recall",
                color="policy",
                barmode="group",
                text="fraud_caught",
                title="Fraud Recall Comparison",
                labels={
                    "capacity_label": "Target Review Capacity",
                    "fraud_recall": "Fraud Recall",
                    "policy": "Policy",
                    "fraud_caught": "Fraud Caught"
                }
            )

            recall_fig.update_yaxes(tickformat=".1%")

            st.plotly_chart(alertiq_style_chart(recall_fig),
                use_container_width=True,
                theme=None
            )

            st.divider()

            # --------------------------------
            # 3. False alert comparison
            # --------------------------------

            st.subheader("False Alerts Comparison")

            false_alert_fig = px.bar(
                comparison,
                x="capacity_label",
                y="false_alerts",
                color="policy",
                barmode="group",
                title="False Alerts by Policy",
                labels={
                    "capacity_label": "Target Review Capacity",
                    "false_alerts": "False Alerts",
                    "policy": "Policy"
                }
            )

            st.plotly_chart(alertiq_style_chart(false_alert_fig),
                use_container_width=True,
                theme=None
            )

            st.divider()

            # --------------------------------
            # 4. Actual review workload
            # --------------------------------

            st.subheader("Actual Review Workload")

            workload_fig = px.bar(
                comparison,
                x="capacity_label",
                y="review_workload",
                color="policy",
                barmode="group",
                title="Actual Review Workload vs Target Capacity",
                labels={
                    "capacity_label": "Target Capacity",
                    "review_workload": "Actual Review Workload",
                    "policy": "Policy"
                }
            )

            workload_fig.update_yaxes(tickformat=".1%")

            st.plotly_chart(alertiq_style_chart(workload_fig),
                use_container_width=True,
                theme=None
            )

            st.caption(
                "Target capacity and actual workload may differ. "
                "For example, the Probability Baseline uses approximately "
                "8.98% workload even at the 15% target."
            )

            st.divider()

            # --------------------------------
            # 5. Complete comparison table
            # --------------------------------

            st.subheader("Detailed Policy Comparison")

            display_columns = [
                "capacity_label",
                "policy",
                "fraud_caught",
                "false_alerts",
                "missed_fraud",
                "fraud_recall",
                "precision",
                "review_workload"
            ]

            display_df = comparison[display_columns].rename(
                columns={
                    "capacity_label": "Target Capacity",
                    "policy": "Policy",
                    "fraud_caught": "Fraud Caught",
                    "false_alerts": "False Alerts",
                    "missed_fraud": "Missed Fraud",
                    "fraud_recall": "Fraud Recall",
                    "precision": "Precision",
                    "review_workload": "Actual Workload"
                }
            )

            st.dataframe(
                alertiq_display_dataframe(display_df).style.format({
                    "Fraud Recall": "{:.2%}",
                    "Precision": "{:.4%}",
                    "Actual Workload": "{:.2%}"
                }),
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download RL Policy Comparison",
                comparison.to_csv(index=False).encode("utf-8"),
                file_name="alertiq_rl_policy_comparison.csv",
                mime="text/csv"
            )

            st.divider()

            # --------------------------------
            # 6. Best policy at each capacity
            # --------------------------------

            st.subheader("Best Policy by Capacity")

            best_by_capacity = comparison.loc[
                comparison.groupby("capacity")[
                    "fraud_recall"
                ].idxmax()
            ].sort_values("capacity")

            best_display = best_by_capacity[
                [
                    "capacity_label",
                    "policy",
                    "fraud_caught",
                    "fraud_recall",
                    "false_alerts",
                    "review_workload"
                ]
            ].rename(
                columns={
                    "capacity_label": "Target Capacity",
                    "policy": "Best Policy by Recall",
                    "fraud_caught": "Fraud Caught",
                    "fraud_recall": "Fraud Recall",
                    "false_alerts": "False Alerts",
                    "review_workload": "Actual Workload"
                }
            )

            st.dataframe(
                alertiq_display_dataframe(best_display).style.format({
                    "Fraud Recall": "{:.2%}",
                    "Actual Workload": "{:.2%}"
                }),
                use_container_width=True,
                hide_index=True
            )

            st.success("RL Policy Comparison loaded successfully.")

            # --------------------------------
            # 7. Governance interpretation
            # --------------------------------

            st.subheader("Model Governance Interpretation")

            st.warning(
                "These results are experimental comparisons on the "
                "supplied synthetic dataset. They do not establish "
                "production banking performance."
            )

            st.write(
                "- Probability Baseline is the current best-performing "
                "policy by recall in the saved comparison."
            )

            st.write(
                "- DQN outperforms the Learned Contextual Bandit "
                "in the previously evaluated workload comparisons."
            )

            st.write(
                "- All three policies still produce low precision "
                "and leave a substantial number of fraud cases undetected."
            )

            st.write(
                "- The RL agents are experimental one-step/contextual "
                "prototypes, not validated sequential banking agents."
            )

        except Exception as e:
            alertiq_validation_error(f"Unable to load RL comparison: {e}")


# ============================================================
# GENERATOR V2 DASHBOARD TAB
# ============================================================

if selected_navigation == "Generator V2 Model":
    st.header("Fraud Detection Engine")
    st.caption(
        "Assess an individual transaction using the active Generator V2 risk model."
    )

    generator_data_path = (
        BASE_DIR / "data" / "generator_v2"
        / "transactions_generator_v2_experimental.csv"
    )

    @st.cache_data
    def load_generator_v2_data(path):
        return pd.read_csv(path)

    try:
        gen_df = load_generator_v2_data(str(generator_data_path))

        # 5. Single transaction prediction
        # ----------------------------------------------------
        st.subheader("Live Transaction Risk Assessment")

        st.write(
            "Enter the transaction details below. "
            "The system prepares the required risk assessment features automatically."
        )

        numeric_features = [
            "amount",
            "avg_amount_30d",
            "hour",
            "account_age_days",
            "distance_from_home_km",
            "failed_logins_24h",
            "txn_count_1h",
            "txn_count_24h"
        ]

        categorical_features = [
            "channel",
            "country",
            "home_country",
            "merchant_category",
            "device_type",
            "primary_device"
        ]

        with st.form("generator_v2_prediction_form"):

            st.markdown('**Numeric transaction features ' '<span style="color: red;">(Required)</span>**',unsafe_allow_html=True)

            numeric_values = {}

            numeric_cols = st.columns(2)

            for index, feature in enumerate(numeric_features):

                if feature == "hour":
                    numeric_values[feature] = numeric_cols[
                        index % 2
                    ].number_input(
                        alertiq_display_label(feature),
                        min_value=0,
                        max_value=23,
                        value=None,
                        step=1
                    )
                else:
                    numeric_values[feature] = numeric_cols[
                        index % 2
                    ].number_input(
                        alertiq_display_label(feature),
                        min_value=0.0,
                        value=None,
                        step=1.0
                    )

            st.markdown("**Categorical transaction features**")

            categorical_values = {}

            categorical_cols = st.columns(2)

            for index, feature in enumerate(categorical_features):

                options = sorted(
                    gen_df[feature]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                if not options:
                    raise ValueError(
                        f"No category options available for {feature}"
                    )

                categorical_values[feature] = (
                    categorical_cols[index % 2].selectbox(
                        alertiq_display_label(feature),
                        options=options
                    )
                )

            transaction_id = st.text_input(
                "Transaction ID (optional)",
                value=" "
            )

            submitted = st.form_submit_button(
                "Assess Transaction Risk",
                type="primary"
            )

        if submitted:
            missing_numeric = [
                alertiq_display_label(feature)
                for feature, value in numeric_values.items()
                if value is None
            ]

            if missing_numeric:
                alertiq_validation_error(
                    "Please enter values for all numeric transaction features: "
                    + ", ".join(missing_numeric)
                )
            else:
                payload = {
                    **numeric_values,
                    **categorical_values
                }

                if transaction_id.strip():
                    payload["transaction_id"] = transaction_id.strip()

                try:
                    with st.spinner("Scoring transaction..."):

                        prediction_response = requests.post(
                            f"{API_URL}/predict/generator-v2",
                            json={"transaction": payload},
                            timeout=20
                        )

                    if prediction_response.status_code == 200:

                        prediction = prediction_response.json()

                        st.success("Prediction completed successfully.")

                        probability = prediction["fraud_probability"]

                        p1, p2 = st.columns(2)

                        p1.metric(
                            "Fraud Probability",
                            f"{probability:.4%}"
                        )

                        p2.metric(
                            "Individual Risk Band",
                            prediction["individual_risk_band"]
                        )

                        st.write("**API Prediction Response**")
                        st.json(prediction)

                        st.warning(
                            "Individual risk band is not the same as a "
                            "top-2% batch review decision. Actual capacity "
                            "allocation requires ranking a transaction batch."
                        )

                    else:
                        alertiq_validation_error(
                            f"Prediction failed ({prediction_response.status_code}): "
                            "The risk assessment service could not complete this prediction. Please try again."
                        )

                except requests.RequestException as error:
                    alertiq_validation_error("The transaction risk assessment service encountered a connection issue.")

        st.divider()

        # ----------------------------------------------------

    except Exception as error:
        alertiq_validation_error("The Live Transaction Risk Assessment could not be loaded. Please try again.")

# --------------------------------
# TAB 9: GENERATOR V2 BATCH REVIEW
# --------------------------------

def validate_generator_v2_batch_response(result, expected_ids):
    errors = []

    if not isinstance(result, dict):
        return ["API response is not a valid JSON object."]
    if result.get("status") != "success":
        errors.append("API status is not success.")

    transactions = result.get("transactions")
    if not isinstance(transactions, list):
        return errors + ["Invalid transactions list."]

    total = result.get("total_transactions")
    review_count = result.get("review_count")
    not_selected = result.get("not_selected_count")

    if total != len(expected_ids):
        errors.append("Total transaction count mismatch.")
    if len(transactions) != len(expected_ids):
        errors.append("Returned transaction count mismatch.")
    if errors:
        return errors

    ids = [str(x.get("transaction_id", "")).strip() for x in transactions if isinstance(x, dict)]
    if len(ids) != len(transactions):
        errors.append("Invalid transaction record.")
    if any(not x for x in ids):
        errors.append("Empty transaction ID found.")
    if len(ids) != len(set(ids)):
        errors.append("Duplicate transaction IDs found.")
    if set(ids) != set(expected_ids):
        errors.append("Transaction IDs do not match uploaded CSV.")

    probabilities = []
    for txn in transactions:
        try:
            probability = float(txn["fraud_probability"])
            if not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError
            probabilities.append(probability)
        except (KeyError, TypeError, ValueError):
            errors.append("Invalid fraud probability.")
            break

    flags = [x.get("review_selected") for x in transactions if isinstance(x, dict)]
    if len(flags) != len(transactions) or not all(type(x) is bool for x in flags):
        errors.append("Invalid review selection flags.")

    if (not isinstance(review_count, int) or isinstance(review_count, bool)
            or not 0 <= review_count <= total):
        errors.append("Invalid review count.")
    elif all(type(x) is bool for x in flags) and sum(flags) != review_count:
        errors.append("Review count mismatch.")

    if (not isinstance(not_selected, int) or isinstance(not_selected, bool)
            or not isinstance(review_count, int) or isinstance(review_count, bool)
            or not_selected != total - review_count):
        errors.append("Not-selected count mismatch.")

    workload = result.get("actual_review_workload")
    if (not isinstance(workload, (int, float)) or isinstance(workload, bool)
            or not math.isfinite(float(workload)) or total <= 0
            or not isinstance(review_count, int) or isinstance(review_count, bool)
            or not math.isclose(float(workload), review_count / total, abs_tol=1e-9)):
        errors.append("Invalid review workload.")

    if result.get("dataset_type") != "Synthetic Experimental":
        errors.append("Unexpected dataset type.")
    if type(result.get("fallback_used")) is not bool:
        errors.append("Invalid fallback status.")

    if transactions and all(isinstance(x, dict) and "rank" in x for x in transactions):
        ranks = [x["rank"] for x in transactions]
        if ranks != list(range(1, len(transactions) + 1)):
            errors.append("Invalid transaction ranking.")
        if probabilities and probabilities != sorted(probabilities, reverse=True):
            errors.append("Transaction ranking order is incorrect.")

    return errors


if selected_navigation == "Batch Review":
    st.header("Batch Risk Review")
    st.caption(
        "Upload transaction records to assess risk, rank results, "
        "and identify transactions for investigation."
    )

    st.info(
        "This workflow ranks transactions within the uploaded batch. "
        "The highest-priority 2% of transactions are selected for investigation."
    )

    st.warning(
        "This is an experimental model trained on synthetic data. "
        "Its results do not represent validated real-world banking performance."
    )


    required_features = [
        "amount",
        "avg_amount_30d",
        "hour",
        "account_age_days",
        "distance_from_home_km",
        "failed_logins_24h",
        "txn_count_1h",
        "txn_count_24h",
        "channel",
        "country",
        "home_country",
        "merchant_category",
        "device_type",
        "primary_device"
    ]

    numeric_features = [
        "amount",
        "avg_amount_30d",
        "hour",
        "account_age_days",
        "distance_from_home_km",
        "failed_logins_24h",
        "txn_count_1h",
        "txn_count_24h"
    ]

    required_columns = ["transaction_id"] + required_features
    uploaded_file = st.file_uploader(
        "Upload transaction CSV",
        type=["csv"],
        key="generator_v2_batch_upload"
    )

    if uploaded_file is not None:

        try:
            batch_df = pd.read_csv(uploaded_file)

            st.write("### Uploaded Dataset")
            st.metric("Uploaded Transactions", f"{len(batch_df):,}")

            missing_columns = [
                col for col in required_columns
                if col not in batch_df.columns
            ]

            if missing_columns:
                alertiq_validation_error(
                    "Missing required columns: "
                    + ", ".join(missing_columns)
                )

            elif len(batch_df) == 0:
                alertiq_validation_error("The uploaded file contains no transaction records.")

            elif len(batch_df) > 10000:
                alertiq_validation_error(
                    "The maximum supported upload size is 10,000 transactions."
                )

            else:
                # Prepare a separate API input copy.
                # Extra columns and target labels are not sent to the model.
                api_df = batch_df[required_columns].copy()

                # Validate transaction IDs
                api_df["transaction_id"] = (
                    api_df["transaction_id"].astype("string").str.strip()
                )

                if api_df["transaction_id"].isna().any() or (
                    api_df["transaction_id"] == ""
                ).any():
                    alertiq_validation_error("Every transaction must have a transaction ID.")

                elif api_df["transaction_id"].duplicated().any():
                    alertiq_validation_error(
                        "Duplicate transaction IDs were found. "
                        "Each transaction ID must be unique."
                    )

                else:
                    # Validate numeric features
                    for col in numeric_features:
                        api_df[col] = pd.to_numeric(
                            api_df[col],
                            errors="coerce"
                        )

                    # Reject NaN, non-numeric and infinite numeric values.
                    invalid_numeric = api_df[numeric_features].isna().sum()
                    invalid_numeric = invalid_numeric[
                        invalid_numeric > 0
                    ]

                    finite_numeric = np.isfinite(
                        api_df[numeric_features].to_numpy(dtype=float)
                    ).all(axis=0)
                    non_finite_columns = [
                        col for col, is_finite in zip(
                            numeric_features, finite_numeric
                        ) if not is_finite
                    ]

                    # Business-rule validation (numeric type alone is not enough).
                    business_rule_errors = []

                    if (api_df["amount"] <= 0).any():
                        business_rule_errors.append(
                            "amount must be greater than 0"
                        )

                    non_negative_features = [
                        "avg_amount_30d",
                        "account_age_days",
                        "distance_from_home_km",
                        "failed_logins_24h",
                        "txn_count_1h",
                        "txn_count_24h"
                    ]

                    for col in non_negative_features:
                        if (api_df[col] < 0).any():
                            business_rule_errors.append(
                                f"{col} must be greater than or equal to 0"
                            )

                    if ((api_df["hour"] < 0) | (api_df["hour"] > 23)).any():
                        business_rule_errors.append(
                            "hour must be between 0 and 23"
                        )
                    elif not (api_df["hour"] % 1 == 0).all():
                        business_rule_errors.append(
                            "hour must contain whole-number values"
                        )

                    integer_features = [
                        "account_age_days",
                        "failed_logins_24h",
                        "txn_count_1h",
                        "txn_count_24h"
                    ]
                    for col in integer_features:
                        if not (api_df[col] % 1 == 0).all():
                            business_rule_errors.append(
                                f"{col} must contain whole-number values"
                            )

                    # Validate categorical features
                    categorical_features = [
                        col for col in required_features
                        if col not in numeric_features
                    ]

                    for col in categorical_features:
                        api_df[col] = (
                            api_df[col].astype("string").str.strip()
                        )

                    invalid_categorical = [
                        col for col in categorical_features
                        if api_df[col].isna().any()
                        or (api_df[col] == "").any()
                    ]

                    if not invalid_numeric.empty:
                        alertiq_validation_error(
                            "Some required numeric values are missing or invalid. Check these CSV columns: "
                            + ", ".join(
                                f"{col} ({count})"
                                for col, count in invalid_numeric.items()
                            )
                        )

                    elif non_finite_columns:
                        alertiq_validation_error(
                            "Some numeric values are outside the accepted range. Check these CSV columns: "
                            + ", ".join(non_finite_columns)
                        )

                    elif invalid_categorical:
                        alertiq_validation_error(
                            "Some required category values are missing or empty. Check these CSV columns: "
                            + ", ".join(invalid_categorical)
                        )

                    elif business_rule_errors:
                        alertiq_validation_error(
                            "Some transaction values do not meet the required validation rules: "
                            + "; ".join(business_rule_errors)
                        )

                    else:
                        st.success(
                            "Your file passed the required checks and is ready for risk assessment."
                        )

                        st.write("### Input Preview")
                        st.dataframe(
                            alertiq_display_dataframe(api_df.head(10)),
                            use_container_width=True
                        )

                        if st.button(
                            "Score Batch Transactions",
                            type="primary",
                            key="generator_v2_score_batch"
                        ):

                            transactions = api_df.to_dict(
                                orient="records"
                            )

                            with st.spinner(
                                "Scoring transactions and allocating review capacity..."
                            ):
                                try:
                                    batch_response = requests.post(
                                        f"{API_URL}/predict/generator-v2/batch",
                                        json={
                                            "transactions": transactions
                                        },
                                        timeout=300
                                    )

                                    if batch_response.status_code == 200:

                                        batch_result = batch_response.json()

                                        expected_ids = (
                                            api_df["transaction_id"].astype(str).tolist()
                                        )

                                        validation_errors = validate_generator_v2_batch_response(
                                            batch_result,
                                            expected_ids
                                        )

                                        if validation_errors:

                                            alertiq_validation_error(
                                                "The risk assessment service returned results "
                                                "that did not pass validation. Please try again."
                                            )

                                        else:

                                            st.session_state[
                                                "generator_v2_batch_result"
                                            ] = batch_result

                                            st.success(
                                                "Batch scoring completed and validation passed."
                                            )

                                    else:
                                        alertiq_validation_error(
                                            f"Batch API failed "
                                            f"({batch_response.status_code}): "
                                            "The batch assessment service could not process the uploaded transactions. Please review the file and try again."
                                        )

                                except requests.RequestException as error:
                                    alertiq_validation_error(
                                        "The batch assessment service is unavailable. Please try again when the service is running."
                                    )

                                except ValueError as error:
                                    alertiq_validation_error(
                                        "The batch assessment service returned an unexpected response. Please try again."
                                    )

        except Exception as error:
            alertiq_validation_error("The uploaded transaction file could not be read. Please check its format.")

    # Display saved results independently of the upload widget.
    batch_result = st.session_state.get(
        "generator_v2_batch_result"
    )

    if batch_result:

        st.divider()
        st.subheader("Batch Assessment Results")

        result_df = pd.DataFrame(
            batch_result["transactions"]
        )

        total_transactions = batch_result["total_transactions"]
        review_count = batch_result["review_count"]
        not_selected = batch_result["not_selected_count"]
        workload = batch_result["actual_review_workload"]
        cutoff = batch_result["cutoff_probability"]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Transactions Assessed",
            f"{total_transactions:,}"
        )

        c2.metric(
            "Selected for Investigation",
            f"{review_count:,}"
        )

        c3.metric(
            "Not Selected for Investigation",
            f"{not_selected:,}"
        )

        c4.metric(
            "Investigation Workload",
            f"{workload:.2%}"
        )

        st.metric(
            "Selection Probability Cutoff",
            f"{cutoff:.4%}"
        )

        st.write("### Ranked Risk Assessment Results")

        display_columns = [
            col for col in [
                "rank",
                "transaction_id",
                "fraud_probability",
                "individual_risk_band",
                "review_selected"
            ]
            if col in result_df.columns
        ]

        st.dataframe(
            alertiq_display_dataframe(result_df[display_columns]),
            use_container_width=True,
            hide_index=True
        )

        review_df = result_df[
            result_df["review_selected"] == True
        ].copy()

        st.write("### Investigation Queue")

        st.metric(
            "Transactions Selected for Investigation",
            f"{len(review_df):,}"
        )

        st.dataframe(
            alertiq_display_dataframe(review_df[display_columns]),
            use_container_width=True,
            hide_index=True
        )


        # --------------------------------
        # IMPORT SELECTED QUEUE TO ALERT MANAGEMENT
        # --------------------------------
        st.divider()
        st.subheader("Add Selected Transactions to Alert Management")

        st.caption(
            "Import only the transactions selected by the risk assessment "
            "review policy into Alert Management."
        )

        if st.button(
            "Add to Alert Management",
            type="primary",
            key="generator_v2_import_alerts"
        ):

            alert_file = BASE_DIR / "data" / "alerts.csv"

            try:
                if not alert_file.exists():
                    alertiq_validation_error("Existing alerts.csv file was not found.")
                elif review_df.empty:
                    st.warning("There are no transactions selected for investigation.")
                else:
                    existing_alerts = pd.read_csv(alert_file)

                    required_alert_columns = [
                        "transaction_id",
                        "fraud_probability",
                        "risk_score",
                        "priority",
                        "status",
                        "investigator",
                        "investigation_notes",
                        "decision",
                        "created_at",
                        "alert_id",
                        "updated_at"
                    ]

                    missing_alert_columns = [
                        col for col in required_alert_columns
                        if col not in existing_alerts.columns
                    ]

                    required_review_columns = [
                        "transaction_id",
                        "fraud_probability",
                        "individual_risk_band"
                    ]

                    missing_review_columns = [
                        col for col in required_review_columns
                        if col not in review_df.columns
                    ]

                    if missing_alert_columns:
                        alertiq_validation_error(
                            f"Alert records are missing required information: "
                            f"{missing_alert_columns}"
                        )

                    elif missing_review_columns:
                        alertiq_validation_error(
                            f"Assessment results are missing required information: "
                            f"{missing_review_columns}"
                        )

                    else:
                        import_df = review_df.copy()

                        import_df["transaction_id"] = (
                            import_df["transaction_id"].astype(str).str.strip()
                        )

                        import_df["fraud_probability"] = pd.to_numeric(
                            import_df["fraud_probability"],
                            errors="coerce"
                        )

                        import_df = import_df[
                            import_df["transaction_id"].ne("")
                            & import_df["fraud_probability"].notna()
                        ].copy()

                        priority_mapping = {
                            "HIGH": "High",
                            "MEDIUM": "Medium",
                            "LOW": "Low"
                        }

                        import_df["priority"] = (
                            import_df["individual_risk_band"]
                            .astype(str)
                            .str.upper()
                            .map(priority_mapping)
                        )

                        if import_df["priority"].isna().any():
                            alertiq_validation_error(
                                "Unknown individual risk band found. "
                                "No alerts were imported."
                            )

                        else:
                            existing_ids = set(
                                existing_alerts["transaction_id"]
                                .dropna()
                                .astype(str)
                                .str.strip()
                            )

                            # Avoid duplicates in both old alerts and this batch.
                            import_df = import_df.drop_duplicates(
                                subset=["transaction_id"],
                                keep="first"
                            )

                            new_alerts = import_df[
                                ~import_df["transaction_id"].isin(existing_ids)
                            ].copy()

                            if new_alerts.empty:
                                st.info(
                                    "All selected transactions already exist "
                                    "in Alert Management. No new alerts added."
                                )

                            else:
                                now = pd.Timestamp.now()
                                date_prefix = now.strftime("%Y%m%d")

                                existing_today = existing_alerts[
                                    existing_alerts["alert_id"]
                                    .astype(str)
                                    .str.startswith(f"ALT-{date_prefix}-")
                                ]

                                existing_sequences = (
                                    existing_today["alert_id"]
                                    .astype(str)
                                    .str.extract(r"-(\d+)$")[0]
                                )

                                existing_sequences = pd.to_numeric(
                                    existing_sequences,
                                    errors="coerce"
                                ).dropna()

                                next_sequence = (
                                    int(existing_sequences.max()) + 1
                                    if not existing_sequences.empty
                                    else 1
                                )

                                count_new = len(new_alerts)

                                new_alerts["risk_score"] = (
                                    new_alerts["fraud_probability"] * 100
                                )

                                new_alerts["status"] = "New"
                                new_alerts["investigator"] = "Unassigned"
                                new_alerts["investigation_notes"] = ""
                                new_alerts["decision"] = "Pending"
                                new_alerts["created_at"] = (
                                    now.isoformat(timespec="seconds")
                                )
                                new_alerts["updated_at"] = ""

                                new_alerts["alert_id"] = [
                                    f"ALT-{date_prefix}-{seq:05d}"
                                    for seq in range(
                                        next_sequence,
                                        next_sequence + count_new
                                    )
                                ]

                                # Preserve the existing CSV schema and column order.
                                new_alerts = new_alerts[
                                    required_alert_columns
                                ]

                                combined_alerts = pd.concat(
                                    [
                                        existing_alerts[required_alert_columns],
                                        new_alerts
                                    ],
                                    ignore_index=True
                                )

                                # Persist only after all validations succeed.
                                combined_alerts.to_csv(
                                    alert_file,
                                    index=False
                                )

                                st.success(
                                    f"Successfully added {count_new:,} "
                                    "new alerts to Alert Management."
                                )

                                st.metric(
                                    "New Alerts Added",
                                    f"{count_new:,}"
                                )

                                st.metric(
                                    "Total Alerts in Queue",
                                    f"{len(combined_alerts):,}"
                                )

                                st.write("Alert Priority Distribution:")
                                st.dataframe(
                                    alertiq_display_dataframe(
                                        new_alerts["priority"]
                                        .value_counts()
                                        .rename_axis("Priority")
                                        .reset_index(name="Alerts")
                                    ),
                                    use_container_width=True,
                                    hide_index=True
                                )

                                st.info(
                                    "Open Alert Management from the dashboard "
                                    "navigation to investigate these alerts."
                                )

            except Exception as error:
                alertiq_validation_error("Selected transactions could not be added to Alert Management. Please try again.")

        # Download all scored transactions
        full_csv = result_df.to_csv(
            index=False
        ).encode("utf-8")

        # Download only selected review transactions
        review_csv = review_df.to_csv(
            index=False
        ).encode("utf-8")

        d1, d2 = st.columns(2)

        d1.download_button(
            "Download All Assessment Results",
            data=full_csv,
            file_name="generator_v2_batch_scored_results.csv",
            mime="text/csv",
            key="generator_v2_download_full"
        )

        d2.download_button(
            "Download Investigation Queue",
            data=review_csv,
            file_name="generator_v2_review_queue.csv",
            mime="text/csv",
            key="generator_v2_download_review"
        )

        st.caption(
            "Review allocation is calculated within this uploaded batch. "
            "It is not an individual transaction risk threshold."
        )

# Clear AlertIQ loading overlay after rendering.
alertiq_loader_placeholder.empty()
