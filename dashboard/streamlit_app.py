import json
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "outputs" / "cafe_analytics.db"
CSV_PATH = ROOT / "outputs" / "analytics_events.csv"


st.set_page_config(page_title="Cafe Satisfaction Dashboard", layout="wide")
st.title("Cafe Customer Satisfaction Dashboard")


@st.cache_data(ttl=2)
def load_data() -> pd.DataFrame:
    if not DB_PATH.exists():
        return pd.DataFrame()
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query("SELECT * FROM analytics_events ORDER BY id ASC", conn)
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


df = load_data()

if df.empty:
    st.info("No analytics yet. Run `python app.py --source 0` first.")
    st.stop()

latest = df.iloc[-1]
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total detected customers", int(latest["total_customers"]))
col2.metric("Active customers", int(latest["active_customers"]))
col3.metric("Satisfaction", f"{latest['satisfaction_percent']:.1f}%")
col4.metric("Avg raw score", f"{latest['average_raw_score']:.2f}")

left, right = st.columns([1, 1])

with left:
    st.subheader("Satisfaction Trend")
    st.line_chart(df.set_index("timestamp")["satisfaction_percent"])

with right:
    st.subheader("Live Emotion Distribution")
    distribution = json.loads(latest["emotion_distribution"] or "{}")
    if distribution:
        fig, ax = plt.subplots()
        ax.pie(distribution.values(), labels=distribution.keys(), autopct="%1.1f%%", startangle=90)
        ax.axis("equal")
        st.pyplot(fig)
    else:
        st.write("No active emotion data.")

st.subheader("Recent Alerts")
alerts = json.loads(latest["alerts"] or "[]")
if alerts:
    for alert in alerts:
        st.error(alert)
else:
    st.success("No active alerts.")

st.subheader("Recent Analytics")
st.dataframe(df.tail(100).sort_values("timestamp", ascending=False), use_container_width=True)

if CSV_PATH.exists():
    st.download_button(
        "Download CSV",
        data=CSV_PATH.read_bytes(),
        file_name="cafe_analytics.csv",
        mime="text/csv",
    )
