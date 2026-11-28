import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st

def clean_enterprise_records(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, float, float]:
    """Improves dataset completeness across attributes using statistical imputation."""
    initial_completeness = (1 - raw_df.isna().mean().mean()) * 100
    df = raw_df.drop_duplicates().copy()

    num_cols = df.select_dtypes(include=[np.number]).columns
    cat_cols = df.select_dtypes(exclude=[np.number]).columns

    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())
    for col in cat_cols:
        mode_val = df[col].mode()
        df[col] = df[col].fillna(mode_val[0] if not mode_val.empty else "Unknown")

    final_completeness = (1 - df.isna().mean().mean()) * 100
    return df, round(initial_completeness, 2), round(final_completeness, 2)

def render_dashboard():
    st.set_page_config(page_title="Enterprise ML & ETL Analytics", layout="wide")
    st.title("Operational ETL & Predictive Analytics Dashboard")

    uploaded = st.file_uploader("Upload Processed CSV Dataset", type=["csv"])
    if uploaded:
        df = pd.read_csv(uploaded)
        cleaned_df, before, after = clean_enterprise_records(df)
        col1, col2, col3 = st.columns(3)
        col1.metric("Records Processed", f"{len(cleaned_df):,}")
        col2.metric("Initial Completeness", f"{before}%")
        col3.metric("Post-ETL Completeness", f"{after}%", delta=f"+{round(after - before, 2)}%")

        num_cols = cleaned_df.select_dtypes(include=[np.number]).columns.tolist()
        if len(num_cols) >= 2:
            fig = px.scatter(cleaned_df, x=num_cols[0], y=num_cols[1], title="Feature Distribution")
            st.plotly_chart(fig, use_container_width=True)

if __name__ == "__main__":
    render_dashboard()
