import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# Page config
st.set_page_config(page_title=" Fraud Detection Dashboard", layout="wide")

# Title
st.title(" Fraud Transaction Detection Dashboard")
st.markdown("---")

# Load data
@st.cache_data
def load_data():
    fraud_df = pd.read_csv("fraud_transactions.csv")
    all_df = pd.read_csv("test_transaction.csv")
    return fraud_df, all_df

fraud_df, all_df = load_data()

# Key metrics
col1, col2, col3, col4 = st.columns(4)

# Conversion rate: 1 USD = 83 INR
USD_TO_INR = 83

total_transactions = len(all_df)
fraud_count = len(fraud_df)
fraud_rate = (fraud_count / total_transactions) * 100
total_fraud_amount = fraud_df['TransactionAmt'].sum() * USD_TO_INR

with col1:
    st.metric("Total Transactions Processed", f"{total_transactions:,}")
with col2:
    st.metric("Fraud Transactions Detected", f"{fraud_count:,}")
with col3:
    st.metric("Fraud Rate (%)", f"{fraud_rate:.2f}%")
with col4:
    st.metric("Total Fraud Amount (₹)", f"₹{total_fraud_amount:,.2f}")

st.markdown("---")

# Charts section
col1, col2 = st.columns(2)

# 1. Transaction Amount Distribution
with col1:
    st.subheader("📊 Fraud Amount Distribution")
    fraud_df_inr = fraud_df.copy()
    fraud_df_inr['TransactionAmt'] = fraud_df_inr['TransactionAmt'] * USD_TO_INR
    fig_amt = px.histogram(fraud_df_inr, x='TransactionAmt', nbins=50, 
                           title="Distribution of Fraudulent Transaction Amounts",
                           labels={'TransactionAmt': 'Amount (₹)'})
    fig_amt.update_layout(hovermode='x unified', height=400)
    st.plotly_chart(fig_amt, use_container_width=True)

# 2. Fraud Probability Distribution
with col2:
    st.subheader("📈 Fraud Probability Distribution")
    fig_prob = px.histogram(fraud_df, x='fraud_probability', nbins=30,
                           title="Distribution of Fraud Probability Scores",
                           labels={'fraud_probability': 'Probability Score'})
    fig_prob.update_layout(hovermode='x unified', height=400)
    st.plotly_chart(fig_prob, use_container_width=True)

st.markdown("---")

# Top 10 Email Domains
if 'P_emaildomain' in fraud_df.columns:
    st.subheader("📧 Top Fraud Email Domains")
    top_emails = fraud_df['P_emaildomain'].value_counts().head(10)
    fig_emails = px.bar(x=top_emails.values, y=top_emails.index,
                       orientation='h', title="Top 10 Email Domains",
                       labels={'x': 'Count', 'y': 'Email Domain'})
    fig_emails.update_layout(height=400)
    st.plotly_chart(fig_emails, use_container_width=True)

st.markdown("---")

# 5. Transaction Amount by Device Type
if 'DeviceType' in fraud_df.columns:
    st.subheader("📱 Fraud by Device Type")
    device_fraud = fraud_df.groupby('DeviceType').agg({
        'TransactionAmt': ['sum', 'count', 'mean']
    }).round(2)
    device_fraud.columns = ['Total Amount (₹)', 'Count', 'Avg Amount (₹)']
    device_fraud['Total Amount (₹)'] = device_fraud['Total Amount (₹)'] * USD_TO_INR
    device_fraud['Avg Amount (₹)'] = device_fraud['Avg Amount (₹)'] * USD_TO_INR
    
    fig_device = px.bar(device_fraud.reset_index(), x='DeviceType', y='Count',
                       title="Fraud Transaction Count by Device Type",
                       labels={'Count': 'Number of Frauds', 'DeviceType': 'Device Type'})
    fig_device.update_layout(height=400)
    st.plotly_chart(fig_device, use_container_width=True)

st.markdown("---")

# Data Table
st.subheader("📋 Detailed Fraud Transactions (First 100)")
display_cols = ['TransactionID', 'TransactionAmt', 'fraud_probability', 'card1', 'P_emaildomain']
display_cols = [col for col in display_cols if col in fraud_df.columns]

st.dataframe(
    fraud_df[display_cols].head(100),
    use_container_width=True,
    height=400
)

# Download button
st.markdown("---")
col1, col2, col3 = st.columns(3)

with col1:
    csv = fraud_df.to_csv(index=False)
    st.download_button(
        label="📥 Download Fraud Transactions (CSV)",
        data=csv,
        file_name="fraud_transactions_report.csv",
        mime="text/csv"
    )

# Summary Statistics
st.markdown("---")
st.subheader("📊 Summary Statistics")

summary_col1, summary_col2, summary_col3 = st.columns(3)

with summary_col1:
    st.write("**Amount Statistics**")
    st.write(f"Min: ₹{fraud_df['TransactionAmt'].min() * USD_TO_INR:,.2f}")
    st.write(f"Max: ₹{fraud_df['TransactionAmt'].max() * USD_TO_INR:,.2f}")
    st.write(f"Avg: ₹{fraud_df['TransactionAmt'].mean() * USD_TO_INR:,.2f}")
    st.write(f"Median: ₹{fraud_df['TransactionAmt'].median() * USD_TO_INR:,.2f}")

with summary_col2:
    st.write("**Probability Statistics**")
    st.write(f"Min: {fraud_df['fraud_probability'].min():.4f}")
    st.write(f"Max: {fraud_df['fraud_probability'].max():.4f}")
    st.write(f"Avg: {fraud_df['fraud_probability'].mean():.4f}")
    st.write(f"Median: {fraud_df['fraud_probability'].median():.4f}")

with summary_col3:
    st.write("**Dataset Overview**")
    st.write(f"Total Fraud Cases: {len(fraud_df):,}")
    st.write(f"Fraud Rate: {fraud_rate:.2f}%")
    st.write(f"Avg Fraud per Transaction: ₹{total_fraud_amount/fraud_count:,.2f}")
    st.write(f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

st.markdown("---")
st.info("Dashboard automatically refreshes when new data is available. Last updated: " + datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
