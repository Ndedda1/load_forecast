import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from datetime import datetime

# --- 1. HELPER FUNCTIONS (Defined at the top to avoid 'not defined' errors) ---

def style_trend_column(row):
    """
    Applies Red/Green colors to the 'Trend' column based on the Status.
    Index 3 is the 'Trend' column in our display_df.
    """
    styles = [''] * len(row)
    if "INCLINING" in str(row['Trend']):
        styles[3] = 'color: #d32f2f; font-weight: bold;'
    elif "DECLINING" in str(row['Trend']):
        styles[3] = 'color: #388e3c; font-weight: bold;'
    return styles

# --- 2. PAGE SETTINGS & STYLING ---
st.set_page_config(page_title="Clinic Intel Desktop", layout="wide", page_icon="🏥")

st.markdown("""
    <style>
    [data-testid="stMetricValue"] { font-size: 28px !important; font-weight: 700; color: #0047AB; }
    [data-testid="stMetricLabel"] { font-size: 16px !important; color: #555; }
    .main { background-color: #fcfcfc; }
    .stDataFrame { border: 1px solid #e6e9ef; border-radius: 10px; }
    </style>
    """, unsafe_allow_html=True)

st.title("🏥 Clinic Patient Load Intelligence")
st.markdown("---")

# --- 3. SIDEBAR ---
st.sidebar.header("📥 Data Management")
uploaded_file = st.sidebar.file_uploader("Upload Patient Diagnosis", type=['xlsx', 'csv'])

if uploaded_file:
    try:
        # Load Data
        df_raw = pd.read_excel(uploaded_file) if uploaded_file.name.endswith('.xlsx') else pd.read_csv(uploaded_file)
        visit_cols = [c for c in df_raw.columns if 'visits' in c.lower()]
        
        all_predictions = {}
        historical_stats = []

        # Forecasting Engine
        for index, row in df_raw.iterrows():
            disease = row['disease_name']
            history = row[visit_cols].values.flatten().astype(float)
            
            try:
                model = ExponentialSmoothing(history, trend='add', seasonal=None).fit()
                forecast = max(0, round(model.forecast(1)[0]))
            except:
                forecast = round(history[-1])

            yesterday = int(history[-1])
            
            # Clean Trend Labels
            if forecast > yesterday:
                status_label = "📈 INCLINING"
            elif forecast < yesterday:
                status_label = "📉 DECLINING"
            else:
                status_label = "⚖️ STABLE"

            all_predictions[disease] = forecast
            historical_stats.append({
                "Disease": disease,
                "Yesterday": yesterday,
                "Forecast": forecast,
                "Trend": status_label,
                "Avg_Daily": int(round(np.mean(history)))
            })

        summary_df = pd.DataFrame(historical_stats)

        # --- 4. EXECUTIVE SUMMARY ---
        st.subheader("📊 Executive Overview")
        k1, k2, k3, k4 = st.columns(4)
        
        total_pred = sum(all_predictions.values())
        yesterday_total = df_raw[visit_cols[-1]].sum()
        perc_change = ((total_pred - yesterday_total) / yesterday_total * 100) if yesterday_total > 0 else 0
        
        with k1:
            # Color code: Red for more patients, Green for fewer
            st.metric(
                label="Total Clinic Forecast", 
                value=f"{total_pred} Patients", 
                delta=f"{perc_change:.1f}% vs Today", 
                delta_color="inverse" 
            )
        
        with k2:
            inc_list = summary_df[summary_df['Trend'].str.contains("INCLINING")]
            most_inc = inc_list.sort_values('Forecast', ascending=False).iloc[0]['Disease'] if not inc_list.empty else "None"
            st.metric("Most Inclining", most_inc[:15] + ".." if len(most_inc) > 15 else most_inc)
            
        with k3:
            dec_list = summary_df[summary_df['Trend'].str.contains("DECLINING")]
            most_dec = dec_list.sort_values('Forecast', ascending=True).iloc[0]['Disease'] if not dec_list.empty else "None"
            st.metric("Most Declining", most_dec[:15] + ".." if len(most_dec) > 15 else most_dec)
            
        with k4:
            peak_load = summary_df.sort_values('Forecast', ascending=False).iloc[0]['Disease']
            st.metric("🔥 Peak Load", peak_load[:15] + ".." if len(peak_load) > 15 else peak_load)

        st.markdown("---")

        # --- 5. VISUALS: TOP 10 & SELECTOR ---
        col_left, col_right = st.columns([1, 1])
        top_10 = summary_df.sort_values('Forecast', ascending=False).head(10)

        with col_left:
            st.subheader("📊 Staffing Priorities (Top 10)")
            fig_bar = px.bar(top_10, x='Forecast', y='Disease', orientation='h', 
                             color='Forecast', color_continuous_scale='Blues', text='Forecast')
            fig_bar.update_layout(height=400, yaxis={'categoryorder':'total ascending'}, margin=dict(l=0, r=0, t=10, b=10))
            st.plotly_chart(fig_bar, use_container_width=True)

        with col_right:
            st.subheader("🔍 Historical Deep Dive")
            selected = st.selectbox("Search disease history:", options=top_10['Disease'].tolist())
            
            if selected:
                hist_vals = df_raw[df_raw['disease_name'] == selected][visit_cols].values.flatten().astype(float)
                fig_line = go.Figure()
                fig_line.add_trace(go.Scatter(y=hist_vals, name='Actual', line=dict(color='#0047AB', width=3)))
                fig_line.add_trace(go.Scatter(x=[len(hist_vals)], y=[all_predictions[selected]], 
                                              mode='markers', marker=dict(size=12, color='red', symbol='star'), name='Forecast'))
                fig_line.update_layout(height=300, margin=dict(l=0, r=0, t=20, b=0), hovermode="x unified")
                st.plotly_chart(fig_line, use_container_width=True)

        # --- 6. COMPREHENSIVE TREND SUMMARY TABLE ---
        st.markdown("---")
        st.subheader("📋 Comprehensive Trend Registry")
        
        search_query = st.text_input("🔍 Filter by disease name:", "")
        
        # COLUMN REORDER: Disease | Yesterday | Forecast | Trend | Avg_Daily
        display_df = summary_df[['Disease', 'Yesterday', 'Forecast', 'Trend', 'Avg_Daily']]
        
        if search_query:
            display_df = display_df[display_df['Disease'].str.contains(search_query, case=False)]

        # Applying the styling function defined at the top
        st.dataframe(
            display_df.style.apply(style_trend_column, axis=1), 
            use_container_width=True, 
            hide_index=True
        )

        # --- 7. TIMESTAMP & EXPORT ---
        now = datetime.now().strftime("%d %B %Y, %H:%M:%S")
        st.caption(f"🏁 Data Processed: {now} (Nairobi Time)")

        csv = display_df.to_csv(index=False).encode('utf-8')
        st.sidebar.markdown("---")
        st.sidebar.download_button("📩 Download CSV Report", csv, "clinic_report.csv", "text/csv", use_container_width=True)

    except Exception as e:
        st.error(f"Error processing data: {e}")
else:
    st.info("👋 Hello. Please upload the 'Patient Diagnosis' file.")