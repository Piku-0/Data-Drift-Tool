# =======================================
# Streamlit Interactive Data Drift Dashboard
# Vertical Feature Tabs (Histograms + Metrics)
# =======================================

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os
from drift_checker import run_drift_check
from config import OLD_FILE_PATH, NEW_FILE_PATH, HISTORY_FILE, KS_THRESHOLD, KL_THRESHOLD, PRIOR_THRESHOLD

from streamlit.components.v1 import html as st_html

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(page_title="Data Drift Dashboard", layout="wide", initial_sidebar_state="expanded")
st.title("📊 Data Drift Detection Dashboard")
st.markdown("""
This dashboard monitors **data drift** in ML pipelines.  
Upload OLD and NEW datasets to visualize drift metrics and historical trends.
""")

# -----------------------------
# Helper: Animated circular metric (SVG based) - fixed to accept `key`
# -----------------------------
import math
# The font_family variable is now passed as an argument to this function
def circular_metric(value, max_value, label, font_family, key=None, size=150, decimals=2):
    """
    Renders an animated SVG circular metric into Streamlit.
    """
    # Safe value checks
    try:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            display_str = "NaN"
            pct = 0.0
        else:
            display_str = f"{value:.{decimals}f}"
            denom = max_value if (max_value is not None and max_value != 0) else 1e-12
            pct = max(min(float(value) / float(denom), 1.0), 0.0)
    except Exception:
        display_str = str(value)
        pct = 0.0

    track_color = "#333333"
    ring_color = "#00A3A3"
    text_color_value = "#FFFFFF"
    text_color_label = "#AAAAAA"
    bg_color = "transparent"

    fill_pct = round(pct * 100, 3)

    html = f"""
    <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;background:{bg_color};">
      <div style="position:relative;width:{size}px;height:{size}px;filter: drop-shadow(0 2px 6px rgba(0,0,0,0.08));">
        <svg viewBox="0 0 36 36" width="{size}" height="{size}" style="transform:rotate(-90deg);">
          <path d="M18 2 a 16 16 0 1 1 0 32 a 16 16 0 1 1 0 -32"
                fill="none" stroke="{track_color}" stroke-width="4" stroke-linecap="round"/>
          <path d="M18 2 a 16 16 0 1 1 0 32 a 16 16 0 1 1 0 -32"
                fill="none" stroke="{ring_color}" stroke-width="4" stroke-linecap="round"
                stroke-dasharray="0,100" stroke-dashoffset="2">
            <animate attributeName="stroke-dasharray"
                     from="0,100" to="{fill_pct},100"
                     dur="0.9s" begin="0s" fill="freeze" />
          </path>
        </svg>
        <div style="
          position:absolute;top:50%;left:50%;
          transform:translate(-50%,-50%);
          font-weight:700;
          font-size:{int(size*0.28)}px;
          color:{text_color_value};
          line-height:1;
          font-family:{font_family};
          ">
          {display_str}
        </div>
      </div>
      <div style="margin-top:6px;font-size:12px;color:{text_color_label};font-weight:500;font-family:{font_family};">
        {label}
      </div>
    </div>
    """
    st_html(html, height=size + 60, scrolling=False)

# -----------------------------
# Upload Datasets
# -----------------------------
st.header("1️⃣ Upload Datasets")
col1, col2 = st.columns(2)
with col1:
    old_file = st.file_uploader("Upload OLD Dataset CSV", type=["csv"])
with col2:
    new_file = st.file_uploader("Upload NEW Dataset CSV", type=["csv"])

# -----------------------------
# Sidebar Thresholds
# -----------------------------
st.sidebar.header("⚙️ Drift Threshold Settings")
ks_threshold = st.sidebar.slider("KS Statistic Threshold", 0.0, 1.0, KS_THRESHOLD, 0.01)
kl_threshold = st.sidebar.slider("KL Divergence Threshold", 0.0, 1.0, KL_THRESHOLD, 0.01)
prior_threshold = st.sidebar.slider("Prior Drift Threshold", 0.0, 1.0, PRIOR_THRESHOLD, 0.01)

# -----------------------------
# Main Logic
# -----------------------------
if old_file and new_file:
    old_df = pd.read_csv(old_file)
    new_df = pd.read_csv(new_file)
    old_df.to_csv(OLD_FILE_PATH, index=False)
    new_df.to_csv(NEW_FILE_PATH, index=False)
    st.success("✅ Datasets loaded successfully!")

    results_df = run_drift_check(OLD_FILE_PATH, NEW_FILE_PATH)
    numeric_cols = old_df.select_dtypes(include=['float64', 'int64']).columns
    
    # Define font_family globally to be accessible by all tabs
    font_family = "'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Covariate Drift", "Prior Drift", "Concept Drift", "Historical Trends", "Heatmap Summary"
    ])

    # -----------------------------
    # Tab 1: Covariate Drift
    # -----------------------------
    with tab1:
        st.header("2️⃣ Covariate Drift")
        
        left_col, right_col = st.columns([1, 4])

        with left_col:
            feature = st.radio(
                "Select Feature", 
                options=numeric_cols,
                label_visibility="collapsed"
            )

        with right_col:
            st.subheader(f"Distribution: {feature}")
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Histogram(
                x=old_df[feature], nbinsx=20, name="Old Data", 
                marker_color='blue', opacity=0.7
            ))
            fig_hist.add_trace(go.Histogram(
                x=new_df[feature], nbinsx=20, name="New Data", 
                marker_color='orange', opacity=0.7
            ))
            fig_hist.update_layout(
                barmode='overlay',
                title_text=f"{feature} Distribution (Old vs New)",
                xaxis_title_text=feature,
                yaxis_title_text="Count",
                legend_title_text="Dataset"
            )
            st.plotly_chart(fig_hist, use_container_width=True)

            stats_old = {
                "Mean": old_df[feature].mean(), "Median": old_df[feature].median(),
                "Mode": old_df[feature].mode().iloc[0] if not old_df[feature].mode().empty else None,
                "Max": old_df[feature].max(), "Min": old_df[feature].min(), "Std": old_df[feature].std()
            }
            stats_new = {
                "Mean": new_df[feature].mean(), "Median": new_df[feature].median(),
                "Mode": new_df[feature].mode().iloc[0] if not new_df[feature].mode().empty else None,
                "Max": new_df[feature].max(), "Min": new_df[feature].min(), "Std": new_df[feature].std()
            }
            
            st.subheader("🎯 Animated Circular Metrics")
            max_val = max(new_df[feature].max(), old_df[feature].max(), 1e-12)

            metrics_row1 = ['Mean', 'Median', 'Mode']
            metrics_row2 = ['Max', 'Min', 'Std']

            cols1 = st.columns(3)
            for i, metric in enumerate(metrics_row1):
                with cols1[i]:
                    st.markdown(f"<p style='text-align: center; font-weight: 600; color: #FFFFFF; font-family: {font_family};'>{metric}</p>", unsafe_allow_html=True)
                    m1, m2 = st.columns(2)
                    with m1:
                        circular_metric(stats_old.get(metric), max_val, "Old Data", font_family, key=f"old_{feature}_{metric}_r1")
                    with m2:
                        circular_metric(stats_new.get(metric), max_val, "New Data", font_family, key=f"new_{feature}_{metric}_r1")
            
            st.divider()

            cols2 = st.columns(3)
            for i, metric in enumerate(metrics_row2):
                with cols2[i]:
                    st.markdown(f"<p style='text-align: center; font-weight: 600; color: #FFFFFF; font-family: {font_family};'>{metric}</p>", unsafe_allow_html=True)
                    m1, m2 = st.columns(2)
                    with m1:
                        circular_metric(stats_old.get(metric), max_val, "Old Data", font_family, key=f"old_{feature}_{metric}_r2")
                    with m2:
                        circular_metric(stats_new.get(metric), max_val, "New Data", font_family, key=f"new_{feature}_{metric}_r2")

    # -----------------------------
    # Tab 2: Prior Drift
    # -----------------------------
    with tab2:
        st.header("3️⃣ Prior Drift")
        target_col = 'target' if 'target' in old_df.columns else None
        if target_col:
            old_target_counts = old_df[target_col].value_counts(normalize=True)
            new_target_counts = new_df[target_col].value_counts(normalize=True)
            prior_drift_val = results_df.loc[results_df['Feature'] == target_col, 'Prior Drift'].values[0]

            df_prior = pd.DataFrame({
                "Class": old_target_counts.index.tolist(),
                "Old Distribution": old_target_counts.values,
                "New Distribution": new_target_counts.reindex(old_target_counts.index, fill_value=0).values
            })
            fig_prior = px.bar(df_prior, x="Class", y=["Old Distribution", "New Distribution"],
                                barmode='group', title="Target Distribution Comparison")
            st.plotly_chart(fig_prior, use_container_width=True)
        else:
            st.warning("No target column found for prior drift.")

    # -----------------------------
    # Tab 3: Concept Drift
    # -----------------------------
    with tab3:
        st.header("4️⃣ Concept Drift")
        concept_acc_vals = results_df.set_index('Feature')['Concept Drift Accuracy'].dropna()
        
        if not concept_acc_vals.empty:
            num_columns = 4 
            cols = st.columns(num_columns)
            
            feature_list = concept_acc_vals.index.tolist()
            for i, feat in enumerate(feature_list):
                col_index = i % num_columns
                with cols[col_index]:
                    circular_metric(
                        value=concept_acc_vals[feat],
                        max_value=1.0,
                        label=f"{feat}",
                        font_family=font_family,
                        key=f"concept_{feat}",
                        size=170,
                        decimals=2
                    )
        else:
            st.info("No concept drift data available to display.")

    # -----------------------------
    # Tab 4: Historical Trends
    # -----------------------------
    with tab4:
        st.header("5️⃣ Historical Drift Trends")
        if os.path.exists(HISTORY_FILE):
            history_df = pd.read_csv(HISTORY_FILE)
            fig_trend = px.line(
                history_df,
                x="Timestamp",
                y=["KS Statistic", "KL Divergence", "Prior Drift", "Concept Drift Accuracy"],
                color="Feature",
                markers=True,
                title="Historical Drift Metrics by Feature"
            )
            st.plotly_chart(fig_trend, use_container_width=True)
        else:
            st.info("No historical data available yet.")

    # -----------------------------
    # Tab 5: Heatmap Summary
    # -----------------------------
    with tab5:
        st.header("6️⃣ Heatmap Summary")
        heatmap_df = results_df.set_index('Feature').loc[numeric_cols][['KS Statistic', 'KL Divergence']]

        # Prepare data for the heatmap
        z_values = heatmap_df.values
        x_labels = heatmap_df.columns
        y_labels = heatmap_df.index

        # Create detailed hover text for a better user experience
        hover_text = []
        for r_idx, row in enumerate(y_labels):
            hover_row = []
            for c_idx, col in enumerate(x_labels):
                val = z_values[r_idx][c_idx]
                hover_row.append(f'Feature: {row}<br>Metric: {col}<br>Value: {val:.3f}')
            hover_text.append(hover_row)

        # Create the heatmap figure with annotations and a new colorscale
        fig_heat = go.Figure(data=go.Heatmap(
            z=z_values,
            x=x_labels,
            y=y_labels,
            colorscale='YlOrRd',  # Professional Yellow-Orange-Red scale
            text=heatmap_df.round(3).values, # Data for annotations
            texttemplate="%{text}", # Display the text on cells
            hovertext=hover_text, # Use the custom hover text
            hoverinfo='text',
            colorbar=dict(title='Drift Score') # Add a title to the color bar
        ))

        # Further style updates for a cleaner, more modern look
        fig_heat.update_traces(textfont_size=12)
        fig_heat.update_layout(
            title="Feature-wise Covariate Drift (KS & KL)",
            xaxis_title="Metric",
            yaxis_title="Feature",
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)'
        )
        fig_heat.update_xaxes(showgrid=False)
        fig_heat.update_yaxes(showgrid=False)

        # Display the chart in Streamlit
        st.plotly_chart(fig_heat, use_container_width=True)