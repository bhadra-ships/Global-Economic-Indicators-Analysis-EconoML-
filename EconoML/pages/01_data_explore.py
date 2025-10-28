import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os

# Add utils directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))

from data_processing import load_and_preprocess_data
from visualization import create_correlation_heatmap, create_time_series_plot, create_scatter_plot, create_boxplot
from data_export import export_to_csv, export_to_excel, export_to_json

st.set_page_config(
    page_title="Data Exploration",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Data Exploration")
st.markdown("### Comprehensive analysis of global economic indicators")

@st.cache_data
def load_data():
    """Load and cache the dataset"""
    try:
        df = pd.read_csv("data/economic_indicators_dataset_2010_2023.csv")
        return df
    except FileNotFoundError:
        st.error("Dataset not found. Please ensure the CSV file exists in the data/ directory.")
        return None

def main():
    # Load data
    df = load_data()
    
    if df is None:
        return
    
    # Sidebar filters
    st.sidebar.header("Filters")
    
    # Country filter
    countries = sorted(df['Country'].unique())
    selected_countries = st.sidebar.multiselect(
        "Select Countries",
        countries,
        default=countries[:5] if len(countries) > 5 else countries
    )
    
    # Year filter
    df['Year'] = pd.to_datetime(df['Date']).dt.year
    years = sorted(df['Year'].unique())
    year_range = st.sidebar.select_slider(
        "Year Range",
        options=years,
        value=(years[0], years[-1])
    )
    
    # Filter data
    filtered_df = df[
        (df['Country'].isin(selected_countries)) &
        (df['Year'] >= year_range[0]) &
        (df['Year'] <= year_range[1])
    ]
    
    if filtered_df.empty:
        st.warning("No data available for the selected filters.")
        return
    
    # Dataset Overview
    st.header("📈 Dataset Overview")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Basic Statistics")
        # Display basic statistics
        numeric_cols = filtered_df.select_dtypes(include=['float64', 'int64']).columns
        st.dataframe(filtered_df[numeric_cols].describe())
    
    with col2:
        st.subheader("Data Sample")
        st.dataframe(filtered_df.head(10))
    
    # Data Export Section
    st.header("💾 Export Data")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # CSV Export
        csv_data, csv_filename = export_to_csv(filtered_df)
        st.download_button(
            label="📥 Download as CSV",
            data=csv_data,
            file_name=csv_filename,
            mime="text/csv"
        )
    
    with col2:
        # Excel Export
        excel_data, excel_filename = export_to_excel(filtered_df, sheet_name='Economic Data')
        st.download_button(
            label="📊 Download as Excel",
            data=excel_data,
            file_name=excel_filename,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
    
    with col3:
        # JSON Export
        json_data, json_filename = export_to_json(filtered_df)
        st.download_button(
            label="📋 Download as JSON",
            data=json_data,
            file_name=json_filename,
            mime="application/json"
        )
    
    st.info(f"💡 Exporting {len(filtered_df)} rows with {len(filtered_df.columns)} columns")
    
    # Key Metrics
    st.header("📊 Key Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        avg_gdp = filtered_df['GDP Growth Rate (%)'].mean()
        st.metric("Average GDP Growth", f"{avg_gdp:.2f}%")
    
    with col2:
        avg_inflation = filtered_df['Inflation Rate (%)'].mean()
        st.metric("Average Inflation", f"{avg_inflation:.2f}%")
    
    with col3:
        avg_unemployment = filtered_df['Unemployment Rate (%)'].mean()
        st.metric("Average Unemployment", f"{avg_unemployment:.2f}%")
    
    with col4:
        avg_interest = filtered_df['Interest Rate (%)'].mean()
        st.metric("Average Interest Rate", f"{avg_interest:.2f}%")
    
    # Correlation Analysis
    st.header("🔗 Correlation Analysis")
    
    # Create correlation heatmap
    numeric_df = filtered_df.select_dtypes(include=['float64', 'int64'])
    correlation_matrix = numeric_df.corr()
    
    fig_corr = create_correlation_heatmap(correlation_matrix)
    st.plotly_chart(fig_corr, use_container_width=True)
    
    # Key correlations
    st.subheader("Key Correlations with GDP Growth")
    gdp_corr = correlation_matrix['GDP Growth Rate (%)'].sort_values(key=abs, ascending=False)[1:]  # Exclude self-correlation
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Strongest Positive Correlations:**")
        positive_corr = gdp_corr[gdp_corr > 0].head(3)
        for indicator, corr in positive_corr.items():
            st.write(f"• {indicator}: {corr:.3f}")
    
    with col2:
        st.write("**Strongest Negative Correlations:**")
        negative_corr = gdp_corr[gdp_corr < 0].head(3)
        for indicator, corr in negative_corr.items():
            st.write(f"• {indicator}: {corr:.3f}")
    
    # Time Series Analysis
    st.header("📈 Time Series Analysis")
    
    # GDP Growth vs Inflation over time
    fig_time = create_time_series_plot(filtered_df, selected_countries)
    st.plotly_chart(fig_time, use_container_width=True)
    
    # Scatter Plot Analysis
    st.header("🎯 Scatter Plot Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        x_axis = st.selectbox(
            "X-axis",
            numeric_cols,
            index=list(numeric_cols).index('Inflation Rate (%)') if 'Inflation Rate (%)' in numeric_cols else 0
        )
    
    with col2:
        y_axis = st.selectbox(
            "Y-axis",
            numeric_cols,
            index=list(numeric_cols).index('GDP Growth Rate (%)') if 'GDP Growth Rate (%)' in numeric_cols else 1
        )
    
    fig_scatter = create_scatter_plot(filtered_df, x_axis, y_axis)
    st.plotly_chart(fig_scatter, use_container_width=True)
    
    # Box Plot Analysis
    st.header("📦 Distribution Analysis")
    
    indicator_for_box = st.selectbox(
        "Select indicator for distribution analysis",
        numeric_cols,
        index=list(numeric_cols).index('GDP Growth Rate (%)') if 'GDP Growth Rate (%)' in numeric_cols else 0
    )
    
    fig_box = create_boxplot(filtered_df, indicator_for_box)
    st.plotly_chart(fig_box, use_container_width=True)
    
    # Country Comparison
    st.header("🌍 Country Comparison")
    
    if len(selected_countries) > 1:
        # Average indicators by country
        country_avg = filtered_df.groupby('Country')[numeric_cols].mean().reset_index()
        
        # Create comparison chart
        fig_country = go.Figure()
        
        for country in selected_countries:
            country_data = country_avg[country_avg['Country'] == country]
            if not country_data.empty:
                fig_country.add_trace(go.Scatter(
                    x=['GDP Growth', 'Inflation', 'Unemployment', 'Interest Rate'],
                    y=[
                        country_data['GDP Growth Rate (%)'].iloc[0],
                        country_data['Inflation Rate (%)'].iloc[0],
                        country_data['Unemployment Rate (%)'].iloc[0],
                        country_data['Interest Rate (%)'].iloc[0]
                    ],
                    mode='lines+markers',
                    name=country,
                    line=dict(width=3),
                    marker=dict(size=8)
                ))
        
        fig_country.update_layout(
            title="Average Economic Indicators by Country",
            xaxis_title="Economic Indicator",
            yaxis_title="Rate (%)",
            hovermode='x unified'
        )
        
        st.plotly_chart(fig_country, use_container_width=True)
    
    # Data Quality Report
    st.header("🔍 Data Quality Report")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Missing Values")
        missing_data = filtered_df.isnull().sum()
        missing_df = pd.DataFrame({
            'Column': missing_data.index,
            'Missing Count': missing_data.values,
            'Missing %': (missing_data.values / len(filtered_df) * 100).round(2)
        })
        st.dataframe(missing_df[missing_df['Missing Count'] > 0])
    
    with col2:
        st.subheader("Data Types")
        dtype_df = pd.DataFrame({
            'Column': filtered_df.dtypes.index,
            'Data Type': filtered_df.dtypes.values
        })
        st.dataframe(dtype_df)
    
    # Export filtered data
    st.header("💾 Export Data")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("Download Filtered Data as CSV"):
            csv = filtered_df.to_csv(index=False)
            st.download_button(
                label="Click to Download",
                data=csv,
                file_name=f"filtered_economic_data_{year_range[0]}_{year_range[1]}.csv",
                mime="text/csv"
            )
    
    with col2:
        st.metric("Filtered Records", len(filtered_df))

if __name__ == "__main__":
    main()
