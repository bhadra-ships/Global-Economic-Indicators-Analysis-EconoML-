import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# Add utils directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))

from data_processing import load_and_preprocess_data

st.set_page_config(
    page_title="Comparative Analysis",
    page_icon="🌐",
    layout="wide"
)

st.title("🌐 Multi-Country Comparative Analysis")
st.markdown("### Compare economic indicators across multiple countries with synchronized visualizations")

@st.cache_data
def load_data():
    """Load and cache the dataset"""
    return load_and_preprocess_data()

def create_comparison_line_chart(df, countries, indicator):
    """
    Create multi-line chart comparing countries
    
    Args:
        df: DataFrame
        countries: List of countries
        indicator: Column name to compare
        
    Returns:
        plotly.graph_objects.Figure: Line chart
    """
    fig = go.Figure()
    
    colors = px.colors.qualitative.Set1
    
    for idx, country in enumerate(countries):
        country_data = df[df['Country'] == country].sort_values('Date')
        
        fig.add_trace(go.Scatter(
            x=country_data['Date'],
            y=country_data[indicator],
            mode='lines+markers',
            name=country,
            line=dict(color=colors[idx % len(colors)], width=2),
            marker=dict(size=4)
        ))
    
    fig.update_layout(
        title=f'{indicator} - Multi-Country Comparison',
        xaxis_title='Date',
        yaxis_title=indicator,
        height=500,
        hovermode='x unified',
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    
    return fig

def create_box_plot_comparison(df, countries, indicator):
    """
    Create box plot comparing distributions across countries
    
    Args:
        df: DataFrame
        countries: List of countries
        indicator: Column name to compare
        
    Returns:
        plotly.graph_objects.Figure: Box plot
    """
    filtered_df = df[df['Country'].isin(countries)]
    
    fig = px.box(
        filtered_df,
        x='Country',
        y=indicator,
        color='Country',
        title=f'{indicator} Distribution by Country',
        points='outliers'
    )
    
    fig.update_layout(
        height=400,
        showlegend=False
    )
    
    return fig

def create_correlation_heatmap(df, countries, indicators):
    """
    Create correlation heatmap for selected indicators across countries
    
    Args:
        df: DataFrame
        countries: List of countries
        indicators: List of indicators
        
    Returns:
        plotly.graph_objects.Figure: Heatmap
    """
    # Filter data
    filtered_df = df[df['Country'].isin(countries)][indicators + ['Country']]
    
    # Calculate average correlation across all countries
    correlations = []
    for country in countries:
        country_data = filtered_df[filtered_df['Country'] == country][indicators]
        corr = country_data.corr()
        correlations.append(corr)
    
    # Average correlation matrix
    avg_corr = pd.concat(correlations).groupby(level=0).mean()
    
    fig = go.Figure(data=go.Heatmap(
        z=avg_corr.values,
        x=avg_corr.columns,
        y=avg_corr.index,
        colorscale='RdBu',
        zmid=0,
        text=avg_corr.round(3).values,
        texttemplate='%{text}',
        textfont={"size": 10},
        colorbar=dict(title="Correlation")
    ))
    
    fig.update_layout(
        title=f'Average Correlation Matrix Across Selected Countries',
        height=500,
        width=600
    )
    
    return fig

def create_scatter_matrix(df, countries, indicators):
    """
    Create scatter matrix for indicators
    
    Args:
        df: DataFrame
        countries: List of countries
        indicators: List of indicators (max 4 for readability)
        
    Returns:
        plotly.graph_objects.Figure: Scatter matrix
    """
    filtered_df = df[df['Country'].isin(countries)][indicators + ['Country']]
    
    fig = px.scatter_matrix(
        filtered_df,
        dimensions=indicators[:4],  # Limit to 4 for readability
        color='Country',
        title=f'Scatter Matrix - Multi-Country Comparison',
        height=700
    )
    
    fig.update_traces(diagonal_visible=False)
    
    return fig

def create_comparison_bar_chart(stats_df, metric):
    """
    Create bar chart comparing statistics across countries
    
    Args:
        stats_df: DataFrame with statistics
        metric: Metric name
        
    Returns:
        plotly.graph_objects.Figure: Bar chart
    """
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=stats_df['Country'],
        y=stats_df[metric],
        text=stats_df[metric].round(2),
        textposition='auto',
        marker_color='lightblue'
    ))
    
    fig.update_layout(
        title=f'{metric} by Country',
        xaxis_title='Country',
        yaxis_title=metric,
        height=400
    )
    
    return fig

def main():
    # Load data
    df = load_data()
    
    if df is None:
        st.error("Failed to load data. Please check the dataset.")
        return
    
    # Ensure Date column is datetime
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
    
    st.sidebar.header("Comparison Configuration")
    
    # Country selection
    available_countries = sorted(df['Country'].unique())
    selected_countries = st.sidebar.multiselect(
        "Select Countries to Compare",
        available_countries,
        default=available_countries[:min(5, len(available_countries))]  # Default to first 5
    )
    
    if len(selected_countries) < 2:
        st.warning("Please select at least 2 countries for comparison.")
        return
    
    # Indicator selection
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    selected_indicators = st.sidebar.multiselect(
        "Select Indicators to Compare",
        numeric_cols,
        default=numeric_cols[:min(3, len(numeric_cols))]  # Default to first 3
    )
    
    if not selected_indicators:
        st.warning("Please select at least one indicator for comparison.")
        return
    
    # Date range filter
    st.sidebar.subheader("Date Range Filter")
    date_min = df['Date'].min()
    date_max = df['Date'].max()
    
    date_range = st.sidebar.date_input(
        "Select Date Range",
        value=(date_min, date_max),
        min_value=date_min,
        max_value=date_max
    )
    
    # Filter data by date range
    if len(date_range) == 2:
        mask = (df['Date'] >= pd.Timestamp(date_range[0])) & (df['Date'] <= pd.Timestamp(date_range[1]))
        df = df[mask]
    
    # Filter data for selected countries
    comparison_df = df[df['Country'].isin(selected_countries)].copy()
    
    # Overview Statistics
    st.header("📊 Overview Statistics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Countries Selected", len(selected_countries))
    
    with col2:
        st.metric("Indicators Selected", len(selected_indicators))
    
    with col3:
        st.metric("Total Observations", len(comparison_df))
    
    with col4:
        st.metric("Date Range", f"{comparison_df['Date'].min().strftime('%Y-%m')} to {comparison_df['Date'].max().strftime('%Y-%m')}")
    
    # Comparative Statistics
    st.header("📈 Comparative Statistics")
    
    for indicator in selected_indicators:
        st.subheader(f"{indicator}")
        
        # Calculate statistics for each country
        stats_data = []
        for country in selected_countries:
            country_data = comparison_df[comparison_df['Country'] == country][indicator]
            
            stats_data.append({
                'Country': country,
                'Mean': country_data.mean(),
                'Median': country_data.median(),
                'Std Dev': country_data.std(),
                'Min': country_data.min(),
                'Max': country_data.max(),
                'Latest': country_data.iloc[-1] if len(country_data) > 0 else np.nan
            })
        
        stats_df = pd.DataFrame(stats_data)
        
        # Display statistics table
        col1, col2 = st.columns([2, 3])
        
        with col1:
            st.dataframe(
                stats_df.style.format({
                    'Mean': '{:.2f}',
                    'Median': '{:.2f}',
                    'Std Dev': '{:.2f}',
                    'Min': '{:.2f}',
                    'Max': '{:.2f}',
                    'Latest': '{:.2f}'
                }).background_gradient(subset=['Mean'], cmap='YlGn'),
                use_container_width=True
            )
        
        with col2:
            # Bar chart comparison of means
            fig_bar = create_comparison_bar_chart(stats_df, 'Mean')
            st.plotly_chart(fig_bar, use_container_width=True)
        
        st.markdown("---")
    
    # Time Series Comparisons
    st.header("📉 Time Series Comparison")
    
    # Create tabs for each indicator
    if len(selected_indicators) <= 5:
        tabs = st.tabs(selected_indicators)
        
        for idx, indicator in enumerate(selected_indicators):
            with tabs[idx]:
                # Line chart
                fig_line = create_comparison_line_chart(comparison_df, selected_countries, indicator)
                st.plotly_chart(fig_line, use_container_width=True)
                
                # Box plot
                col1, col2 = st.columns(2)
                
                with col1:
                    fig_box = create_box_plot_comparison(comparison_df, selected_countries, indicator)
                    st.plotly_chart(fig_box, use_container_width=True)
                
                with col2:
                    # Year-over-year comparison
                    comparison_df['Year'] = comparison_df['Date'].dt.year
                    yearly_avg = comparison_df.groupby(['Country', 'Year'])[indicator].mean().reset_index()
                    
                    fig_yearly = px.bar(
                        yearly_avg,
                        x='Year',
                        y=indicator,
                        color='Country',
                        barmode='group',
                        title=f'Average {indicator} by Year'
                    )
                    fig_yearly.update_layout(height=400)
                    st.plotly_chart(fig_yearly, use_container_width=True)
    else:
        # For many indicators, use dropdown selection
        selected_plot_indicator = st.selectbox("Select Indicator to Plot", selected_indicators)
        
        fig_line = create_comparison_line_chart(comparison_df, selected_countries, selected_plot_indicator)
        st.plotly_chart(fig_line, use_container_width=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig_box = create_box_plot_comparison(comparison_df, selected_countries, selected_plot_indicator)
            st.plotly_chart(fig_box, use_container_width=True)
        
        with col2:
            comparison_df['Year'] = comparison_df['Date'].dt.year
            yearly_avg = comparison_df.groupby(['Country', 'Year'])[selected_plot_indicator].mean().reset_index()
            
            fig_yearly = px.bar(
                yearly_avg,
                x='Year',
                y=selected_plot_indicator,
                color='Country',
                barmode='group',
                title=f'Average {selected_plot_indicator} by Year'
            )
            fig_yearly.update_layout(height=400)
            st.plotly_chart(fig_yearly, use_container_width=True)
    
    # Correlation Analysis
    if len(selected_indicators) >= 2:
        st.header("🔗 Correlation Analysis")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            # Correlation heatmap
            fig_corr = create_correlation_heatmap(comparison_df, selected_countries, selected_indicators)
            st.plotly_chart(fig_corr, use_container_width=True)
        
        with col2:
            # Country-specific correlation
            st.subheader("Country-Specific Correlations")
            
            selected_corr_country = st.selectbox(
                "Select Country for Detailed Correlation",
                selected_countries
            )
            
            country_corr_data = comparison_df[comparison_df['Country'] == selected_corr_country][selected_indicators]
            corr_matrix = country_corr_data.corr()
            
            fig_country_corr = go.Figure(data=go.Heatmap(
                z=corr_matrix.values,
                x=corr_matrix.columns,
                y=corr_matrix.index,
                colorscale='RdBu',
                zmid=0,
                text=corr_matrix.round(3).values,
                texttemplate='%{text}',
                textfont={"size": 10}
            ))
            
            fig_country_corr.update_layout(
                title=f'Correlation Matrix - {selected_corr_country}',
                height=400
            )
            
            st.plotly_chart(fig_country_corr, use_container_width=True)
    
    # Scatter Matrix
    if len(selected_indicators) >= 2 and len(selected_indicators) <= 6:
        st.header("🔍 Scatter Plot Matrix")
        
        fig_scatter = create_scatter_matrix(comparison_df, selected_countries, selected_indicators)
        st.plotly_chart(fig_scatter, use_container_width=True)
    
    # Advanced Comparisons
    st.header("🎯 Advanced Comparisons")
    
    comparison_type = st.selectbox(
        "Select Comparison Type",
        ["Growth Rate Comparison", "Volatility Analysis", "Trend Analysis"]
    )
    
    if comparison_type == "Growth Rate Comparison":
        st.subheader("Period-over-Period Growth Rates")
        
        selected_growth_indicator = st.selectbox(
            "Select Indicator for Growth Analysis",
            selected_indicators,
            key="growth_indicator"
        )
        
        # Calculate growth rates
        growth_data = []
        for country in selected_countries:
            country_data = comparison_df[comparison_df['Country'] == country].sort_values('Date')
            if len(country_data) > 1:
                values = country_data[selected_growth_indicator].values
                growth_rate = ((values[-1] - values[0]) / abs(values[0])) * 100 if values[0] != 0 else 0
                
                growth_data.append({
                    'Country': country,
                    'Initial Value': values[0],
                    'Final Value': values[-1],
                    'Total Growth (%)': growth_rate
                })
        
        growth_df = pd.DataFrame(growth_data)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.dataframe(
                growth_df.style.format({
                    'Initial Value': '{:.2f}',
                    'Final Value': '{:.2f}',
                    'Total Growth (%)': '{:.2f}'
                }).background_gradient(subset=['Total Growth (%)'], cmap='RdYlGn'),
                use_container_width=True
            )
        
        with col2:
            fig_growth = go.Figure()
            fig_growth.add_trace(go.Bar(
                x=growth_df['Country'],
                y=growth_df['Total Growth (%)'],
                text=growth_df['Total Growth (%)'].round(2),
                textposition='auto',
                marker_color=growth_df['Total Growth (%)'].apply(
                    lambda x: 'green' if x > 0 else 'red'
                )
            ))
            fig_growth.update_layout(
                title=f'Total Growth Rate - {selected_growth_indicator}',
                xaxis_title='Country',
                yaxis_title='Growth Rate (%)',
                height=400
            )
            st.plotly_chart(fig_growth, use_container_width=True)
    
    elif comparison_type == "Volatility Analysis":
        st.subheader("Indicator Volatility (Standard Deviation)")
        
        selected_vol_indicator = st.selectbox(
            "Select Indicator for Volatility Analysis",
            selected_indicators,
            key="vol_indicator"
        )
        
        volatility_data = []
        for country in selected_countries:
            country_data = comparison_df[comparison_df['Country'] == country][selected_vol_indicator]
            
            volatility_data.append({
                'Country': country,
                'Mean': country_data.mean(),
                'Std Dev': country_data.std(),
                'Coefficient of Variation': (country_data.std() / abs(country_data.mean())) * 100 if country_data.mean() != 0 else 0
            })
        
        vol_df = pd.DataFrame(volatility_data)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.dataframe(
                vol_df.style.format({
                    'Mean': '{:.2f}',
                    'Std Dev': '{:.2f}',
                    'Coefficient of Variation': '{:.2f}'
                }).background_gradient(subset=['Std Dev'], cmap='YlOrRd'),
                use_container_width=True
            )
        
        with col2:
            fig_vol = go.Figure()
            fig_vol.add_trace(go.Bar(
                x=vol_df['Country'],
                y=vol_df['Std Dev'],
                text=vol_df['Std Dev'].round(2),
                textposition='auto',
                marker_color='orange'
            ))
            fig_vol.update_layout(
                title=f'Volatility (Std Dev) - {selected_vol_indicator}',
                xaxis_title='Country',
                yaxis_title='Standard Deviation',
                height=400
            )
            st.plotly_chart(fig_vol, use_container_width=True)
    
    elif comparison_type == "Trend Analysis":
        st.subheader("Linear Trend Analysis")
        
        selected_trend_indicator = st.selectbox(
            "Select Indicator for Trend Analysis",
            selected_indicators,
            key="trend_indicator"
        )
        
        fig_trend = go.Figure()
        
        colors = px.colors.qualitative.Set1
        
        for idx, country in enumerate(selected_countries):
            country_data = comparison_df[comparison_df['Country'] == country].sort_values('Date')
            
            # Calculate trend line
            x_numeric = np.arange(len(country_data))
            y_values = country_data[selected_trend_indicator].values
            
            # Fit linear regression
            coefficients = np.polyfit(x_numeric, y_values, 1)
            trend_line = np.polyval(coefficients, x_numeric)
            
            # Plot actual data
            fig_trend.add_trace(go.Scatter(
                x=country_data['Date'],
                y=y_values,
                mode='markers',
                name=f'{country} (Actual)',
                marker=dict(color=colors[idx % len(colors)], size=4)
            ))
            
            # Plot trend line
            fig_trend.add_trace(go.Scatter(
                x=country_data['Date'],
                y=trend_line,
                mode='lines',
                name=f'{country} (Trend)',
                line=dict(color=colors[idx % len(colors)], width=2, dash='dash')
            ))
        
        fig_trend.update_layout(
            title=f'Trend Analysis - {selected_trend_indicator}',
            xaxis_title='Date',
            yaxis_title=selected_trend_indicator,
            height=500,
            hovermode='x unified'
        )
        
        st.plotly_chart(fig_trend, use_container_width=True)

if __name__ == "__main__":
    main()
