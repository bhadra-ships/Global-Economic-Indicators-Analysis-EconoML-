import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os

# Add utils directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))

from data_processing import load_and_preprocess_data
from visualization import create_bubble_chart, create_regional_analysis

st.set_page_config(
    page_title="Economic Insights",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Economic Insights")
st.markdown("### Discover patterns and trends in global economic data")

@st.cache_data
def load_data():
    """Load and cache the dataset"""
    return load_and_preprocess_data()

def classify_countries(df):
    """Classify countries by economic development level"""
    # Simple classification based on average GDP growth and other indicators
    country_stats = df.groupby('Country').agg({
        'GDP Growth Rate (%)': 'mean',
        'Inflation Rate (%)': 'mean',
        'Unemployment Rate (%)': 'mean',
        'Interest Rate (%)': 'mean'
    }).reset_index()
    
    # Classification logic
    def classify_country(row):
        gdp_growth = row['GDP Growth Rate (%)']
        inflation = row['Inflation Rate (%)']
        unemployment = row['Unemployment Rate (%)']
        
        if gdp_growth >= 4 and inflation <= 6:
            return "Developing (High Growth)"
        elif gdp_growth >= 2 and gdp_growth < 4 and inflation <= 4:
            return "Developed (Stable)"
        elif inflation > 6 or unemployment > 8:
            return "Emerging (Volatile)"
        else:
            return "Developed (Moderate)"
    
    country_stats['Classification'] = country_stats.apply(classify_country, axis=1)
    return country_stats

def generate_insights(df, country_classification):
    """Generate automated insights"""
    insights = []
    
    # GDP Growth insights
    gdp_stats = df['GDP Growth Rate (%)'].describe()
    if gdp_stats['std'] > 3:
        insights.append({
            'category': 'Volatility',
            'insight': f"GDP growth shows high volatility with standard deviation of {gdp_stats['std']:.2f}%",
            'significance': 'high'
        })
    
    # Inflation insights
    inflation_stats = df['Inflation Rate (%)'].describe()
    high_inflation_countries = df[df['Inflation Rate (%)'] > 6]['Country'].nunique()
    if high_inflation_countries > 0:
        insights.append({
            'category': 'Inflation',
            'insight': f"{high_inflation_countries} countries experienced high inflation (>6%) during the analysis period",
            'significance': 'medium'
        })
    
    # Correlation insights
    gdp_inflation_corr = df['GDP Growth Rate (%)'].corr(df['Inflation Rate (%)'])
    if abs(gdp_inflation_corr) > 0.3:
        direction = "positive" if gdp_inflation_corr > 0 else "negative"
        insights.append({
            'category': 'Correlation',
            'insight': f"Strong {direction} correlation ({gdp_inflation_corr:.3f}) between GDP growth and inflation",
            'significance': 'high'
        })
    
    # Time trend insights
    if 'Year' in df.columns:
        yearly_gdp = df.groupby('Year')['GDP Growth Rate (%)'].mean()
        trend = np.polyfit(yearly_gdp.index, yearly_gdp.values, 1)[0]
        
        if abs(trend) > 0.1:
            direction = "increasing" if trend > 0 else "decreasing"
            insights.append({
                'category': 'Trends',
                'insight': f"Global GDP growth is {direction} over time at {trend:.3f}% per year",
                'significance': 'medium'
            })
    
    # Classification insights
    classification_counts = country_classification['Classification'].value_counts()
    dominant_class = classification_counts.index[0]
    insights.append({
        'category': 'Development',
        'insight': f"Most countries ({classification_counts.iloc[0]}) are classified as '{dominant_class}'",
        'significance': 'medium'
    })
    
    return insights

def create_economic_cycle_analysis(df):
    """Analyze economic cycles"""
    if 'Year' in df.columns:
        yearly_data = df.groupby('Year').agg({
            'GDP Growth Rate (%)': 'mean',
            'Inflation Rate (%)': 'mean',
            'Unemployment Rate (%)': 'mean',
            'Interest Rate (%)': 'mean'
        }).reset_index()
        
        return yearly_data
    return None

def main():
    # Load data
    df = load_data()
    
    if df is None:
        st.error("Failed to load data.")
        return
    
    # Add year column if not exists
    if 'Year' not in df.columns and 'Date' in df.columns:
        df['Year'] = pd.to_datetime(df['Date']).dt.year
    
    # Sidebar filters
    st.sidebar.header("Analysis Filters")
    
    # Country filter
    countries = sorted(df['Country'].unique())
    selected_countries = st.sidebar.multiselect(
        "Select Countries",
        countries,
        default=countries
    )
    
    # Year filter
    if 'Year' in df.columns:
        years = sorted(df['Year'].unique())
        year_range = st.sidebar.select_slider(
            "Year Range",
            options=years,
            value=(years[0], years[-1])
        )
        
        # Filter by year
        df = df[(df['Year'] >= year_range[0]) & (df['Year'] <= year_range[1])]
    
    # Filter by countries
    df = df[df['Country'].isin(selected_countries)]
    
    if df.empty:
        st.warning("No data available for the selected filters.")
        return
    
    # Country Classification
    country_classification = classify_countries(df)
    
    # Overview section
    st.header("🌍 Global Economic Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        avg_gdp = df['GDP Growth Rate (%)'].mean()
        st.metric("Average GDP Growth", f"{avg_gdp:.2f}%")
    
    with col2:
        avg_inflation = df['Inflation Rate (%)'].mean()
        st.metric("Average Inflation", f"{avg_inflation:.2f}%")
    
    with col3:
        gdp_volatility = df['GDP Growth Rate (%)'].std()
        st.metric("GDP Volatility (σ)", f"{gdp_volatility:.2f}%")
    
    with col4:
        countries_count = len(selected_countries)
        st.metric("Countries Analyzed", countries_count)
    
    # Economic Classification
    st.header("🏛️ Country Classification")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Classification distribution - FIXED
        classification_counts = country_classification['Classification'].value_counts().reset_index()
        classification_counts.columns = ['Classification', 'Count']
        
        fig_class = px.pie(
            classification_counts,
            names='Classification',
            values='Count',
            title='Country Classification Distribution'
        )
        st.plotly_chart(fig_class, use_container_width=True)
    
    with col2:
        # Classification table
        st.subheader("Country Details")
        classification_display = country_classification.sort_values('GDP Growth Rate (%)', ascending=False)
        st.dataframe(classification_display)
    
    # Economic Relationships
    st.header("🔗 Economic Relationships")
    
    # Correlation matrix
    numeric_cols = ['GDP Growth Rate (%)', 'Inflation Rate (%)', 'Unemployment Rate (%)', 'Interest Rate (%)']
    correlation_matrix = df[numeric_cols].corr()
    
    fig_corr = px.imshow(
        correlation_matrix,
        title='Economic Indicators Correlation Matrix',
        color_continuous_scale='RdBu',
        aspect='auto'
    )
    st.plotly_chart(fig_corr, use_container_width=True)
    
    # GDP vs Inflation Analysis
    st.subheader("📊 GDP Growth vs Inflation Analysis")
    
    # Create bubble chart
    fig_bubble = create_bubble_chart(df, country_classification)
    st.plotly_chart(fig_bubble, use_container_width=True)
    
    # Regional/Classification Analysis
    st.header("🌎 Regional Economic Analysis")
    
    # Analysis by classification
    class_analysis = df.merge(
        country_classification[['Country', 'Classification']], 
        on='Country', 
        how='left'
    )
    
    # Box plots by classification
    fig_box = make_subplots(
        rows=2, cols=2,
        subplot_titles=('GDP Growth Rate', 'Inflation Rate', 'Unemployment Rate', 'Interest Rate'),
        vertical_spacing=0.1
    )
    
    for i, indicator in enumerate(numeric_cols):
        row = i // 2 + 1
        col = i % 2 + 1
        
        for classification in class_analysis['Classification'].unique():
            if pd.notna(classification):
                data = class_analysis[class_analysis['Classification'] == classification][indicator]
                fig_box.add_trace(
                    go.Box(y=data, name=classification, showlegend=(i==0)),
                    row=row, col=col
                )
    
    fig_box.update_layout(height=600, title_text="Economic Indicators by Country Classification")
    st.plotly_chart(fig_box, use_container_width=True)
    
    # Time Series Analysis
    if 'Year' in df.columns:
        st.header("📈 Economic Trends Over Time")
        
        # Global trends
        yearly_trends = create_economic_cycle_analysis(df)
        
        if yearly_trends is not None:
            fig_trends = make_subplots(
                rows=2, cols=2,
                subplot_titles=numeric_cols,
                vertical_spacing=0.1
            )
            
            for i, indicator in enumerate(numeric_cols):
                row = i // 2 + 1
                col = i % 2 + 1
                
                fig_trends.add_trace(
                    go.Scatter(
                        x=yearly_trends['Year'],
                        y=yearly_trends[indicator],
                        mode='lines+markers',
                        name=indicator,
                        showlegend=False
                    ),
                    row=row, col=col
                )
            
            fig_trends.update_layout(height=500, title_text="Global Economic Trends Over Time")
            st.plotly_chart(fig_trends, use_container_width=True)
            
            # Economic cycles identification
            st.subheader("🔄 Economic Cycle Analysis")
            
            # Simple cycle detection based on GDP growth
            gdp_trend = yearly_trends['GDP Growth Rate (%)']
            
            # Detect peaks and troughs
            peaks = []
            troughs = []
            
            for i in range(1, len(gdp_trend)-1):
                if gdp_trend.iloc[i] > gdp_trend.iloc[i-1] and gdp_trend.iloc[i] > gdp_trend.iloc[i+1]:
                    peaks.append((yearly_trends.iloc[i]['Year'], gdp_trend.iloc[i]))
                elif gdp_trend.iloc[i] < gdp_trend.iloc[i-1] and gdp_trend.iloc[i] < gdp_trend.iloc[i+1]:
                    troughs.append((yearly_trends.iloc[i]['Year'], gdp_trend.iloc[i]))
            
            col1, col2 = st.columns(2)
            
            with col1:
                if peaks:
                    st.write("**Economic Peaks (High GDP Growth):**")
                    for year, value in peaks:
                        st.write(f"• {year}: {value:.2f}%")
            
            with col2:
                if troughs:
                    st.write("**Economic Troughs (Low GDP Growth):**")
                    for year, value in troughs:
                        st.write(f"• {year}: {value:.2f}%")
    
    # Country Comparison
    st.header("🌍 Country Performance Comparison")
    
    if len(selected_countries) > 1:
        # Performance ranking
        country_performance = df.groupby('Country').agg({
            'GDP Growth Rate (%)': ['mean', 'std'],
            'Inflation Rate (%)': ['mean', 'std'],
            'Unemployment Rate (%)': 'mean'
        }).round(3)
        
        country_performance.columns = [
            'Avg_GDP_Growth', 'GDP_Volatility', 
            'Avg_Inflation', 'Inflation_Volatility', 
            'Avg_Unemployment'
        ]
        
        # Calculate composite score (higher is better)
        country_performance['Performance_Score'] = (
            country_performance['Avg_GDP_Growth'] * 0.4 -
            country_performance['GDP_Volatility'] * 0.2 -
            np.abs(country_performance['Avg_Inflation'] - 2) * 0.2 -  # Target 2% inflation
            country_performance['Avg_Unemployment'] * 0.2
        )
        
        performance_ranking = country_performance.sort_values('Performance_Score', ascending=False)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🏆 Performance Ranking")
            ranking_display = performance_ranking[['Performance_Score', 'Avg_GDP_Growth', 'Avg_Inflation']].head(10)
            st.dataframe(ranking_display)
        
        with col2:
            # Performance score chart
            fig_performance = px.bar(
                x=performance_ranking.head(10).index,
                y=performance_ranking.head(10)['Performance_Score'],
                title='Country Performance Score',
                labels={'x': 'Country', 'y': 'Performance Score'}
            )
            fig_performance.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig_performance, use_container_width=True)
    
    # Automated Insights
    st.header("💡 Automated Economic Insights")
    
    insights = generate_insights(df, country_classification)
    
    # Group insights by significance
    high_insights = [i for i in insights if i['significance'] == 'high']
    medium_insights = [i for i in insights if i['significance'] == 'medium']
    
    if high_insights:
        st.subheader("🔴 High Priority Insights")
        for insight in high_insights:
            st.error(f"**{insight['category']}**: {insight['insight']}")
    
    if medium_insights:
        st.subheader("🟡 Notable Observations")
        for insight in medium_insights:
            st.warning(f"**{insight['category']}**: {insight['insight']}")
    
    # Economic Outlook
    st.header("🔮 Economic Outlook & Recommendations")
    
    # Generate recommendations based on current trends
    recommendations = []
    
    current_gdp = df['GDP Growth Rate (%)'].mean()
    current_inflation = df['Inflation Rate (%)'].mean()
    gdp_trend = np.polyfit(range(len(df)), df['GDP Growth Rate (%)'], 1)[0]
    
    if current_gdp < 1:
        recommendations.append("🔴 **Stimulative Policies Needed**: Low GDP growth suggests need for fiscal or monetary stimulus")
    elif current_gdp > 5:
        recommendations.append("🟡 **Monitor Overheating**: High GDP growth may require cooling measures")
    else:
        recommendations.append("🟢 **Stable Growth**: Current GDP growth appears sustainable")
    
    if current_inflation > 4:
        recommendations.append("🔴 **Inflation Control**: High inflation requires monetary tightening")
    elif current_inflation < 0:
        recommendations.append("🔴 **Deflation Risk**: Negative inflation may require stimulus")
    else:
        recommendations.append("🟢 **Price Stability**: Inflation within acceptable range")
    
    if gdp_trend < -0.1:
        recommendations.append("🟡 **Declining Trend**: GDP growth is trending downward over time")
    elif gdp_trend > 0.1:
        recommendations.append("🟢 **Positive Trend**: GDP growth is improving over time")
    
    for rec in recommendations:
        st.markdown(rec)
    
    # Detailed country insights
    st.header("📋 Country-Specific Insights")
    
    selected_country = st.selectbox(
        "Select country for detailed analysis",
        selected_countries
    )
    
    if selected_country:
        country_data = df[df['Country'] == selected_country]
        
        if not country_data.empty:
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric(
                    f"{selected_country} GDP Growth",
                    f"{country_data['GDP Growth Rate (%)'].mean():.2f}%",
                    f"{country_data['GDP Growth Rate (%)'].mean() - avg_gdp:.2f}% vs global"
                )
            
            with col2:
                st.metric(
                    f"{selected_country} Inflation",
                    f"{country_data['Inflation Rate (%)'].mean():.2f}%",
                    f"{country_data['Inflation Rate (%)'].mean() - avg_inflation:.2f}% vs global"
                )
            
            with col3:
                classification = country_classification[
                    country_classification['Country'] == selected_country
                ]['Classification'].iloc[0] if not country_classification.empty else "Unknown"
                st.metric("Classification", classification)
            
            # Country time series
            if 'Year' in country_data.columns and len(country_data) > 1:
                fig_country = px.line(
                    country_data.sort_values('Year'),
                    x='Year',
                    y=['GDP Growth Rate (%)', 'Inflation Rate (%)'],
                    title=f"{selected_country} Economic Indicators Over Time"
                )
                st.plotly_chart(fig_country, use_container_width=True)

if __name__ == "__main__":
    main()