import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime, timedelta
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# Add utils directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))

from data_processing import load_and_preprocess_data

# Import forecasting libraries with error handling
try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.stattools import adfuller
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    ARIMA_AVAILABLE = True
except ImportError:
    ARIMA_AVAILABLE = False

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False

st.set_page_config(
    page_title="Time Series Forecasting",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Time Series Forecasting")
st.markdown("### Forecast future economic indicators using ARIMA and Prophet models")

@st.cache_data
def load_data():
    """Load and cache the dataset"""
    return load_and_preprocess_data()

def check_stationarity(timeseries):
    """
    Perform Augmented Dickey-Fuller test to check stationarity
    
    Args:
        timeseries: Time series data
        
    Returns:
        dict: Test results
    """
    try:
        result = adfuller(timeseries.dropna(), autolag='AIC')
        
        return {
            'test_statistic': result[0],
            'p_value': result[1],
            'critical_values': result[4],
            'is_stationary': result[1] < 0.05
        }
    except Exception as e:
        return {'error': str(e)}

def plot_time_series(df, indicator, title="Time Series"):
    """
    Plot time series data
    
    Args:
        df: DataFrame with Date and indicator columns
        indicator: Column name of indicator to plot
        title: Plot title
        
    Returns:
        plotly.graph_objects.Figure: Time series plot
    """
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=df['Date'],
        y=df[indicator],
        mode='lines+markers',
        name='Historical Data',
        line=dict(color='blue', width=2),
        marker=dict(size=4)
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title='Date',
        yaxis_title=indicator,
        height=400,
        hovermode='x unified'
    )
    
    return fig

def plot_forecast(historical_df, forecast_df, indicator, model_name="Forecast"):
    """
    Plot historical data with forecast
    
    Args:
        historical_df: Historical data
        forecast_df: Forecast data with predictions and confidence intervals
        indicator: Column name
        model_name: Name of forecasting model
        
    Returns:
        plotly.graph_objects.Figure: Forecast plot
    """
    fig = go.Figure()
    
    # Historical data
    fig.add_trace(go.Scatter(
        x=historical_df['Date'],
        y=historical_df[indicator],
        mode='lines+markers',
        name='Historical Data',
        line=dict(color='blue', width=2),
        marker=dict(size=4)
    ))
    
    # Forecast
    fig.add_trace(go.Scatter(
        x=forecast_df['Date'],
        y=forecast_df['Forecast'],
        mode='lines+markers',
        name=f'{model_name} Forecast',
        line=dict(color='red', width=2, dash='dash'),
        marker=dict(size=4)
    ))
    
    # Confidence intervals
    if 'Lower Bound' in forecast_df.columns and 'Upper Bound' in forecast_df.columns:
        fig.add_trace(go.Scatter(
            x=forecast_df['Date'],
            y=forecast_df['Upper Bound'],
            mode='lines',
            name='Upper Bound',
            line=dict(width=0),
            showlegend=False
        ))
        
        fig.add_trace(go.Scatter(
            x=forecast_df['Date'],
            y=forecast_df['Lower Bound'],
            mode='lines',
            name='Confidence Interval',
            line=dict(width=0),
            fillcolor='rgba(255, 0, 0, 0.2)',
            fill='tonexty',
            showlegend=True
        ))
    
    fig.update_layout(
        title=f'{indicator} - Historical Data and {model_name} Forecast',
        xaxis_title='Date',
        yaxis_title=indicator,
        height=500,
        hovermode='x unified'
    )
    
    return fig

def main():
    # Check if forecasting libraries are available
    if not ARIMA_AVAILABLE and not PROPHET_AVAILABLE:
        st.error("Forecasting libraries not available. Please ensure statsmodels and prophet are installed.")
        return
    
    # Load data
    df = load_data()
    
    if df is None:
        st.error("Failed to load data. Please check the dataset.")
        return
    
    # Ensure Date column is datetime
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
    else:
        st.error("Date column not found in dataset.")
        return
    
    st.sidebar.header("Forecasting Configuration")
    
    # Country selection
    available_countries = sorted(df['Country'].unique())
    selected_country = st.sidebar.selectbox(
        "Select Country",
        available_countries
    )
    
    # Indicator selection
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    selected_indicator = st.sidebar.selectbox(
        "Select Economic Indicator",
        numeric_cols,
        index=numeric_cols.index('GDP Growth Rate (%)') if 'GDP Growth Rate (%)' in numeric_cols else 0
    )
    
    # Model selection
    st.sidebar.subheader("Model Selection")
    available_models = []
    if ARIMA_AVAILABLE:
        available_models.append("ARIMA")
    if PROPHET_AVAILABLE:
        available_models.append("Prophet")
    
    selected_model = st.sidebar.radio(
        "Select Forecasting Model",
        available_models
    )
    
    # Forecast parameters
    st.sidebar.subheader("Forecast Parameters")
    forecast_periods = st.sidebar.slider(
        "Forecast Periods (months)",
        min_value=1,
        max_value=24,
        value=12
    )
    
    # Filter data for selected country
    country_df = df[df['Country'] == selected_country].copy()
    country_df = country_df.sort_values('Date')
    
    # Data Analysis
    st.header("📊 Data Analysis")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Observations", len(country_df))
    
    with col2:
        st.metric("Date Range", f"{country_df['Date'].min().strftime('%Y-%m')} to {country_df['Date'].max().strftime('%Y-%m')}")
    
    with col3:
        st.metric("Selected Indicator", selected_indicator)
    
    # Plot historical data
    st.subheader("Historical Data")
    fig_historical = plot_time_series(
        country_df, 
        selected_indicator, 
        f"{selected_indicator} - {selected_country}"
    )
    st.plotly_chart(fig_historical, use_container_width=True)
    
    # Descriptive statistics
    with st.expander("View Descriptive Statistics"):
        stats_df = country_df[selected_indicator].describe().to_frame()
        stats_df.columns = [selected_indicator]
        st.dataframe(stats_df)
    
    # Stationarity test (for ARIMA)
    if selected_model == "ARIMA" and ARIMA_AVAILABLE:
        st.subheader("Stationarity Test (Augmented Dickey-Fuller)")
        
        stationarity_result = check_stationarity(country_df[selected_indicator])
        
        if 'error' not in stationarity_result:
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Test Statistic", f"{stationarity_result['test_statistic']:.4f}")
                st.metric("P-value", f"{stationarity_result['p_value']:.4f}")
            
            with col2:
                if stationarity_result['is_stationary']:
                    st.success("✓ Data is stationary (p < 0.05)")
                else:
                    st.warning("⚠ Data may not be stationary. Consider differencing.")
                
                st.write("**Critical Values:**")
                for key, value in stationarity_result['critical_values'].items():
                    st.write(f"- {key}: {value:.4f}")
    
    # Model Training and Forecasting
    st.header("🔮 Model Training & Forecasting")
    
    if selected_model == "ARIMA":
        st.subheader("ARIMA Model Configuration")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            p_value = st.number_input("AR Order (p)", min_value=0, max_value=5, value=1)
        
        with col2:
            d_value = st.number_input("Differencing (d)", min_value=0, max_value=2, value=1)
        
        with col3:
            q_value = st.number_input("MA Order (q)", min_value=0, max_value=5, value=1)
        
        st.info(f"ARIMA({p_value}, {d_value}, {q_value}) model")
        
        if st.button("Train ARIMA Model and Forecast", type="primary"):
            with st.spinner("Training ARIMA model..."):
                try:
                    # Prepare data
                    ts_data = country_df[selected_indicator].dropna()
                    
                    # Train ARIMA model
                    model = ARIMA(ts_data, order=(p_value, d_value, q_value))
                    fitted_model = model.fit()
                    
                    # Display model summary
                    st.subheader("Model Summary")
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("AIC", f"{fitted_model.aic:.2f}")
                    
                    with col2:
                        st.metric("BIC", f"{fitted_model.bic:.2f}")
                    
                    with col3:
                        st.metric("Log Likelihood", f"{fitted_model.llf:.2f}")
                    
                    with st.expander("View Detailed Model Summary"):
                        st.text(str(fitted_model.summary()))
                    
                    # Make forecast
                    forecast_result = fitted_model.forecast(steps=forecast_periods)
                    forecast_index = pd.date_range(
                        start=country_df['Date'].max() + timedelta(days=30),
                        periods=forecast_periods,
                        freq='MS'
                    )
                    
                    # Get confidence intervals
                    forecast_ci = fitted_model.get_forecast(steps=forecast_periods).conf_int()
                    
                    # Create forecast dataframe
                    forecast_df = pd.DataFrame({
                        'Date': forecast_index,
                        'Forecast': forecast_result.values,
                        'Lower Bound': forecast_ci.iloc[:, 0].values,
                        'Upper Bound': forecast_ci.iloc[:, 1].values
                    })
                    
                    # Store in session state
                    st.session_state.forecast_results = forecast_df
                    st.session_state.forecast_model = 'ARIMA'
                    
                    # Plot forecast
                    st.subheader("Forecast Results")
                    fig_forecast = plot_forecast(
                        country_df, 
                        forecast_df, 
                        selected_indicator, 
                        "ARIMA"
                    )
                    st.plotly_chart(fig_forecast, use_container_width=True)
                    
                    # Display forecast table
                    st.subheader("Forecast Values")
                    display_df = forecast_df.copy()
                    display_df['Date'] = display_df['Date'].dt.strftime('%Y-%m')
                    st.dataframe(
                        display_df.style.format({
                            'Forecast': '{:.2f}',
                            'Lower Bound': '{:.2f}',
                            'Upper Bound': '{:.2f}'
                        }),
                        use_container_width=True
                    )
                    
                    st.success("✓ ARIMA model trained and forecast completed successfully!")
                
                except Exception as e:
                    st.error(f"Error training ARIMA model: {str(e)}")
                    import traceback
                    with st.expander("View Error Details"):
                        st.code(traceback.format_exc())
    
    elif selected_model == "Prophet":
        st.subheader("Prophet Model Configuration")
        
        col1, col2 = st.columns(2)
        
        with col1:
            seasonality_mode = st.selectbox(
                "Seasonality Mode",
                ['additive', 'multiplicative'],
                help="Additive: seasonal variations are constant. Multiplicative: seasonal variations change proportionally"
            )
        
        with col2:
            changepoint_prior = st.slider(
                "Changepoint Prior Scale",
                min_value=0.001,
                max_value=0.5,
                value=0.05,
                step=0.001,
                help="Flexibility of trend changepoints. Higher values = more flexible"
            )
        
        if st.button("Train Prophet Model and Forecast", type="primary"):
            with st.spinner("Training Prophet model..."):
                try:
                    # Prepare data for Prophet (requires 'ds' and 'y' columns)
                    prophet_df = country_df[['Date', selected_indicator]].copy()
                    prophet_df.columns = ['ds', 'y']
                    prophet_df = prophet_df.dropna()
                    
                    # Train Prophet model
                    model = Prophet(
                        seasonality_mode=seasonality_mode,
                        changepoint_prior_scale=changepoint_prior,
                        yearly_seasonality=True,
                        weekly_seasonality=False,
                        daily_seasonality=False
                    )
                    model.fit(prophet_df)
                    
                    # Make future dataframe
                    future = model.make_future_dataframe(periods=forecast_periods, freq='MS')
                    
                    # Predict
                    forecast = model.predict(future)
                    
                    # Extract forecast for future periods only
                    forecast_future = forecast.tail(forecast_periods)
                    
                    # Create forecast dataframe
                    forecast_df = pd.DataFrame({
                        'Date': forecast_future['ds'],
                        'Forecast': forecast_future['yhat'],
                        'Lower Bound': forecast_future['yhat_lower'],
                        'Upper Bound': forecast_future['yhat_upper']
                    })
                    
                    # Store in session state
                    st.session_state.forecast_results = forecast_df
                    st.session_state.forecast_model = 'Prophet'
                    
                    # Plot forecast
                    st.subheader("Forecast Results")
                    fig_forecast = plot_forecast(
                        country_df, 
                        forecast_df, 
                        selected_indicator, 
                        "Prophet"
                    )
                    st.plotly_chart(fig_forecast, use_container_width=True)
                    
                    # Plot components
                    st.subheader("Forecast Components")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # Trend component
                        fig_trend = go.Figure()
                        fig_trend.add_trace(go.Scatter(
                            x=forecast['ds'],
                            y=forecast['trend'],
                            mode='lines',
                            name='Trend',
                            line=dict(color='green', width=2)
                        ))
                        fig_trend.update_layout(
                            title='Trend Component',
                            xaxis_title='Date',
                            yaxis_title='Trend',
                            height=300
                        )
                        st.plotly_chart(fig_trend, use_container_width=True)
                    
                    with col2:
                        # Yearly seasonality
                        if 'yearly' in forecast.columns:
                            fig_yearly = go.Figure()
                            fig_yearly.add_trace(go.Scatter(
                                x=forecast['ds'],
                                y=forecast['yearly'],
                                mode='lines',
                                name='Yearly Seasonality',
                                line=dict(color='orange', width=2)
                            ))
                            fig_yearly.update_layout(
                                title='Yearly Seasonality',
                                xaxis_title='Date',
                                yaxis_title='Seasonality',
                                height=300
                            )
                            st.plotly_chart(fig_yearly, use_container_width=True)
                    
                    # Display forecast table
                    st.subheader("Forecast Values")
                    display_df = forecast_df.copy()
                    display_df['Date'] = display_df['Date'].dt.strftime('%Y-%m')
                    st.dataframe(
                        display_df.style.format({
                            'Forecast': '{:.2f}',
                            'Lower Bound': '{:.2f}',
                            'Upper Bound': '{:.2f}'
                        }),
                        use_container_width=True
                    )
                    
                    st.success("✓ Prophet model trained and forecast completed successfully!")
                
                except Exception as e:
                    st.error(f"Error training Prophet model: {str(e)}")
                    import traceback
                    with st.expander("View Error Details"):
                        st.code(traceback.format_exc())

if __name__ == "__main__":
    main()
