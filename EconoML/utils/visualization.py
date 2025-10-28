import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

def create_correlation_heatmap(correlation_matrix):
    """
    Create an interactive correlation heatmap using Plotly
    
    Args:
        correlation_matrix (pd.DataFrame): Correlation matrix
        
    Returns:
        plotly.graph_objects.Figure: Interactive heatmap
    """
    fig = px.imshow(
        correlation_matrix,
        title="Economic Indicators Correlation Matrix",
        color_continuous_scale='RdBu',
        aspect='auto',
        zmin=-1,
        zmax=1
    )
    
    # Add correlation values as text
    fig.update_traces(
        text=correlation_matrix.round(3),
        texttemplate='%{text}',
        textfont_size=10
    )
    
    fig.update_layout(
        title_x=0.5,
        height=500,
        width=600
    )
    
    return fig

def create_time_series_plot(df, countries):
    """
    Create time series plot for GDP Growth and Inflation
    
    Args:
        df (pd.DataFrame): Dataset
        countries (list): List of countries to plot
        
    Returns:
        plotly.graph_objects.Figure: Time series plot
    """
    # Prepare data
    df_filtered = df[df['Country'].isin(countries)].copy()
    
    if 'Date' in df_filtered.columns:
        df_filtered['Date'] = pd.to_datetime(df_filtered['Date'])
        x_axis = 'Date'
    elif 'Year' in df_filtered.columns:
        x_axis = 'Year'
    else:
        # Create a simple index
        df_filtered = df_filtered.reset_index()
        x_axis = 'index'
    
    # Create subplot
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=('GDP Growth Rate (%)', 'Inflation Rate (%)'),
        vertical_spacing=0.1,
        shared_xaxes=True
    )
    
    colors = px.colors.qualitative.Set1
    
    for i, country in enumerate(countries):
        country_data = df_filtered[df_filtered['Country'] == country].sort_values(x_axis)
        color = colors[i % len(colors)]
        
        if not country_data.empty:
            # GDP Growth
            if 'GDP Growth Rate (%)' in country_data.columns:
                fig.add_trace(
                    go.Scatter(
                        x=country_data[x_axis],
                        y=country_data['GDP Growth Rate (%)'],
                        mode='lines+markers',
                        name=f'{country} (GDP)',
                        line=dict(color=color, width=2),
                        marker=dict(size=4),
                        showlegend=True
                    ),
                    row=1, col=1
                )
            
            # Inflation Rate
            if 'Inflation Rate (%)' in country_data.columns:
                fig.add_trace(
                    go.Scatter(
                        x=country_data[x_axis],
                        y=country_data['Inflation Rate (%)'],
                        mode='lines+markers',
                        name=f'{country} (Inflation)',
                        line=dict(color=color, width=2, dash='dash'),
                        marker=dict(size=4),
                        showlegend=True
                    ),
                    row=2, col=1
                )
    
    fig.update_layout(
        height=600,
        title_text="GDP Growth and Inflation Over Time",
        hovermode='x unified'
    )
    
    return fig

def create_scatter_plot(df, x_column, y_column):
    """
    Create scatter plot between two variables
    
    Args:
        df (pd.DataFrame): Dataset
        x_column (str): X-axis column
        y_column (str): Y-axis column
        
    Returns:
        plotly.graph_objects.Figure: Scatter plot
    """
    fig = px.scatter(
        df,
        x=x_column,
        y=y_column,
        color='Country',
        title=f'{y_column} vs {x_column}',
        hover_data=['Country', 'Year'] if 'Year' in df.columns else ['Country'],
        trendline='ols'  # Add trend line
    )
    
    fig.update_layout(
        height=500,
        title_x=0.5
    )
    
    return fig

def create_boxplot(df, column):
    """
    Create box plot for a specific column grouped by country
    
    Args:
        df (pd.DataFrame): Dataset
        column (str): Column to plot
        
    Returns:
        plotly.graph_objects.Figure: Box plot
    """
    fig = px.box(
        df,
        x='Country',
        y=column,
        title=f'Distribution of {column} by Country'
    )
    
    fig.update_layout(
        height=500,
        title_x=0.5,
        xaxis_tickangle=-45
    )
    
    return fig

def plot_feature_importance(importance_df, top_n=10):
    """
    Create feature importance bar plot
    
    Args:
        importance_df (pd.DataFrame): DataFrame with 'Feature' and 'Importance' columns
        top_n (int): Number of top features to display
        
    Returns:
        plotly.graph_objects.Figure: Feature importance plot
    """
    # Get top N features
    top_features = importance_df.head(top_n)
    
    fig = px.bar(
        top_features,
        x='Importance',
        y='Feature',
        orientation='h',
        title=f'Top {top_n} Feature Importance',
        labels={'Importance': 'Feature Importance', 'Feature': 'Features'}
    )
    
    fig.update_layout(
        height=400,
        title_x=0.5,
        yaxis={'categoryorder': 'total ascending'}
    )
    
    return fig

def plot_actual_vs_predicted(y_true, y_pred, model_name):
    """
    Create actual vs predicted values plot
    
    Args:
        y_true (np.array): True values
        y_pred (np.array): Predicted values
        model_name (str): Name of the model
        
    Returns:
        plotly.graph_objects.Figure: Actual vs predicted plot
    """
    # Calculate R² for the plot
    from sklearn.metrics import r2_score
    r2 = r2_score(y_true, y_pred)
    
    fig = go.Figure()
    
    # Add scatter plot
    fig.add_trace(go.Scatter(
        x=y_true,
        y=y_pred,
        mode='markers',
        name='Predictions',
        marker=dict(
            size=6,
            opacity=0.6,
            color='blue'
        ),
        text=[f'True: {t:.2f}, Pred: {p:.2f}' for t, p in zip(y_true, y_pred)],
        hovertemplate='%{text}<extra></extra>'
    ))
    
    # Add perfect prediction line
    min_val = min(min(y_true), min(y_pred))
    max_val = max(max(y_true), max(y_pred))
    
    fig.add_trace(go.Scatter(
        x=[min_val, max_val],
        y=[min_val, max_val],
        mode='lines',
        name='Perfect Prediction',
        line=dict(color='red', dash='dash', width=2)
    ))
    
    fig.update_layout(
        title=f'{model_name}: Actual vs Predicted (R² = {r2:.3f})',
        xaxis_title='Actual Values',
        yaxis_title='Predicted Values',
        height=500,
        title_x=0.5
    )
    
    return fig

def create_model_comparison_chart(comparison_df):
    """
    Create model comparison chart
    
    Args:
        comparison_df (pd.DataFrame): Model comparison dataframe
        
    Returns:
        plotly.graph_objects.Figure: Comparison chart
    """
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('R² Score', 'RMSE', 'MAE', 'Training Time'),
        vertical_spacing=0.15
    )
    
    # R² Score
    fig.add_trace(
        go.Bar(x=comparison_df['Model'], y=comparison_df['R²'], name='R²'),
        row=1, col=1
    )
    
    # RMSE
    fig.add_trace(
        go.Bar(x=comparison_df['Model'], y=comparison_df['RMSE'], name='RMSE'),
        row=1, col=2
    )
    
    # MAE
    fig.add_trace(
        go.Bar(x=comparison_df['Model'], y=comparison_df['MAE'], name='MAE'),
        row=2, col=1
    )
    
    # Training Time
    if 'Training_Time' in comparison_df.columns:
        fig.add_trace(
            go.Bar(x=comparison_df['Model'], y=comparison_df['Training_Time'], name='Time (s)'),
            row=2, col=2
        )
    
    fig.update_layout(
        height=600,
        title_text="Model Performance Comparison",
        showlegend=False
    )
    
    # Rotate x-axis labels
    fig.update_xaxes(tickangle=-45)
    
    return fig

def plot_feature_importance_comparison(importance_data):
    """
    Compare feature importance across multiple models
    
    Args:
        importance_data (list): List of dictionaries with model_name, features, and importance
        
    Returns:
        plotly.graph_objects.Figure: Feature importance comparison
    """
    # Prepare data for heatmap
    all_features = set()
    for data in importance_data:
        all_features.update(data['features'])
    
    all_features = list(all_features)
    models = [data['model_name'] for data in importance_data]
    
    # Create importance matrix
    importance_matrix = []
    for model_data in importance_data:
        row = []
        feature_dict = dict(zip(model_data['features'], model_data['importance']))
        for feature in all_features:
            row.append(feature_dict.get(feature, 0))
        importance_matrix.append(row)
    
    fig = px.imshow(
        importance_matrix,
        x=all_features,
        y=models,
        title='Feature Importance Comparison Across Models',
        color_continuous_scale='Viridis'
    )
    
    fig.update_layout(
        height=500,
        title_x=0.5,
        xaxis_tickangle=-45
    )
    
    return fig

def create_bubble_chart(df, country_classification):
    """
    Create bubble chart for economic analysis
    
    Args:
        df (pd.DataFrame): Economic data
        country_classification (pd.DataFrame): Country classification data
        
    Returns:
        plotly.graph_objects.Figure: Bubble chart
    """
    # Merge with classification
    if country_classification is not None:
        plot_df = df.merge(
            country_classification[['Country', 'Classification']], 
            on='Country', 
            how='left'
        )
    else:
        plot_df = df.copy()
        plot_df['Classification'] = 'Unknown'
    
    # Aggregate by country for bubble chart
    country_agg = plot_df.groupby('Country').agg({
        'GDP Growth Rate (%)': 'mean',
        'Inflation Rate (%)': 'mean',
        'Unemployment Rate (%)': 'mean',
        'Classification': 'first'
    }).reset_index()
    
    fig = px.scatter(
        country_agg,
        x='Inflation Rate (%)',
        y='GDP Growth Rate (%)',
        size='Unemployment Rate (%)',
        color='Classification',
        hover_name='Country',
        title='Economic Indicators Relationship (Bubble Size = Unemployment Rate)',
        size_max=20
    )
    
    fig.update_layout(
        height=500,
        title_x=0.5
    )
    
    return fig

def create_regional_analysis(df, region_column='Classification'):
    """
    Create regional economic analysis visualization
    
    Args:
        df (pd.DataFrame): Dataset
        region_column (str): Column to group by regions
        
    Returns:
        plotly.graph_objects.Figure: Regional analysis plot
    """
    if region_column not in df.columns:
        return None
    
    # Calculate regional averages
    regional_stats = df.groupby(region_column).agg({
        'GDP Growth Rate (%)': ['mean', 'std'],
        'Inflation Rate (%)': ['mean', 'std'],
        'Unemployment Rate (%)': 'mean'
    }).round(3)
    
    # Flatten column names
    regional_stats.columns = [f'{col[0]}_{col[1]}' if col[1] else col[0] for col in regional_stats.columns]
    regional_stats = regional_stats.reset_index()
    
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=('GDP Growth', 'Inflation Rate', 'Unemployment'),
        specs=[[{'secondary_y': True}, {'secondary_y': True}, {'secondary_y': False}]]
    )
    
    # GDP Growth with error bars
    fig.add_trace(
        go.Bar(
            x=regional_stats[region_column],
            y=regional_stats['GDP Growth Rate (%)_mean'],
            error_y=dict(type='data', array=regional_stats['GDP Growth Rate (%)_std']),
            name='GDP Growth',
            marker_color='blue'
        ),
        row=1, col=1
    )
    
    # Inflation with error bars
    fig.add_trace(
        go.Bar(
            x=regional_stats[region_column],
            y=regional_stats['Inflation Rate (%)_mean'],
            error_y=dict(type='data', array=regional_stats['Inflation Rate (%)_std']),
            name='Inflation',
            marker_color='red'
        ),
        row=1, col=2
    )
    
    # Unemployment
    fig.add_trace(
        go.Bar(
            x=regional_stats[region_column],
            y=regional_stats['Unemployment Rate (%)_mean'],
            name='Unemployment',
            marker_color='green'
        ),
        row=1, col=3
    )
    
    fig.update_layout(
        height=500,
        title_text="Regional Economic Analysis",
        showlegend=False
    )
    
    return fig

def create_economic_dashboard(df):
    """
    Create a comprehensive economic dashboard
    
    Args:
        df (pd.DataFrame): Economic dataset
        
    Returns:
        plotly.graph_objects.Figure: Dashboard figure
    """
    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=(
            'GDP Growth Over Time', 'Inflation Over Time',
            'GDP vs Inflation', 'Country Performance',
            'Economic Volatility', 'Correlation Network'
        ),
        specs=[
            [{'type': 'scatter'}, {'type': 'scatter'}],
            [{'type': 'scatter'}, {'type': 'bar'}],
            [{'type': 'bar'}, {'type': 'scatter'}]
        ],
        vertical_spacing=0.1
    )
    
    # Time series data preparation
    if 'Year' in df.columns:
        yearly_data = df.groupby('Year').agg({
            'GDP Growth Rate (%)': 'mean',
            'Inflation Rate (%)': 'mean'
        }).reset_index()
        
        # GDP Growth over time
        fig.add_trace(
            go.Scatter(
                x=yearly_data['Year'],
                y=yearly_data['GDP Growth Rate (%)'],
                mode='lines+markers',
                name='GDP Growth'
            ),
            row=1, col=1
        )
        
        # Inflation over time
        fig.add_trace(
            go.Scatter(
                x=yearly_data['Year'],
                y=yearly_data['Inflation Rate (%)'],
                mode='lines+markers',
                name='Inflation'
            ),
            row=1, col=2
        )
    
    # GDP vs Inflation scatter
    fig.add_trace(
        go.Scatter(
            x=df['Inflation Rate (%)'],
            y=df['GDP Growth Rate (%)'],
            mode='markers',
            name='GDP vs Inflation',
            marker=dict(opacity=0.6)
        ),
        row=2, col=1
    )
    
    # Country performance
    country_perf = df.groupby('Country')['GDP Growth Rate (%)'].mean().sort_values(ascending=False).head(10)
    fig.add_trace(
        go.Bar(
            x=country_perf.index,
            y=country_perf.values,
            name='Top Countries'
        ),
        row=2, col=2
    )
    
    # Economic volatility (standard deviation)
    country_vol = df.groupby('Country')['GDP Growth Rate (%)'].std().sort_values(ascending=False).head(10)
    fig.add_trace(
        go.Bar(
            x=country_vol.index,
            y=country_vol.values,
            name='Volatility'
        ),
        row=3, col=1
    )
    
    fig.update_layout(
        height=900,
        title_text="Economic Indicators Dashboard",
        showlegend=False
    )
    
    return fig

def create_prediction_intervals_plot(y_true, y_pred, confidence_intervals=None):
    """
    Create prediction intervals plot
    
    Args:
        y_true (np.array): True values
        y_pred (np.array): Predicted values
        confidence_intervals (dict): Optional confidence intervals
        
    Returns:
        plotly.graph_objects.Figure: Prediction intervals plot
    """
    fig = go.Figure()
    
    x_range = range(len(y_true))
    
    # Add confidence intervals if provided
    if confidence_intervals:
        fig.add_trace(go.Scatter(
            x=list(x_range) + list(x_range)[::-1],
            y=list(confidence_intervals['upper']) + list(confidence_intervals['lower'])[::-1],
            fill='toself',
            fillcolor='rgba(0,100,80,0.2)',
            line=dict(color='rgba(255,255,255,0)'),
            name='95% Confidence Interval'
        ))
    
    # Add true values
    fig.add_trace(go.Scatter(
        x=x_range,
        y=y_true,
        mode='lines+markers',
        name='Actual',
        line=dict(color='blue', width=2)
    ))
    
    # Add predictions
    fig.add_trace(go.Scatter(
        x=x_range,
        y=y_pred,
        mode='lines+markers',
        name='Predicted',
        line=dict(color='red', width=2)
    ))
    
    fig.update_layout(
        title='Predictions with Confidence Intervals',
        xaxis_title='Sample Index',
        yaxis_title='Value',
        height=500
    )
    
    return fig
