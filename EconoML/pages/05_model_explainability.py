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

from data_processing import load_and_preprocess_data, prepare_features_target
from explainability import explain_prediction_lime, explain_global_shap, explain_local_shap

st.set_page_config(
    page_title="Model Explainability",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Model Explainability")
st.markdown("### Understanding model decisions with LIME and SHAP")

@st.cache_data
def load_data():
    """Load and cache the dataset"""
    return load_and_preprocess_data()

def create_waterfall_chart(shap_values, feature_names, base_value, prediction):
    """Create waterfall chart for SHAP values"""
    
    # Sort by absolute SHAP values
    sorted_indices = np.argsort(np.abs(shap_values))[::-1]
    
    # Prepare data for waterfall
    features = [feature_names[i] for i in sorted_indices]
    values = [shap_values[i] for i in sorted_indices]
    
    # Create cumulative values for waterfall
    cumulative = [base_value]
    for val in values:
        cumulative.append(cumulative[-1] + val)
    
    # Colors
    colors = ['green' if val > 0 else 'red' for val in values]
    
    fig = go.Figure()
    
    # Base value
    fig.add_trace(go.Waterfall(
        name="SHAP Analysis",
        orientation="v",
        measure=["absolute"] + ["relative"] * len(values) + ["total"],
        x=["Base Value"] + features + ["Prediction"],
        textposition="outside",
        text=[f"{base_value:.3f}"] + [f"{val:+.3f}" for val in values] + [f"{prediction:.3f}"],
        y=[base_value] + values + [prediction - base_value - sum(values)],
        connector={"line": {"color": "rgb(63, 63, 63)"}},
    ))
    
    fig.update_layout(
        title="SHAP Waterfall Chart - Feature Contributions",
        xaxis_title="Features",
        yaxis_title="Prediction Value",
        height=500
    )
    
    return fig

def main():
    # Check if models are available
    if 'trained_models' not in st.session_state or not st.session_state.trained_models:
        st.warning("No trained models found. Please train some models first in the Model Training page.")
        return
    
    # Load data
    df = load_data()
    if df is None:
        st.error("Failed to load data.")
        return
    
    # Sidebar - Model Selection
    st.sidebar.header("Model Selection")
    
    available_models = list(st.session_state.trained_models.keys())
    selected_model_key = st.sidebar.selectbox(
        "Select Trained Model",
        available_models
    )
    
    if not selected_model_key:
        return
    
    model_info = st.session_state.trained_models[selected_model_key]
    model = model_info['model']
    feature_names = model_info['feature_names']
    target_name = model_info['target_name']
    
    # Analysis type selection
    analysis_type = st.sidebar.radio(
        "Analysis Type",
        ["Global Explainability", "Local Explainability", "Feature Analysis"]
    )
    
    # Display model information
    st.header("📊 Model Information")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Model", selected_model_key.split('_')[0])
    
    with col2:
        st.metric("Target", target_name)
    
    with col3:
        st.metric("R² Score", f"{model_info['metrics']['r2']:.4f}")
    
    # Prepare data for explainability
    try:
        # Get feature data
        numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
        feature_data = df[feature_names].dropna()
        
        if len(feature_data) < 10:
            st.error("Insufficient data for explainability analysis.")
            return
        
        # Sample data for SHAP (to avoid memory issues)
        sample_size = min(100, len(feature_data))
        sample_data = feature_data.sample(n=sample_size, random_state=42)
        
    except Exception as e:
        st.error(f"Error preparing data for explainability: {str(e)}")
        return
    
    if analysis_type == "Global Explainability":
        st.header("🌍 Global Model Explainability")
        st.markdown("Understanding overall model behavior across all predictions")
        
        # SHAP Global Analysis
        try:
            with st.spinner("Calculating SHAP values..."):
                shap_explanation = explain_global_shap(model, sample_data.values, feature_names)
            
            if shap_explanation:
                # Feature Importance Plot
                st.subheader("📈 Global Feature Importance")
                
                mean_shap = np.abs(shap_explanation['shap_values']).mean(axis=0)
                importance_df = pd.DataFrame({
                    'Feature': feature_names,
                    'Importance': mean_shap
                }).sort_values('Importance', ascending=False)
                
                fig_importance = px.bar(
                    importance_df,
                    x='Importance',
                    y='Feature',
                    orientation='h',
                    title='Global Feature Importance (Mean |SHAP|)',
                    labels={'Importance': 'Mean |SHAP Value|'}
                )
                fig_importance.update_layout(height=500)
                st.plotly_chart(fig_importance, use_container_width=True)
                
                # SHAP Summary Plot
                st.subheader("📊 SHAP Summary Plot")
                
                # Create summary plot data
                shap_df = pd.DataFrame(shap_explanation['shap_values'], columns=feature_names)
                feature_df = pd.DataFrame(sample_data.values, columns=feature_names)
                
                # Melt for plotting
                plot_data = []
                for i, feature in enumerate(feature_names):
                    for j in range(len(shap_df)):
                        plot_data.append({
                            'Feature': feature,
                            'SHAP_Value': shap_df.iloc[j, i],
                            'Feature_Value': feature_df.iloc[j, i]
                        })
                
                plot_df = pd.DataFrame(plot_data)
                
                # Create scatter plot
                fig_summary = px.scatter(
                    plot_df,
                    x='SHAP_Value',
                    y='Feature',
                    color='Feature_Value',
                    title='SHAP Summary Plot',
                    labels={
                        'SHAP_Value': 'SHAP Value (Impact on Model Output)',
                        'Feature_Value': 'Feature Value'
                    },
                    color_continuous_scale='RdYlBu'
                )
                fig_summary.update_layout(height=600)
                st.plotly_chart(fig_summary, use_container_width=True)
                
                # Feature Interaction
                st.subheader("🔗 Feature Interactions")
                
                if len(feature_names) > 1:
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        feature1 = st.selectbox(
                            "First Feature",
                            feature_names,
                            key="interaction_feat1"
                        )
                    
                    with col2:
                        feature2 = st.selectbox(
                            "Second Feature",
                            [f for f in feature_names if f != feature1],
                            key="interaction_feat2"
                        )
                    
                    if feature1 and feature2:
                        # Create interaction plot
                        feat1_idx = feature_names.index(feature1)
                        feat2_idx = feature_names.index(feature2)
                        
                        interaction_df = pd.DataFrame({
                            feature1: feature_df[feature1],
                            feature2: feature_df[feature2],
                            f'SHAP_{feature1}': shap_df[feature1],
                            f'SHAP_{feature2}': shap_df[feature2]
                        })
                        
                        fig_interaction = px.scatter(
                            interaction_df,
                            x=feature1,
                            y=feature2,
                            color=f'SHAP_{feature1}',
                            size=np.abs(interaction_df[f'SHAP_{feature2}']),
                            title=f'Feature Interaction: {feature1} vs {feature2}',
                            color_continuous_scale='RdYlBu'
                        )
                        st.plotly_chart(fig_interaction, use_container_width=True)
                
                # Global insights
                st.subheader("💡 Global Model Insights")
                
                # Top positive and negative features
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Features that increase predictions:**")
                    positive_features = importance_df[importance_df['Importance'] > 0].head(3)
                    for _, row in positive_features.iterrows():
                        st.write(f"• {row['Feature']}: {row['Importance']:.3f}")
                
                with col2:
                    st.write("**Features that decrease predictions:**")
                    # Note: We're using absolute importance, so we need to check actual SHAP values
                    mean_shap_signed = np.mean(shap_explanation['shap_values'], axis=0)
                    negative_features = pd.DataFrame({
                        'Feature': feature_names,
                        'Mean_SHAP': mean_shap_signed
                    })
                    negative_features = negative_features[negative_features['Mean_SHAP'] < 0].sort_values('Mean_SHAP').head(3)
                    
                    for _, row in negative_features.iterrows():
                        st.write(f"• {row['Feature']}: {row['Mean_SHAP']:.3f}")
            
        except Exception as e:
            st.error(f"Error in SHAP analysis: {str(e)}")
            st.info("SHAP analysis may not be available for this model type or dataset.")
    
    elif analysis_type == "Local Explainability":
        st.header("🎯 Local Prediction Explainability")
        st.markdown("Understanding individual predictions")
        
        # Sample selection
        st.subheader("📝 Select Sample for Analysis")
        
        sample_methods = ["Random Sample", "Custom Input", "Extreme Values"]
        sample_method = st.selectbox("Sample Selection Method", sample_methods)
        
        if sample_method == "Random Sample":
            sample_idx = st.number_input(
                "Sample Index",
                min_value=0,
                max_value=len(sample_data)-1,
                value=0
            )
            sample_input = sample_data.iloc[sample_idx].values.reshape(1, -1)
            
            st.write("**Selected Sample:**")
            sample_display = pd.DataFrame({
                'Feature': feature_names,
                'Value': sample_data.iloc[sample_idx].values
            })
            st.dataframe(sample_display)
        
        elif sample_method == "Custom Input":
            st.write("**Enter Custom Values:**")
            custom_values = {}
            
            cols = st.columns(min(3, len(feature_names)))
            for i, feature in enumerate(feature_names):
                col_idx = i % len(cols)
                with cols[col_idx]:
                    min_val = float(df[feature].min())
                    max_val = float(df[feature].max())
                    mean_val = float(df[feature].mean())
                    
                    custom_values[feature] = st.number_input(
                        f"{feature}",
                        min_value=min_val,
                        max_value=max_val,
                        value=mean_val,
                        key=f"custom_{feature}"
                    )
            
            sample_input = np.array([list(custom_values.values())]).reshape(1, -1)
        
        elif sample_method == "Extreme Values":
            extreme_type = st.radio(
                "Select extreme value type:",
                ["Highest Prediction", "Lowest Prediction", "Most Uncertain"]
            )
            
            # Calculate predictions for sample data
            predictions = model.predict(sample_data.values)
            
            if extreme_type == "Highest Prediction":
                extreme_idx = np.argmax(predictions)
            elif extreme_type == "Lowest Prediction":
                extreme_idx = np.argmin(predictions)
            else:  # Most uncertain - for ensemble models
                if hasattr(model, 'estimators_'):
                    # Calculate prediction variance for ensemble models
                    pred_std = np.std([est.predict(sample_data.values) for est in model.estimators_], axis=0)
                    extreme_idx = np.argmax(pred_std)
                else:
                    extreme_idx = np.random.randint(0, len(predictions))
            
            sample_input = sample_data.iloc[extreme_idx].values.reshape(1, -1)
            
            st.write("**Selected Extreme Sample:**")
            extreme_display = pd.DataFrame({
                'Feature': feature_names,
                'Value': sample_data.iloc[extreme_idx].values
            })
            st.dataframe(extreme_display)
        
        # Make prediction
        prediction = model.predict(sample_input)[0]
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Prediction", f"{prediction:.3f}")
        with col2:
            st.metric("Target", target_name)
        
        # LIME Explanation
        st.subheader("🔍 LIME Explanation")
        
        try:
            lime_explanation = explain_prediction_lime(
                model, sample_input, feature_names, sample_data.values
            )
            
            if lime_explanation:
                # Extract LIME results
                lime_list = lime_explanation.as_list()
                
                lime_df = pd.DataFrame(lime_list, columns=['Feature_Value', 'Contribution'])
                lime_df['Feature'] = lime_df['Feature_Value'].apply(lambda x: x.split(' ')[0] if ' ' in x else x)
                lime_df = lime_df.sort_values('Contribution', key=abs, ascending=False)
                
                # LIME bar chart
                colors = ['green' if x > 0 else 'red' for x in lime_df['Contribution']]
                
                fig_lime = go.Figure(go.Bar(
                    x=lime_df['Contribution'],
                    y=lime_df['Feature'],
                    orientation='h',
                    marker_color=colors,
                    text=[f"{x:.3f}" for x in lime_df['Contribution']],
                    textposition='auto'
                ))
                
                fig_lime.update_layout(
                    title="LIME Feature Contributions",
                    xaxis_title="Contribution to Prediction",
                    yaxis_title="Features",
                    height=400
                )
                
                st.plotly_chart(fig_lime, use_container_width=True)
        
        except Exception as e:
            st.warning(f"LIME explanation not available: {str(e)}")
        
        # SHAP Local Explanation
        st.subheader("📊 SHAP Local Explanation")
        
        try:
            local_shap = explain_local_shap(model, sample_input, sample_data.values[:50])  # Use subset for speed
            
            if local_shap and 'shap_values' in local_shap:
                shap_values = local_shap['shap_values'][0]  # First (and only) sample
                base_value = local_shap['base_value']
                
                # Waterfall chart
                fig_waterfall = create_waterfall_chart(
                    shap_values, feature_names, base_value, prediction
                )
                st.plotly_chart(fig_waterfall, use_container_width=True)
                
                # SHAP values table
                st.subheader("📋 SHAP Values Breakdown")
                
                shap_breakdown = pd.DataFrame({
                    'Feature': feature_names,
                    'Input_Value': sample_input[0],
                    'SHAP_Value': shap_values,
                    'Contribution': ['Positive' if x > 0 else 'Negative' if x < 0 else 'Neutral' for x in shap_values]
                }).sort_values('SHAP_Value', key=abs, ascending=False)
                
                st.dataframe(shap_breakdown)
                
                # Explanation text
                st.subheader("💭 Explanation Summary")
                
                top_positive = shap_breakdown[shap_breakdown['SHAP_Value'] > 0].head(2)
                top_negative = shap_breakdown[shap_breakdown['SHAP_Value'] < 0].head(2)
                
                explanation_text = f"**Prediction: {prediction:.3f} {target_name}**\n\n"
                explanation_text += f"**Base model prediction:** {base_value:.3f}\n\n"
                
                if not top_positive.empty:
                    explanation_text += "**Main factors increasing the prediction:**\n"
                    for _, row in top_positive.iterrows():
                        explanation_text += f"• {row['Feature']} = {row['Input_Value']:.3f} (SHAP: +{row['SHAP_Value']:.3f})\n"
                    explanation_text += "\n"
                
                if not top_negative.empty:
                    explanation_text += "**Main factors decreasing the prediction:**\n"
                    for _, row in top_negative.iterrows():
                        explanation_text += f"• {row['Feature']} = {row['Input_Value']:.3f} (SHAP: {row['SHAP_Value']:.3f})\n"
                
                st.markdown(explanation_text)
        
        except Exception as e:
            st.warning(f"SHAP local explanation not available: {str(e)}")
    
    elif analysis_type == "Feature Analysis":
        st.header("🔬 Feature Analysis")
        st.markdown("Deep dive into individual feature behavior")
        
        # Feature selection
        selected_feature = st.selectbox(
            "Select Feature for Analysis",
            feature_names
        )
        
        if selected_feature:
            feature_idx = feature_names.index(selected_feature)
            
            # Feature statistics
            st.subheader(f"📊 {selected_feature} Statistics")
            
            feature_data = df[selected_feature].dropna()
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Mean", f"{feature_data.mean():.3f}")
            
            with col2:
                st.metric("Std Dev", f"{feature_data.std():.3f}")
            
            with col3:
                st.metric("Min", f"{feature_data.min():.3f}")
            
            with col4:
                st.metric("Max", f"{feature_data.max():.3f}")
            
            # Feature distribution
            fig_dist = px.histogram(
                x=feature_data,
                nbins=30,
                title=f"Distribution of {selected_feature}",
                labels={'x': selected_feature, 'y': 'Count'}
            )
            st.plotly_chart(fig_dist, use_container_width=True)
            
            # Feature vs Target relationship
            st.subheader(f"📈 {selected_feature} vs {target_name}")
            
            # Get target data
            target_data = df[target_name.replace(' (%)', '')].dropna() if '(%)' in target_name else df[target_name].dropna()
            
            # Create scatter plot
            plot_df = pd.DataFrame({
                selected_feature: feature_data,
                target_name: target_data
            }).dropna()
            
            if not plot_df.empty:
                fig_scatter = px.scatter(
                    plot_df,
                    x=selected_feature,
                    y=target_name,
                    title=f"{selected_feature} vs {target_name}",
                    trendline="ols"
                )
                st.plotly_chart(fig_scatter, use_container_width=True)
                
                # Correlation
                correlation = plot_df[selected_feature].corr(plot_df[target_name])
                st.metric("Correlation with Target", f"{correlation:.3f}")
            
            # Feature importance over time (if date information is available)
            if 'Date' in df.columns or 'Year' in df.columns:
                st.subheader(f"📅 {selected_feature} Over Time")
                
                time_col = 'Date' if 'Date' in df.columns else 'Year'
                
                if time_col == 'Date':
                    df['Year'] = pd.to_datetime(df['Date']).dt.year
                    time_agg = df.groupby('Year')[selected_feature].mean()
                else:
                    time_agg = df.groupby(time_col)[selected_feature].mean()
                
                fig_time = px.line(
                    x=time_agg.index,
                    y=time_agg.values,
                    title=f"Average {selected_feature} Over Years",
                    labels={'x': 'Year', 'y': f'Average {selected_feature}'}
                )
                st.plotly_chart(fig_time, use_container_width=True)
            
            # Partial dependence (if SHAP is available)
            st.subheader(f"🎯 Partial Dependence: {selected_feature}")
            
            try:
                # Create range of values for partial dependence
                feature_range = np.linspace(
                    feature_data.quantile(0.05),
                    feature_data.quantile(0.95),
                    20
                )
                
                # Use median values for other features
                median_sample = sample_data.median().values
                
                predictions = []
                for val in feature_range:
                    sample_copy = median_sample.copy()
                    sample_copy[feature_idx] = val
                    pred = model.predict(sample_copy.reshape(1, -1))[0]
                    predictions.append(pred)
                
                fig_pd = px.line(
                    x=feature_range,
                    y=predictions,
                    title=f"Partial Dependence Plot: {selected_feature}",
                    labels={'x': selected_feature, 'y': f'Predicted {target_name}'}
                )
                fig_pd.add_scatter(
                    x=feature_data.sample(min(100, len(feature_data))),
                    y=[None] * min(100, len(feature_data)),
                    mode='markers',
                    marker=dict(color='red', size=3, opacity=0.5),
                    name='Data Distribution',
                    yaxis='y2'
                )
                
                fig_pd.update_layout(
                    yaxis2=dict(overlaying='y', side='right', showticklabels=False)
                )
                
                st.plotly_chart(fig_pd, use_container_width=True)
                
                st.info("""
                **Partial Dependence Plot Explanation:**
                - Shows how the model prediction changes as this feature varies
                - Other features are held at their median values
                - Red dots show the actual distribution of feature values in the dataset
                """)
            
            except Exception as e:
                st.warning(f"Could not create partial dependence plot: {str(e)}")

if __name__ == "__main__":
    main()
