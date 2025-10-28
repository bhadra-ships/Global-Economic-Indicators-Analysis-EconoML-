import streamlit as st
import pandas as pd
import numpy as np
import sys
import os

# Add utils directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))

from data_processing import load_and_preprocess_data
from explainability import explain_prediction_lime
from data_export import export_to_csv, export_to_excel, export_to_json

st.set_page_config(
    page_title="Make Predictions",
    page_icon="🔮",
    layout="wide"
)

st.title("🔮 Make Predictions")
st.markdown("### Use trained models to predict GDP growth or inflation rates")

def get_feature_ranges(df, features):
    """Get min/max ranges for features"""
    ranges = {}
    for feature in features:
        if feature in df.columns:
            ranges[feature] = {
                'min': float(df[feature].min()),
                'max': float(df[feature].max()),
                'mean': float(df[feature].mean()),
                'std': float(df[feature].std())
            }
    return ranges

def create_input_widgets(features, feature_ranges):
    """Create input widgets for features"""
    inputs = {}
    
    for feature in features:
        if feature in feature_ranges:
            range_info = feature_ranges[feature]
            
            # Create columns for better layout
            col1, col2 = st.columns([3, 1])
            
            with col1:
                # Use slider for input
                value = st.slider(
                    f"{feature}",
                    min_value=range_info['min'],
                    max_value=range_info['max'],
                    value=range_info['mean'],
                    step=(range_info['max'] - range_info['min']) / 100,
                    key=f"slider_{feature}"
                )
                inputs[feature] = value
            
            with col2:
                # Show statistics
                st.write(f"**Range:** {range_info['min']:.2f} - {range_info['max']:.2f}")
                st.write(f"**Mean:** {range_info['mean']:.2f}")
        else:
            # Fallback to number input
            inputs[feature] = st.number_input(
                f"{feature}",
                value=0.0,
                key=f"input_{feature}"
            )
    
    return inputs

def make_prediction(model_info, inputs):
    """Make prediction using trained model"""
    try:
        model = model_info['model']
        scaler = model_info.get('scaler')
        feature_names = model_info['feature_names']
        
        # Prepare input data
        input_data = np.array([[inputs[feature] for feature in feature_names]])
        
        # Scale if scaler is available
        if scaler is not None:
            input_data = scaler.transform(input_data)
        
        # Make prediction
        prediction = model.predict(input_data)[0]
        
        # Get prediction confidence interval if possible
        confidence_interval = None
        if hasattr(model, 'predict') and hasattr(model, 'estimators_'):
            # For ensemble methods, calculate prediction interval
            try:
                predictions = []
                for estimator in model.estimators_:
                    pred = estimator.predict(input_data)[0]
                    predictions.append(pred)
                
                predictions = np.array(predictions)
                confidence_interval = {
                    'lower': np.percentile(predictions, 5),
                    'upper': np.percentile(predictions, 95),
                    'std': np.std(predictions)
                }
            except:
                confidence_interval = None
        
        return prediction, confidence_interval
    
    except Exception as e:
        st.error(f"Error making prediction: {str(e)}")
        return None, None

def main():
    # Check if models are available
    if 'trained_models' not in st.session_state or not st.session_state.trained_models:
        st.warning("No trained models found. Please train some models first in the Model Training page.")
        return
    
    # Load data for feature ranges
    df = load_and_preprocess_data()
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
        st.warning("Please select a model.")
        return
    
    model_info = st.session_state.trained_models[selected_model_key]
    
    # Display model information
    st.header("📊 Model Information")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Model", selected_model_key.split('_')[0])
    
    with col2:
        st.metric("Target", model_info['target_name'])
    
    with col3:
        st.metric("R² Score", f"{model_info['metrics']['r2']:.4f}")
    
    with col4:
        st.metric("RMSE", f"{model_info['metrics']['rmse']:.4f}")
    
    # Feature Input Section
    st.header("📝 Input Features")
    
    feature_names = model_info['feature_names']
    feature_ranges = get_feature_ranges(df, feature_names)
    
    # Create input form
    with st.form("prediction_form"):
        st.subheader("Enter Economic Indicators")
        
        # Create input widgets
        inputs = create_input_widgets(feature_names, feature_ranges)
        
        # Prediction settings
        st.subheader("Prediction Settings")
        
        col1, col2 = st.columns(2)
        
        with col1:
            show_explanation = st.checkbox("Show LIME Explanation", value=True)
        
        with col2:
            country_context = st.text_input("Country (for context)", value="Global")
        
        # Submit button
        submitted = st.form_submit_button("Make Prediction", type="primary")
    
    # Prediction logic and download buttons OUTSIDE the form
    if submitted:
        # Make prediction
        prediction, confidence_interval = make_prediction(model_info, inputs)
        
        if prediction is not None:
            # Display prediction results
            st.header("🎯 Prediction Results")
            
            # Main prediction
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric(
                    f"Predicted {model_info['target_name']}", 
                    f"{prediction:.2f}%"
                )
            
            if confidence_interval:
                with col2:
                    st.metric(
                        "95% Confidence Interval",
                        f"{confidence_interval['lower']:.2f}% - {confidence_interval['upper']:.2f}%"
                    )
                
                with col3:
                    st.metric(
                        "Prediction Uncertainty",
                        f"±{confidence_interval['std']:.2f}%"
                    )
            
            # Interpretation
            st.subheader("📈 Interpretation")
            
            target_name = model_info['target_name']
            if "GDP" in target_name:
                if prediction > 3:
                    interpretation = "🟢 **Strong Economic Growth** - The economy is expected to grow robustly."
                elif prediction > 1:
                    interpretation = "🟡 **Moderate Economic Growth** - The economy shows steady growth."
                elif prediction > -1:
                    interpretation = "🟠 **Slow Economic Growth** - The economy is growing slowly."
                else:
                    interpretation = "🔴 **Economic Contraction** - The economy is expected to contract."
            elif "Inflation" in target_name:
                if prediction > 4:
                    interpretation = "🔴 **High Inflation** - Inflation is above typical central bank targets."
                elif prediction > 2:
                    interpretation = "🟡 **Moderate Inflation** - Inflation is within normal ranges."
                elif prediction > 0:
                    interpretation = "🟢 **Low Inflation** - Inflation is low and stable."
                else:
                    interpretation = "🔵 **Deflation** - Prices are expected to decrease."
            else:
                interpretation = f"Predicted value: {prediction:.2f}%"
            
            st.markdown(interpretation)
            
            # Show input summary
            st.subheader("📊 Input Summary")
            
            input_df = pd.DataFrame({
                'Feature': list(inputs.keys()),
                'Value': [f"{v:.2f}" for v in inputs.values()]
            })
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.dataframe(input_df)
            
            with col2:
                # Compare to historical averages
                st.write("**Comparison to Historical Data:**")
                for feature, value in inputs.items():
                    if feature in feature_ranges:
                        mean_val = feature_ranges[feature]['mean']
                        diff = value - mean_val
                        diff_pct = (diff / mean_val) * 100 if mean_val != 0 else 0
                        
                        if abs(diff_pct) < 5:
                            status = "≈ Average"
                        elif diff_pct > 0:
                            status = f"+{diff_pct:.1f}% above average"
                        else:
                            status = f"{diff_pct:.1f}% below average"
                        
                        st.write(f"• {feature}: {status}")
            
            # Export Prediction Results - MOVED OUTSIDE FORM
            st.subheader("💾 Export Prediction Results")
            
            # Create export DataFrame
            export_data = {
                'Country/Context': [country_context],
                'Model': [selected_model_key.split('_')[0]],
                'Target': [model_info['target_name']],
                'Prediction': [prediction]
            }
            
            if confidence_interval:
                export_data['Lower Bound (95%)'] = [confidence_interval['lower']]
                export_data['Upper Bound (95%)'] = [confidence_interval['upper']]
                export_data['Std Dev'] = [confidence_interval['std']]
            
            # Add all input features
            for feature, value in inputs.items():
                export_data[feature] = [value]
            
            export_df = pd.DataFrame(export_data)
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                csv_data, csv_filename = export_to_csv(export_df, f"prediction_{country_context}_{model_info['target_name'].replace(' ', '_')}.csv")
                st.download_button(
                    label="📥 Download CSV",
                    data=csv_data,
                    file_name=csv_filename,
                    mime="text/csv"
                )
            
            with col2:
                excel_data, excel_filename = export_to_excel(export_df, f"prediction_{country_context}_{model_info['target_name'].replace(' ', '_')}.xlsx")
                st.download_button(
                    label="📊 Download Excel",
                    data=excel_data,
                    file_name=excel_filename,
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )
            
            with col3:
                json_data, json_filename = export_to_json(export_df, f"prediction_{country_context}_{model_info['target_name'].replace(' ', '_')}.json")
                st.download_button(
                    label="📋 Download JSON",
                    data=json_data,
                    file_name=json_filename,
                    mime="application/json"
                )
            
            # LIME Explanation
            if show_explanation:
                st.header("🔍 Model Explanation (LIME)")
                
                try:
                    # Prepare data for LIME
                    input_array = np.array([list(inputs.values())])
                    feature_names_list = list(inputs.keys())
                    
                    # Get LIME explanation
                    explanation = explain_prediction_lime(
                        model_info['model'],
                        input_array,
                        feature_names_list,
                        df[feature_names_list].values if all(f in df.columns for f in feature_names_list) else None
                    )
                    
                    if explanation:
                        # Display explanation
                        st.subheader("Feature Contributions")
                        
                        # Extract feature importances from LIME
                        exp_list = explanation.as_list()
                        
                        explanation_df = pd.DataFrame(exp_list, columns=['Feature_Value', 'Contribution'])
                        explanation_df['Feature'] = explanation_df['Feature_Value'].apply(lambda x: x.split(' ')[0])
                        explanation_df['Abs_Contribution'] = explanation_df['Contribution'].abs()
                        explanation_df = explanation_df.sort_values('Abs_Contribution', ascending=True)
                        
                        # Create horizontal bar chart
                        import plotly.graph_objects as go
                        
                        colors = ['red' if x < 0 else 'green' for x in explanation_df['Contribution']]
                        
                        fig = go.Figure(go.Bar(
                            x=explanation_df['Contribution'],
                            y=explanation_df['Feature'],
                            orientation='h',
                            marker_color=colors,
                            text=[f"{x:.3f}" for x in explanation_df['Contribution']],
                            textposition='auto'
                        ))
                        
                        fig.update_layout(
                            title="Feature Contributions to Prediction",
                            xaxis_title="Contribution to Prediction",
                            yaxis_title="Features",
                            height=400
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Explanation text
                        st.subheader("🔎 What This Means")
                        st.write("""
                        - **Green bars**: Features that increase the predicted value
                        - **Red bars**: Features that decrease the predicted value
                        - **Longer bars**: More influential features
                        
                        This explanation shows how each input feature contributes to the final prediction.
                        """)
                    
                except Exception as e:
                    st.warning(f"Could not generate LIME explanation: {str(e)}")
            
            # Save prediction to session state for reports
            if 'predictions_history' not in st.session_state:
                st.session_state.predictions_history = []
            
            prediction_record = {
                'timestamp': pd.Timestamp.now(),
                'model': selected_model_key,
                'inputs': inputs.copy(),
                'prediction': prediction,
                'confidence_interval': confidence_interval,
                'country_context': country_context
            }
            
            st.session_state.predictions_history.append(prediction_record)
            
            st.success("Prediction saved to history for report generation!")
    
    # Prediction History
    if 'predictions_history' in st.session_state and st.session_state.predictions_history:
        st.header("📊 Prediction History")
        
        history_df = []
        for record in st.session_state.predictions_history[-10:]:  # Show last 10
            row = {
                'Timestamp': record['timestamp'].strftime("%Y-%m-%d %H:%M:%S"),
                'Model': record['model'],
                'Prediction': f"{record['prediction']:.2f}%",
                'Country': record['country_context']
            }
            history_df.append(row)
        
        if history_df:
            st.dataframe(pd.DataFrame(history_df))
            
            if st.button("Clear Prediction History"):
                st.session_state.predictions_history = []
                st.success("Prediction history cleared!")
                st.experimental_rerun()

if __name__ == "__main__":
    main()