import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import sys
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px
from sklearn.model_selection import train_test_split

# Add utils directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))

from data_processing import load_and_preprocess_data, prepare_features_target
from models_utils import (
    get_all_classification_models, 
    train_model, 
    categorize_gdp_growth,
    get_category_label,
    evaluate_classification_model,
    compare_classification_models,
    get_feature_importance
)

st.set_page_config(
    page_title="Classification Models",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 GDP Growth Classification Models")
st.markdown("### Train classification models to predict GDP growth categories (Low/Medium/High)")

@st.cache_data
def load_data():
    """Load and cache the dataset"""
    return load_and_preprocess_data()

def plot_confusion_matrix(conf_matrix, class_names):
    """
    Create an interactive confusion matrix heatmap
    
    Args:
        conf_matrix: Confusion matrix array
        class_names: List of class names
        
    Returns:
        plotly.graph_objects.Figure: Confusion matrix heatmap
    """
    fig = go.Figure(data=go.Heatmap(
        z=conf_matrix,
        x=class_names,
        y=class_names,
        text=conf_matrix,
        texttemplate='%{text}',
        textfont={"size": 16},
        colorscale='Blues',
        showscale=True
    ))
    
    fig.update_layout(
        title='Confusion Matrix',
        xaxis_title='Predicted',
        yaxis_title='Actual',
        height=400,
        width=500
    )
    
    return fig

def plot_class_distribution(y, title="Class Distribution"):
    """
    Plot distribution of classes
    
    Args:
        y: Target variable
        title: Plot title
        
    Returns:
        plotly.graph_objects.Figure: Bar chart
    """
    unique, counts = np.unique(y, return_counts=True)
    class_labels = [get_category_label(int(c)) for c in unique]
    
    fig = go.Figure(data=[
        go.Bar(x=class_labels, y=counts, text=counts, textposition='auto')
    ])
    
    fig.update_layout(
        title=title,
        xaxis_title='GDP Growth Category',
        yaxis_title='Count',
        height=400
    )
    
    return fig

def main():
    # Load data
    df = load_data()
    
    if df is None:
        st.error("Failed to load data. Please check the dataset.")
        return
    
    st.sidebar.header("Classification Configuration")
    
    # Categorization thresholds
    st.sidebar.subheader("GDP Growth Categories")
    low_threshold = st.sidebar.number_input(
        "Low/Medium Threshold (%)",
        value=0.0,
        step=0.5,
        help="GDP growth below this value is categorized as 'Low'"
    )
    high_threshold = st.sidebar.number_input(
        "Medium/High Threshold (%)",
        value=5.0,
        step=0.5,
        help="GDP growth above this value is categorized as 'High'"
    )
    
    st.sidebar.markdown(f"""
    **Categories:**
    - 🔴 Low: < {low_threshold}%
    - 🟡 Medium: {low_threshold}% to {high_threshold}%
    - 🟢 High: > {high_threshold}%
    """)
    
    # Model selection
    st.sidebar.subheader("Model Selection")
    available_models = get_all_classification_models()
    
    selected_models = st.sidebar.multiselect(
        "Select Classifiers to Train",
        list(available_models.keys()),
        default=list(available_models.keys())[:5]  # Select first 5 by default
    )
    
    # Training parameters
    st.sidebar.subheader("Training Parameters")
    test_size = st.sidebar.slider("Test Size", 0.1, 0.4, 0.2, 0.05)
    random_state = st.sidebar.number_input("Random State", value=42, min_value=0)
    
    # Feature selection
    st.sidebar.subheader("Feature Selection")
    numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Remove GDP Growth Rate from features (it's our target)
    if 'GDP Growth Rate (%)' in numeric_features:
        numeric_features.remove('GDP Growth Rate (%)')
    
    selected_features = st.sidebar.multiselect(
        "Select Features",
        numeric_features,
        default=numeric_features
    )
    
    # Main content
    if not selected_models:
        st.warning("Please select at least one model to train.")
        return
    
    if not selected_features:
        st.warning("Please select at least one feature.")
        return
    
    # Data preparation
    st.header("📊 Data Preparation")
    
    try:
        # Check if GDP Growth Rate exists
        if 'GDP Growth Rate (%)' not in df.columns:
            st.error("GDP Growth Rate (%) column not found in dataset.")
            return
        
        # Categorize GDP Growth
        gdp_values = df['GDP Growth Rate (%)'].values
        y_categorical = categorize_gdp_growth(gdp_values, low_threshold, high_threshold)
        
        # Prepare features
        X, _, feature_names, scaler = prepare_features_target(
            df, selected_features, 'GDP Growth Rate (%)'
        )
        
        # Display data info
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Samples", len(X))
        
        with col2:
            st.metric("Features", len(selected_features))
        
        with col3:
            st.metric("Classes", len(np.unique(y_categorical)))
        
        with col4:
            st.metric("Training Size", f"{int((1-test_size) * 100)}%")
        
        # Display class distribution
        st.subheader("Class Distribution")
        col1, col2 = st.columns(2)
        
        with col1:
            # Count each category
            unique, counts = np.unique(y_categorical, return_counts=True)
            class_df = pd.DataFrame({
                'Category': [get_category_label(int(c)) for c in unique],
                'Count': counts,
                'Percentage': (counts / len(y_categorical) * 100).round(2)
            })
            st.dataframe(class_df, use_container_width=True)
        
        with col2:
            fig_dist = plot_class_distribution(y_categorical, "Overall Class Distribution")
            st.plotly_chart(fig_dist, use_container_width=True)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_categorical, test_size=test_size, random_state=random_state, stratify=y_categorical
        )
        
        st.success(f"✓ Data prepared: {len(X_train)} training samples, {len(X_test)} test samples")
        
        # Training section
        st.header("🤖 Model Training")
        
        if st.button("Train Selected Models", type="primary"):
            trained_models = {}
            results = []
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for idx, model_name in enumerate(selected_models):
                status_text.text(f"Training {model_name}...")
                
                try:
                    # Get model
                    model = available_models[model_name]
                    
                    # Train model
                    trained_model, training_time = train_model(model, X_train, y_train)
                    
                    # Evaluate model
                    metrics = evaluate_classification_model(trained_model, X_test, y_test)
                    
                    # Store trained model
                    trained_models[model_name] = trained_model
                    
                    # Collect results
                    results.append({
                        'Model': model_name,
                        'Accuracy': metrics['accuracy'],
                        'Precision': metrics['precision'],
                        'Recall': metrics['recall'],
                        'F1 Score': metrics['f1_score'],
                        'Training Time (s)': training_time
                    })
                    
                except Exception as e:
                    st.error(f"Error training {model_name}: {str(e)}")
                
                progress_bar.progress((idx + 1) / len(selected_models))
            
            status_text.text("Training complete!")
            
            # Store in session state
            st.session_state.classification_trained_models = trained_models
            st.session_state.classification_results = results
            st.session_state.classification_feature_names = feature_names
            st.session_state.classification_scaler = scaler
            st.session_state.classification_test_data = (X_test, y_test)
            st.session_state.classification_thresholds = (low_threshold, high_threshold)
            
            st.success("✓ All models trained successfully!")
        
        # Display results
        if 'classification_results' in st.session_state and st.session_state.classification_results:
            st.header("📈 Training Results")
            
            results_df = pd.DataFrame(st.session_state.classification_results)
            results_df = results_df.sort_values('Accuracy', ascending=False)
            
            # Display metrics table
            st.subheader("Model Performance Comparison")
            st.dataframe(
                results_df.style.format({
                    'Accuracy': '{:.4f}',
                    'Precision': '{:.4f}',
                    'Recall': '{:.4f}',
                    'F1 Score': '{:.4f}',
                    'Training Time (s)': '{:.3f}'
                }).background_gradient(subset=['Accuracy', 'F1 Score'], cmap='Greens'),
                use_container_width=True
            )
            
            # Performance visualization
            st.subheader("Model Performance Visualization")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Accuracy comparison
                fig_acc = go.Figure(data=[
                    go.Bar(
                        x=results_df['Model'],
                        y=results_df['Accuracy'],
                        text=results_df['Accuracy'].round(4),
                        textposition='auto',
                        marker_color='lightblue'
                    )
                ])
                fig_acc.update_layout(
                    title='Model Accuracy Comparison',
                    xaxis_title='Model',
                    yaxis_title='Accuracy',
                    height=400
                )
                st.plotly_chart(fig_acc, use_container_width=True)
            
            with col2:
                # F1 Score comparison
                fig_f1 = go.Figure(data=[
                    go.Bar(
                        x=results_df['Model'],
                        y=results_df['F1 Score'],
                        text=results_df['F1 Score'].round(4),
                        textposition='auto',
                        marker_color='lightgreen'
                    )
                ])
                fig_f1.update_layout(
                    title='Model F1 Score Comparison',
                    xaxis_title='Model',
                    yaxis_title='F1 Score',
                    height=400
                )
                st.plotly_chart(fig_f1, use_container_width=True)
            
            # Detailed model analysis
            st.header("🔍 Detailed Model Analysis")
            
            selected_model_name = st.selectbox(
                "Select Model for Detailed Analysis",
                list(st.session_state.classification_trained_models.keys())
            )
            
            if selected_model_name:
                model = st.session_state.classification_trained_models[selected_model_name]
                X_test, y_test = st.session_state.classification_test_data
                
                # Evaluate selected model
                metrics = evaluate_classification_model(model, X_test, y_test)
                
                # Display metrics
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Accuracy", f"{metrics['accuracy']:.4f}")
                
                with col2:
                    st.metric("Precision", f"{metrics['precision']:.4f}")
                
                with col3:
                    st.metric("Recall", f"{metrics['recall']:.4f}")
                
                with col4:
                    st.metric("F1 Score", f"{metrics['f1_score']:.4f}")
                
                # Confusion Matrix
                st.subheader("Confusion Matrix")
                class_names = ['Low', 'Medium', 'High']
                fig_cm = plot_confusion_matrix(metrics['confusion_matrix'], class_names)
                st.plotly_chart(fig_cm, use_container_width=True)
                
                # Classification Report
                st.subheader("Detailed Classification Report")
                class_report = metrics['classification_report']
                
                # Convert to dataframe for better display
                report_df = pd.DataFrame(class_report).transpose()
                
                # Filter to show only class-specific metrics
                if '0' in report_df.index and '1' in report_df.index and '2' in report_df.index:
                    class_specific = report_df.loc[['0', '1', '2']].copy()
                    class_specific.index = ['Low (<0%)', 'Medium (0-5%)', 'High (>5%)']
                    
                    st.dataframe(
                        class_specific.style.format({
                            'precision': '{:.4f}',
                            'recall': '{:.4f}',
                            'f1-score': '{:.4f}',
                            'support': '{:.0f}'
                        }).background_gradient(subset=['f1-score'], cmap='RdYlGn'),
                        use_container_width=True
                    )
                
                # Feature Importance (if available)
                st.subheader("Feature Importance")
                feature_importance_df = get_feature_importance(
                    model, 
                    st.session_state.classification_feature_names
                )
                
                if feature_importance_df is not None:
                    fig_fi = go.Figure(data=[
                        go.Bar(
                            y=feature_importance_df['feature'].head(10),
                            x=feature_importance_df['importance'].head(10),
                            orientation='h',
                            marker_color='indianred'
                        )
                    ])
                    fig_fi.update_layout(
                        title='Top 10 Most Important Features',
                        xaxis_title='Importance',
                        yaxis_title='Feature',
                        height=400
                    )
                    st.plotly_chart(fig_fi, use_container_width=True)
                else:
                    st.info("Feature importance not available for this model type.")
        
        # Prediction section
        if 'classification_trained_models' in st.session_state:
            st.header("🎯 Make Predictions")
            
            st.markdown("Enter economic indicator values to predict GDP growth category:")
            
            # Create input fields for each feature
            prediction_inputs = {}
            
            # Create columns for input fields
            num_cols = 3
            cols = st.columns(num_cols)
            
            for idx, feature in enumerate(st.session_state.classification_feature_names):
                col_idx = idx % num_cols
                with cols[col_idx]:
                    # Get reasonable default from data
                    feature_mean = df[feature].mean()
                    prediction_inputs[feature] = st.number_input(
                        feature,
                        value=float(feature_mean),
                        step=0.1,
                        format="%.2f"
                    )
            
            # Select model for prediction
            prediction_model = st.selectbox(
                "Select Model for Prediction",
                list(st.session_state.classification_trained_models.keys()),
                key="prediction_model_select"
            )
            
            if st.button("Predict GDP Growth Category", type="primary"):
                try:
                    # Prepare input
                    input_values = [prediction_inputs[f] for f in st.session_state.classification_feature_names]
                    input_array = np.array(input_values).reshape(1, -1)
                    
                    # Scale input
                    if st.session_state.classification_scaler is not None:
                        input_scaled = st.session_state.classification_scaler.transform(input_array)
                    else:
                        input_scaled = input_array
                    
                    # Make prediction
                    model = st.session_state.classification_trained_models[prediction_model]
                    prediction = model.predict(input_scaled)[0]
                    
                    # Get prediction probabilities if available
                    if hasattr(model, 'predict_proba'):
                        probabilities = model.predict_proba(input_scaled)[0]
                    else:
                        probabilities = None
                    
                    # Display prediction
                    st.success("### Prediction Result")
                    
                    prediction_label = get_category_label(int(prediction))
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.metric("Predicted GDP Growth Category", prediction_label)
                    
                    with col2:
                        if probabilities is not None:
                            max_prob = probabilities[prediction]
                            st.metric("Confidence", f"{max_prob*100:.2f}%")
                    
                    # Display probabilities
                    if probabilities is not None:
                        st.subheader("Class Probabilities")
                        prob_df = pd.DataFrame({
                            'Category': ['Low (<0%)', 'Medium (0-5%)', 'High (>5%)'],
                            'Probability': probabilities
                        })
                        
                        fig_prob = go.Figure(data=[
                            go.Bar(
                                x=prob_df['Category'],
                                y=prob_df['Probability'],
                                text=[f"{p*100:.2f}%" for p in prob_df['Probability']],
                                textposition='auto',
                                marker_color=['red' if i == prediction else 'lightblue' for i in range(3)]
                            )
                        ])
                        fig_prob.update_layout(
                            title='Prediction Probabilities',
                            xaxis_title='GDP Growth Category',
                            yaxis_title='Probability',
                            height=400
                        )
                        st.plotly_chart(fig_prob, use_container_width=True)
                
                except Exception as e:
                    st.error(f"Error making prediction: {str(e)}")
    
    except Exception as e:
        st.error(f"Error in data preparation: {str(e)}")
        import traceback
        st.code(traceback.format_exc())

if __name__ == "__main__":
    main()
