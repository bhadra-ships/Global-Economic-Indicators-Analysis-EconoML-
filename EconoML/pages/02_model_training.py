import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import sys
from datetime import datetime

# Add utils directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))

from data_processing import load_and_preprocess_data, prepare_features_target
from models_utils import get_all_models, train_model, evaluate_model, tune_hyperparameters
from metrics_utils import calculate_regression_metrics
from visualization import plot_feature_importance, plot_actual_vs_predicted
from feature_engineering import (
    create_polynomial_features,
    create_interaction_features,
    create_ratio_features,
    select_k_best_features
)

st.set_page_config(
    page_title="Model Training",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Model Training")
st.markdown("### Train and evaluate multiple ML models for economic prediction")

@st.cache_data
def load_data():
    """Load and cache the dataset"""
    return load_and_preprocess_data()

def save_model_info(model_name, model, metrics, feature_names, target_name, scaler=None):
    """Save model information to session state"""
    if 'trained_models' not in st.session_state:
        st.session_state.trained_models = {}
    
    st.session_state.trained_models[model_name] = {
        'model': model,
        'metrics': metrics,
        'feature_names': feature_names,
        'target_name': target_name,
        'scaler': scaler,
        'training_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

def main():
    # Load data
    df = load_data()
    
    if df is None:
        st.error("Failed to load data. Please check the dataset.")
        return
    
    st.sidebar.header("Training Configuration")
    
    # Target selection
    target_options = ['GDP Growth Rate (%)', 'Inflation Rate (%)']
    target_variable = st.sidebar.selectbox(
        "Select Target Variable",
        target_options
    )
    
    # Model selection
    st.sidebar.subheader("Model Selection")
    available_models = get_all_models()
    
    selected_models = st.sidebar.multiselect(
        "Select Models to Train",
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
    if target_variable in numeric_features:
        numeric_features.remove(target_variable)
    
    selected_features = st.sidebar.multiselect(
        "Select Features",
        numeric_features,
        default=numeric_features
    )
    
    # Feature Engineering
    st.sidebar.subheader("Feature Engineering")
    enable_feature_engineering = st.sidebar.checkbox("Enable Advanced Feature Engineering", value=False)
    
    polynomial_degree = 1
    enable_interactions = False
    enable_ratios = False
    enable_feature_selection = False
    n_features_to_select = len(selected_features)
    
    if enable_feature_engineering:
        polynomial_degree = st.sidebar.slider(
            "Polynomial Degree",
            min_value=1,
            max_value=3,
            value=1,
            help="Create polynomial features (1=no polynomial, 2=quadratic, 3=cubic)"
        )
        
        enable_interactions = st.sidebar.checkbox(
            "Create Interaction Features",
            value=False,
            help="Create multiplication features between pairs"
        )
        
        enable_ratios = st.sidebar.checkbox(
            "Create Ratio Features",
            value=False,
            help="Create ratio features between pairs"
        )
        
        enable_feature_selection = st.sidebar.checkbox(
            "Enable Feature Selection",
            value=False,
            help="Select top k most important features"
        )
        
        if enable_feature_selection:
            n_features_to_select = st.sidebar.slider(
                "Number of Features to Select",
                min_value=1,
                max_value=min(50, len(selected_features) * 3),
                value=min(15, len(selected_features))
            )
    
    # Hyperparameter Tuning
    st.sidebar.subheader("Hyperparameter Tuning")
    enable_tuning = st.sidebar.checkbox(
        "Enable Hyperparameter Tuning",
        value=False,
        help="Automatically find best hyperparameters for selected models"
    )
    
    search_type = 'grid'
    n_iter = 20
    
    if enable_tuning:
        search_type = st.sidebar.radio(
            "Search Strategy",
            options=['grid', 'random'],
            format_func=lambda x: 'Grid Search' if x == 'grid' else 'Random Search',
            help="Grid Search: exhaustive search (slower). Random Search: faster, may miss optimal"
        )
        
        if search_type == 'random':
            n_iter = st.sidebar.slider(
                "Number of Iterations",
                min_value=10,
                max_value=100,
                value=20,
                help="Number of parameter combinations to try"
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
        X, y, feature_names, scaler = prepare_features_target(
            df, selected_features, target_variable
        )
        
        original_feature_count = len(feature_names)
        
        # Apply feature engineering if enabled
        if enable_feature_engineering:
            st.subheader("🔧 Feature Engineering")
            
            # Create a DataFrame for easier manipulation
            X_df = pd.DataFrame(X, columns=feature_names)
            
            # Polynomial features
            if polynomial_degree > 1:
                with st.spinner(f"Creating polynomial features (degree {polynomial_degree})..."):
                    X_poly, poly_names, _ = create_polynomial_features(
                        X_df.values, 
                        feature_names, 
                        degree=polynomial_degree
                    )
                    X_df = pd.DataFrame(X_poly, columns=poly_names)
                    feature_names = poly_names
                    st.success(f"✓ Created {len(poly_names) - original_feature_count} polynomial features")
            
            # Interaction features
            if enable_interactions:
                with st.spinner("Creating interaction features..."):
                    X_df, interaction_names = create_interaction_features(
                        X_df, 
                        selected_features[:min(5, len(selected_features))],  # Limit to avoid explosion
                        interaction_type='multiply'
                    )
                    feature_names = X_df.columns.tolist()
                    st.success(f"✓ Created {len(interaction_names)} interaction features")
            
            # Ratio features
            if enable_ratios:
                with st.spinner("Creating ratio features..."):
                    X_df, ratio_names = create_ratio_features(
                        X_df,
                        selected_features[:min(5, len(selected_features))],
                        selected_features[:min(5, len(selected_features))]
                    )
                    feature_names = X_df.columns.tolist()
                    st.success(f"✓ Created {len(ratio_names)} ratio features")
            
            # Feature selection
            if enable_feature_selection and len(feature_names) > n_features_to_select:
                with st.spinner(f"Selecting top {n_features_to_select} features..."):
                    selected_indices, selected_feature_names, scores = select_k_best_features(
                        X_df.values,
                        y,
                        feature_names,
                        k=n_features_to_select
                    )
                    X_df = X_df.iloc[:, selected_indices]
                    feature_names = selected_feature_names
                    st.success(f"✓ Selected {n_features_to_select} best features")
                    
                    # Show top features
                    with st.expander("View Top Selected Features"):
                        st.dataframe(scores.head(n_features_to_select))
            
            # Convert back to numpy array
            X = X_df.values
            
            st.info(f"Feature engineering complete: {original_feature_count} → {len(feature_names)} features")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Samples", len(X))
        
        with col2:
            st.metric("Features", len(feature_names))
        
        with col3:
            st.metric("Training Size", f"{int((1-test_size) * 100)}%")
        
        # Display feature statistics
        st.subheader("Feature Statistics")
        feature_stats = pd.DataFrame({
            'Feature': feature_names,
            'Mean': X.mean(axis=0),
            'Std': X.std(axis=0),
            'Min': X.min(axis=0),
            'Max': X.max(axis=0)
        })
        st.dataframe(feature_stats.head(20))  # Show first 20 features
        
        if len(feature_names) > 20:
            st.info(f"Showing first 20 of {len(feature_names)} features")
        
    except Exception as e:
        st.error(f"Error preparing data: {str(e)}")
        return
    
    # Model Training
    st.header("🏋️ Model Training")
    
    if st.button("Start Training", type="primary"):
        
        # Split data
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        results = []
        
        # Training loop
        for i, model_name in enumerate(selected_models):
            if enable_tuning:
                status_text.text(f"Tuning hyperparameters for {model_name}... This may take a while.")
            else:
                status_text.text(f"Training {model_name}...")
            
            try:
                # Hyperparameter tuning or regular training
                if enable_tuning:
                    import time
                    start_time = time.time()
                    trained_model, best_params, best_score, cv_results = tune_hyperparameters(
                        model_name, X_train, y_train, 
                        search_type=search_type, 
                        n_iter=n_iter
                    )
                    training_time = time.time() - start_time
                else:
                    # Get model
                    model = available_models[model_name]
                    
                    # Train model
                    trained_model, training_time = train_model(model, X_train, y_train)
                    best_params = {}
                
                # Evaluate model
                metrics = evaluate_model(trained_model, X_test, y_test)
                metrics['training_time'] = training_time
                
                # Save model
                model_filename = f"models/{model_name.lower().replace(' ', '_')}_{target_variable.replace(' ', '_').replace('(%)', '').lower()}.joblib"
                os.makedirs("models", exist_ok=True)
                joblib.dump(trained_model, model_filename)
                
                # Save model info to session state
                save_model_info(
                    f"{model_name}_{target_variable}",
                    trained_model,
                    metrics,
                    feature_names,
                    target_variable,
                    scaler
                )
                
                result = {
                    'Model': model_name,
                    'R²': metrics['r2'],
                    'RMSE': metrics['rmse'],
                    'MAE': metrics['mae'],
                    'Training Time (s)': metrics['training_time']
                }
                
                # Add best parameters if tuning was enabled
                if enable_tuning and best_params:
                    result['Best Params'] = str(best_params)
                
                results.append(result)
                
                # Update progress
                progress_bar.progress((i + 1) / len(selected_models))
                
            except Exception as e:
                st.error(f"Error training {model_name}: {str(e)}")
                results.append({
                    'Model': model_name,
                    'R²': 'Error',
                    'RMSE': 'Error',
                    'MAE': 'Error',
                    'Training Time (s)': 'Error'
                })
        
        status_text.text("Training completed!")
        
        # Display results
        st.header("📈 Training Results")
        
        results_df = pd.DataFrame(results)
        st.dataframe(results_df)
        
        # Best model
        numeric_results = results_df[results_df['R²'] != 'Error'].copy()
        if not numeric_results.empty:
            numeric_results['R²'] = pd.to_numeric(numeric_results['R²'])
            best_model = numeric_results.loc[numeric_results['R²'].idxmax(), 'Model']
            st.success(f"🏆 Best performing model: **{best_model}** (R² = {numeric_results['R²'].max():.4f})")
        
        # Feature importance for tree-based models
        st.header("🔍 Feature Importance")
        
        tree_models = ['Random Forest', 'Decision Tree', 'Gradient Boosting', 'XGBoost', 'LightGBM', 'CatBoost']
        
        for model_name in selected_models:
            if any(tree_name in model_name for tree_name in tree_models):
                model_key = f"{model_name}_{target_variable}"
                if model_key in st.session_state.get('trained_models', {}):
                    model_info = st.session_state.trained_models[model_key]
                    trained_model = model_info['model']
                    
                    if hasattr(trained_model, 'feature_importances_'):
                        st.subheader(f"Feature Importance - {model_name}")
                        
                        importance_df = pd.DataFrame({
                            'Feature': feature_names,
                            'Importance': trained_model.feature_importances_
                        }).sort_values('Importance', ascending=False)
                        
                        fig_importance = plot_feature_importance(importance_df)
                        st.plotly_chart(fig_importance, use_container_width=True)
    
    # Model predictions visualization - FIXED SECTION
    if 'trained_models' in st.session_state and st.session_state.trained_models:
        st.header("🎯 Prediction Visualization")
        
        # Get available models for the current target
        available_viz_models = []
        for model_key in st.session_state.trained_models.keys():
            if target_variable in model_key:
                model_name = model_key.replace(f"_{target_variable}", "")
                available_viz_models.append(model_name)
        
        if available_viz_models:
            # Select model for visualization
            viz_model = st.selectbox(
                "Select model for prediction visualization",
                available_viz_models,
                key="viz_model_selector"
            )
            
            if viz_model:
                model_key = f"{viz_model}_{target_variable}"
                if model_key in st.session_state.trained_models:
                    try:
                        model_info = st.session_state.trained_models[model_key]
                        trained_model = model_info['model']
                        
                        # Split data for visualization (use the same split as training)
                        from sklearn.model_selection import train_test_split
                        X_train, X_test, y_train, y_test = train_test_split(
                            X, y, test_size=test_size, random_state=random_state
                        )
                        
                        # Make predictions
                        y_pred = trained_model.predict(X_test)
                        
                        # Plot actual vs predicted
                        fig_pred = plot_actual_vs_predicted(y_test, y_pred, viz_model)
                        st.plotly_chart(fig_pred, use_container_width=True)
                        
                        # Prediction statistics
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric("Mean Actual", f"{y_test.mean():.3f}")
                        
                        with col2:
                            st.metric("Mean Predicted", f"{y_pred.mean():.3f}")
                        
                        with col3:
                            pred_std = np.std(y_pred)
                            st.metric("Prediction Std", f"{pred_std:.3f}")
                    
                    except Exception as e:
                        st.error(f"Error generating visualization for {viz_model}: {str(e)}")
                else:
                    st.warning(f"Model {viz_model} not found in trained models. Please train the model first.")
        else:
            st.info("No trained models available for visualization. Train models first.")
    else:
        st.info("Train models first to see prediction visualizations.")
    
    # Model Management
    st.header("💾 Trained Models")
    
    if 'trained_models' in st.session_state and st.session_state.trained_models:
        st.subheader("Currently Trained Models")
        
        models_info = []
        for model_name, info in st.session_state.trained_models.items():
            models_info.append({
                'Model': model_name,
                'Target': info['target_name'],
                'R²': f"{info['metrics']['r2']:.4f}",
                'RMSE': f"{info['metrics']['rmse']:.4f}",
                'MAE': f"{info['metrics']['mae']:.4f}",
                'Training Date': info['training_date']
            })
        
        models_df = pd.DataFrame(models_info)
        st.dataframe(models_df)
        
        # Clear models
        if st.button("Clear All Trained Models"):
            st.session_state.trained_models = {}
            st.success("All trained models cleared from memory.")
            st.experimental_rerun()
    
    else:
        st.info("No models trained yet. Start by selecting models and clicking 'Start Training'.")

if __name__ == "__main__":
    main()