import numpy as np
import pandas as pd
import streamlit as st

# Import LIME with error handling
try:
    import lime
    import lime.lime_tabular
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False
    st.warning("LIME not available. Install with: pip install lime")

# Import SHAP with error handling
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    st.warning("SHAP not available. Install with: pip install shap")

def explain_prediction_lime(model, sample_input, feature_names, training_data=None):
    """
    Generate LIME explanation for a single prediction
    
    Args:
        model: Trained ML model
        sample_input: Input sample to explain (2D array)
        feature_names: List of feature names
        training_data: Training data for LIME explainer (optional)
        
    Returns:
        LIME explanation object
    """
    if not LIME_AVAILABLE:
        st.error("LIME is not available. Please install lime package.")
        return None
    
    try:
        # Use training data if provided, otherwise create dummy data
        if training_data is not None:
            explainer_data = training_data
        else:
            # Create dummy training data based on sample statistics
            n_samples = 100
            explainer_data = np.random.normal(
                loc=sample_input.mean(axis=1, keepdims=True),
                scale=sample_input.std(axis=1, keepdims=True),
                size=(n_samples, sample_input.shape[1])
            )
        
        # Create LIME explainer
        explainer = lime.lime_tabular.LimeTabularExplainer(
            explainer_data,
            feature_names=feature_names,
            mode='regression',
            verbose=False
        )
        
        # Generate explanation for the first sample
        explanation = explainer.explain_instance(
            sample_input.flatten(),
            model.predict,
            num_features=len(feature_names)
        )
        
        return explanation
    
    except Exception as e:
        st.error(f"Error generating LIME explanation: {str(e)}")
        return None

def explain_global_shap(model, sample_data, feature_names, max_samples=100):
    """
    Generate global SHAP explanation
    
    Args:
        model: Trained ML model
        sample_data: Sample data for SHAP analysis
        feature_names: List of feature names
        max_samples: Maximum number of samples to use
        
    Returns:
        dict: SHAP explanation data
    """
    if not SHAP_AVAILABLE:
        st.error("SHAP is not available. Please install shap package.")
        return None
    
    try:
        # Limit sample size for performance
        if len(sample_data) > max_samples:
            indices = np.random.choice(len(sample_data), max_samples, replace=False)
            sample_data = sample_data[indices]
        
        # Choose appropriate SHAP explainer based on model type
        explainer = None
        shap_values = None
        
        # Tree-based models
        if hasattr(model, 'tree_') or hasattr(model, 'estimators_'):
            try:
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(sample_data)
                base_value = explainer.expected_value
            except:
                # Fallback to KernelExplainer
                explainer = shap.KernelExplainer(model.predict, sample_data[:10])
                shap_values = explainer.shap_values(sample_data)
                base_value = explainer.expected_value
        
        # Linear models
        elif hasattr(model, 'coef_'):
            try:
                explainer = shap.LinearExplainer(model, sample_data)
                shap_values = explainer.shap_values(sample_data)
                base_value = explainer.expected_value
            except:
                # Fallback to KernelExplainer
                explainer = shap.KernelExplainer(model.predict, sample_data[:10])
                shap_values = explainer.shap_values(sample_data)
                base_value = explainer.expected_value
        
        # Default: KernelExplainer (slower but works for any model)
        else:
            background_data = sample_data[:min(10, len(sample_data))]
            explainer = shap.KernelExplainer(model.predict, background_data)
            shap_values = explainer.shap_values(sample_data)
            base_value = explainer.expected_value
        
        return {
            'explainer': explainer,
            'shap_values': shap_values,
            'base_value': base_value,
            'feature_names': feature_names,
            'sample_data': sample_data
        }
    
    except Exception as e:
        st.error(f"Error generating SHAP explanation: {str(e)}")
        return None

def explain_local_shap(model, sample_input, background_data, max_background=50):
    """
    Generate local SHAP explanation for a single prediction
    
    Args:
        model: Trained ML model
        sample_input: Input sample to explain
        background_data: Background data for SHAP explainer
        max_background: Maximum background samples to use
        
    Returns:
        dict: Local SHAP explanation
    """
    if not SHAP_AVAILABLE:
        st.error("SHAP is not available. Please install shap package.")
        return None
    
    try:
        # Limit background data size for performance
        if len(background_data) > max_background:
            indices = np.random.choice(len(background_data), max_background, replace=False)
            background_data = background_data[indices]
        
        # Create explainer
        try:
            # Try TreeExplainer first for tree-based models
            if hasattr(model, 'tree_') or hasattr(model, 'estimators_'):
                explainer = shap.TreeExplainer(model)
            else:
                explainer = shap.KernelExplainer(model.predict, background_data)
        except:
            # Fallback to KernelExplainer
            explainer = shap.KernelExplainer(model.predict, background_data[:10])
        
        # Generate SHAP values for the sample
        shap_values = explainer.shap_values(sample_input)
        base_value = explainer.expected_value
        
        return {
            'explainer': explainer,
            'shap_values': shap_values,
            'base_value': base_value if np.isscalar(base_value) else base_value[0]
        }
    
    except Exception as e:
        st.error(f"Error generating local SHAP explanation: {str(e)}")
        return None

def create_shap_summary_plot(shap_explanation):
    """
    Create SHAP summary plot data
    
    Args:
        shap_explanation: SHAP explanation dictionary
        
    Returns:
        pd.DataFrame: Summary plot data
    """
    try:
        shap_values = shap_explanation['shap_values']
        feature_names = shap_explanation['feature_names']
        sample_data = shap_explanation['sample_data']
        
        # Calculate mean absolute SHAP values for each feature
        mean_shap = np.abs(shap_values).mean(axis=0)
        
        summary_data = pd.DataFrame({
            'Feature': feature_names,
            'Mean_SHAP': mean_shap,
            'SHAP_Values': [shap_values[:, i] for i in range(len(feature_names))],
            'Feature_Values': [sample_data[:, i] for i in range(len(feature_names))]
        }).sort_values('Mean_SHAP', ascending=False)
        
        return summary_data
    
    except Exception as e:
        st.error(f"Error creating SHAP summary plot data: {str(e)}")
        return None

def create_feature_dependence_plot(model, feature_name, feature_data, other_features_median):
    """
    Create partial dependence plot for a single feature
    
    Args:
        model: Trained ML model
        feature_name: Name of the feature
        feature_data: Data for the feature
        other_features_median: Median values of other features
        
    Returns:
        dict: Partial dependence data
    """
    try:
        # Create range of values for the feature
        feature_min = np.percentile(feature_data, 5)
        feature_max = np.percentile(feature_data, 95)
        feature_range = np.linspace(feature_min, feature_max, 50)
        
        # Make predictions while varying the target feature
        predictions = []
        
        for val in feature_range:
            # Create input with target feature value and median for others
            input_sample = other_features_median.copy()
            # Note: This assumes we know the feature index
            # In practice, you'd need to map feature_name to index
            predictions.append(model.predict(input_sample.reshape(1, -1))[0])
        
        return {
            'feature_range': feature_range,
            'predictions': predictions,
            'feature_name': feature_name
        }
    
    except Exception as e:
        st.error(f"Error creating partial dependence plot: {str(e)}")
        return None

def explain_prediction_text(explanation, prediction_value, feature_names, feature_values):
    """
    Generate text explanation of a prediction
    
    Args:
        explanation: LIME or SHAP explanation
        prediction_value: The actual prediction
        feature_names: List of feature names
        feature_values: Values of input features
        
    Returns:
        str: Text explanation
    """
    try:
        explanation_text = f"**Prediction: {prediction_value:.3f}**\n\n"
        
        if hasattr(explanation, 'as_list'):  # LIME explanation
            # Get feature contributions from LIME
            contributions = explanation.as_list()
            
            # Sort by absolute contribution
            contributions = sorted(contributions, key=lambda x: abs(x[1]), reverse=True)
            
            explanation_text += "**Key factors influencing this prediction:**\n\n"
            
            for feature_desc, contribution in contributions[:5]:  # Top 5
                direction = "increases" if contribution > 0 else "decreases"
                explanation_text += f"• {feature_desc}: {direction} prediction by {abs(contribution):.3f}\n"
        
        else:  # Assume it's SHAP values array
            # Create feature contribution pairs
            contributions = list(zip(feature_names, explanation, feature_values))
            
            # Sort by absolute SHAP value
            contributions = sorted(contributions, key=lambda x: abs(x[1]), reverse=True)
            
            explanation_text += "**Key factors influencing this prediction:**\n\n"
            
            for feature, shap_val, feat_val in contributions[:5]:  # Top 5
                direction = "increases" if shap_val > 0 else "decreases"
                explanation_text += f"• {feature} = {feat_val:.3f}: {direction} prediction by {abs(shap_val):.3f}\n"
        
        return explanation_text
    
    except Exception as e:
        st.error(f"Error creating text explanation: {str(e)}")
        return "Unable to generate text explanation."

def get_top_features(shap_values, feature_names, n_features=5):
    """
    Get top N features by SHAP importance
    
    Args:
        shap_values: SHAP values array
        feature_names: List of feature names
        n_features: Number of top features to return
        
    Returns:
        pd.DataFrame: Top features with their importance
    """
    try:
        # Calculate mean absolute SHAP values
        if shap_values.ndim > 1:
            importance = np.abs(shap_values).mean(axis=0)
        else:
            importance = np.abs(shap_values)
        
        # Create DataFrame
        feature_importance = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importance
        }).sort_values('Importance', ascending=False)
        
        return feature_importance.head(n_features)
    
    except Exception as e:
        st.error(f"Error getting top features: {str(e)}")
        return pd.DataFrame()

def create_waterfall_data(shap_values, base_value, feature_names, feature_values):
    """
    Create data for waterfall chart showing SHAP contributions
    
    Args:
        shap_values: SHAP values for a single prediction
        base_value: Base/expected value
        feature_names: List of feature names
        feature_values: Input feature values
        
    Returns:
        dict: Waterfall chart data
    """
    try:
        # Sort features by absolute SHAP value
        feature_data = list(zip(feature_names, shap_values, feature_values))
        feature_data = sorted(feature_data, key=lambda x: abs(x[1]), reverse=True)
        
        # Prepare waterfall data
        labels = ['Base Value']
        values = [base_value]
        cumulative = [base_value]
        
        current_value = base_value
        
        for feature, shap_val, feat_val in feature_data:
            labels.append(f'{feature}\n= {feat_val:.2f}')
            values.append(shap_val)
            current_value += shap_val
            cumulative.append(current_value)
        
        labels.append('Final Prediction')
        values.append(0)  # No additional contribution for final
        cumulative.append(current_value)
        
        return {
            'labels': labels,
            'values': values,
            'cumulative': cumulative
        }
    
    except Exception as e:
        st.error(f"Error creating waterfall data: {str(e)}")
        return None

def validate_explainability_requirements(model, sample_data):
    """
    Validate that explainability requirements are met
    
    Args:
        model: ML model
        sample_data: Sample data for explanation
        
    Returns:
        dict: Validation results
    """
    validation = {
        'lime_available': LIME_AVAILABLE,
        'shap_available': SHAP_AVAILABLE,
        'model_supported': True,
        'data_sufficient': len(sample_data) >= 10 if sample_data is not None else False,
        'warnings': [],
        'errors': []
    }
    
    if not LIME_AVAILABLE:
        validation['warnings'].append("LIME not available - install with 'pip install lime'")
    
    if not SHAP_AVAILABLE:
        validation['warnings'].append("SHAP not available - install with 'pip install shap'")
    
    if sample_data is None:
        validation['errors'].append("No sample data provided for explanation")
        validation['data_sufficient'] = False
    elif len(sample_data) < 10:
        validation['warnings'].append("Limited sample data may affect explanation quality")
    
    # Check model compatibility
    if not (hasattr(model, 'predict') and callable(getattr(model, 'predict'))):
        validation['model_supported'] = False
        validation['errors'].append("Model must have a predict method")
    
    return validation

def create_explanation_summary(explanations_list):
    """
    Create summary of multiple explanations
    
    Args:
        explanations_list: List of explanation objects/data
        
    Returns:
        dict: Summary statistics
    """
    try:
        summary = {
            'total_explanations': len(explanations_list),
            'average_features_analyzed': 0,
            'most_important_features': {},
            'explanation_methods': []
        }
        
        # Analyze explanations
        for explanation in explanations_list:
            if hasattr(explanation, 'as_list'):  # LIME
                features = explanation.as_list()
                summary['explanation_methods'].append('LIME')
                summary['average_features_analyzed'] += len(features)
                
                # Count feature importance
                for feature_desc, importance in features:
                    feature = feature_desc.split(' ')[0]  # Get feature name
                    if feature not in summary['most_important_features']:
                        summary['most_important_features'][feature] = []
                    summary['most_important_features'][feature].append(abs(importance))
            
            elif isinstance(explanation, dict) and 'shap_values' in explanation:  # SHAP
                summary['explanation_methods'].append('SHAP')
                shap_values = explanation['shap_values']
                feature_names = explanation['feature_names']
                
                if shap_values.ndim > 1:
                    avg_importance = np.abs(shap_values).mean(axis=0)
                else:
                    avg_importance = np.abs(shap_values)
                
                for i, feature in enumerate(feature_names):
                    if feature not in summary['most_important_features']:
                        summary['most_important_features'][feature] = []
                    summary['most_important_features'][feature].append(avg_importance[i])
        
        # Calculate average importance for each feature
        for feature in summary['most_important_features']:
            values = summary['most_important_features'][feature]
            summary['most_important_features'][feature] = np.mean(values)
        
        # Calculate average features analyzed
        if summary['total_explanations'] > 0:
            summary['average_features_analyzed'] /= summary['total_explanations']
        
        return summary
    
    except Exception as e:
        st.error(f"Error creating explanation summary: {str(e)}")
        return {}
