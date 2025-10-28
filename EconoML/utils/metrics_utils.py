import numpy as np
import pandas as pd
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
import warnings

def calculate_regression_metrics(y_true, y_pred):
    """
    Calculate comprehensive regression metrics
    
    Args:
        y_true (np.array): True target values
        y_pred (np.array): Predicted values
        
    Returns:
        dict: Dictionary containing all regression metrics
    """
    try:
        metrics = {}
        
        # Basic regression metrics
        metrics['r2'] = r2_score(y_true, y_pred)
        metrics['mse'] = mean_squared_error(y_true, y_pred)
        metrics['rmse'] = np.sqrt(metrics['mse'])
        metrics['mae'] = mean_absolute_error(y_true, y_pred)
        
        # Additional regression metrics
        metrics['mape'] = mean_absolute_percentage_error(y_true, y_pred)
        metrics['max_error'] = max_error(y_true, y_pred)
        metrics['explained_variance'] = explained_variance_score(y_true, y_pred)
        
        # Residual analysis
        residuals = y_true - y_pred
        metrics['residuals_mean'] = np.mean(residuals)
        metrics['residuals_std'] = np.std(residuals)
        metrics['residuals_skewness'] = calculate_skewness(residuals)
        metrics['residuals_kurtosis'] = calculate_kurtosis(residuals)
        
        # Prediction intervals
        metrics['prediction_std'] = np.std(y_pred)
        metrics['prediction_range'] = np.max(y_pred) - np.min(y_pred)
        
        return metrics
    
    except Exception as e:
        print(f"Error calculating regression metrics: {str(e)}")
        return {}

def calculate_classification_metrics(y_true, y_pred, average='weighted'):
    """
    Calculate comprehensive classification metrics
    
    Args:
        y_true (np.array): True target values
        y_pred (np.array): Predicted values
        average (str): Averaging method for multiclass
        
    Returns:
        dict: Dictionary containing all classification metrics
    """
    try:
        metrics = {}
        
        # Basic classification metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, average=average, zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, average=average, zero_division=0)
        metrics['f1'] = f1_score(y_true, y_pred, average=average, zero_division=0)
        
        # Additional metrics for binary classification
        unique_classes = np.unique(np.concatenate([y_true, y_pred]))
        
        if len(unique_classes) == 2:
            # Binary classification specific metrics
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            
            metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
            metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0  # Same as recall
            metrics['precision_positive'] = tp / (tp + fp) if (tp + fp) > 0 else 0
            metrics['negative_predictive_value'] = tn / (tn + fn) if (tn + fn) > 0 else 0
            
            # Balanced accuracy
            metrics['balanced_accuracy'] = (metrics['sensitivity'] + metrics['specificity']) / 2
        
        # Confusion matrix
        metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred).tolist()
        
        # Classification report
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            metrics['classification_report'] = classification_report(
                y_true, y_pred, output_dict=True, zero_division=0
            )
        
        return metrics
    
    except Exception as e:
        print(f"Error calculating classification metrics: {str(e)}")
        return {}

def mean_absolute_percentage_error(y_true, y_pred):
    """
    Calculate Mean Absolute Percentage Error (MAPE)
    
    Args:
        y_true (np.array): True values
        y_pred (np.array): Predicted values
        
    Returns:
        float: MAPE value
    """
    try:
        # Avoid division by zero
        y_true_safe = np.where(np.abs(y_true) < 1e-8, 1e-8, y_true)
        mape = np.mean(np.abs((y_true - y_pred) / y_true_safe)) * 100
        return mape
    except:
        return np.inf

def max_error(y_true, y_pred):
    """
    Calculate maximum error
    
    Args:
        y_true (np.array): True values
        y_pred (np.array): Predicted values
        
    Returns:
        float: Maximum absolute error
    """
    try:
        return np.max(np.abs(y_true - y_pred))
    except:
        return np.inf

def explained_variance_score(y_true, y_pred):
    """
    Calculate explained variance score
    
    Args:
        y_true (np.array): True values
        y_pred (np.array): Predicted values
        
    Returns:
        float: Explained variance score
    """
    try:
        from sklearn.metrics import explained_variance_score as evs
        return evs(y_true, y_pred)
    except:
        # Manual calculation
        y_true_var = np.var(y_true)
        residuals_var = np.var(y_true - y_pred)
        
        if y_true_var == 0:
            return 0.0
        
        return 1 - (residuals_var / y_true_var)

def calculate_skewness(data):
    """
    Calculate skewness of data
    
    Args:
        data (np.array): Data array
        
    Returns:
        float: Skewness value
    """
    try:
        mean_val = np.mean(data)
        std_val = np.std(data)
        
        if std_val == 0:
            return 0.0
        
        skewness = np.mean(((data - mean_val) / std_val) ** 3)
        return skewness
    except:
        return 0.0

def calculate_kurtosis(data):
    """
    Calculate kurtosis of data
    
    Args:
        data (np.array): Data array
        
    Returns:
        float: Kurtosis value
    """
    try:
        mean_val = np.mean(data)
        std_val = np.std(data)
        
        if std_val == 0:
            return 0.0
        
        kurtosis = np.mean(((data - mean_val) / std_val) ** 4) - 3  # Excess kurtosis
        return kurtosis
    except:
        return 0.0

def calculate_model_stability(predictions_list):
    """
    Calculate model stability across multiple predictions
    
    Args:
        predictions_list (list): List of prediction arrays
        
    Returns:
        dict: Stability metrics
    """
    try:
        if not predictions_list or len(predictions_list) < 2:
            return {'stability_score': 1.0, 'prediction_variance': 0.0}
        
        # Calculate variance across predictions
        predictions_array = np.array(predictions_list)
        prediction_variance = np.var(predictions_array, axis=0)
        
        stability_metrics = {
            'stability_score': 1 / (1 + np.mean(prediction_variance)),
            'prediction_variance': np.mean(prediction_variance),
            'max_variance': np.max(prediction_variance),
            'min_variance': np.min(prediction_variance),
            'variance_std': np.std(prediction_variance)
        }
        
        return stability_metrics
    
    except Exception as e:
        print(f"Error calculating model stability: {str(e)}")
        return {}

def calculate_prediction_intervals(y_pred, confidence_level=0.95):
    """
    Calculate prediction intervals
    
    Args:
        y_pred (np.array): Predicted values
        confidence_level (float): Confidence level (0-1)
        
    Returns:
        dict: Prediction intervals
    """
    try:
        alpha = 1 - confidence_level
        lower_percentile = (alpha / 2) * 100
        upper_percentile = (1 - alpha / 2) * 100
        
        pred_mean = np.mean(y_pred)
        pred_std = np.std(y_pred)
        
        intervals = {
            'mean': pred_mean,
            'std': pred_std,
            'lower_bound': np.percentile(y_pred, lower_percentile),
            'upper_bound': np.percentile(y_pred, upper_percentile),
            'confidence_level': confidence_level
        }
        
        return intervals
    
    except Exception as e:
        print(f"Error calculating prediction intervals: {str(e)}")
        return {}

def compare_model_metrics(metrics_dict):
    """
    Compare metrics across multiple models
    
    Args:
        metrics_dict (dict): Dictionary of model_name -> metrics
        
    Returns:
        pd.DataFrame: Comparison dataframe
    """
    try:
        comparison_data = []
        
        for model_name, metrics in metrics_dict.items():
            row = {'Model': model_name}
            row.update(metrics)
            comparison_data.append(row)
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # Rank models by R² score if available
        if 'r2' in comparison_df.columns:
            comparison_df = comparison_df.sort_values('r2', ascending=False)
            comparison_df['r2_rank'] = range(1, len(comparison_df) + 1)
        
        return comparison_df
    
    except Exception as e:
        print(f"Error comparing model metrics: {str(e)}")
        return pd.DataFrame()

def calculate_cross_validation_metrics(cv_scores, metric_name='score'):
    """
    Calculate statistics from cross-validation scores
    
    Args:
        cv_scores (np.array): Cross-validation scores
        metric_name (str): Name of the metric
        
    Returns:
        dict: CV statistics
    """
    try:
        cv_stats = {
            f'{metric_name}_mean': np.mean(cv_scores),
            f'{metric_name}_std': np.std(cv_scores),
            f'{metric_name}_min': np.min(cv_scores),
            f'{metric_name}_max': np.max(cv_scores),
            f'{metric_name}_median': np.median(cv_scores),
            f'{metric_name}_cv': np.std(cv_scores) / np.mean(cv_scores) if np.mean(cv_scores) != 0 else 0
        }
        
        return cv_stats
    
    except Exception as e:
        print(f"Error calculating CV metrics: {str(e)}")
        return {}

def calculate_feature_importance_metrics(feature_importance_dict):
    """
    Calculate metrics for feature importance analysis
    
    Args:
        feature_importance_dict (dict): Dictionary of feature -> importance
        
    Returns:
        dict: Feature importance metrics
    """
    try:
        importances = list(feature_importance_dict.values())
        
        metrics = {
            'total_features': len(feature_importance_dict),
            'mean_importance': np.mean(importances),
            'std_importance': np.std(importances),
            'max_importance': np.max(importances),
            'min_importance': np.min(importances),
            'importance_concentration': np.sum(np.array(importances) > np.mean(importances)) / len(importances)
        }
        
        # Calculate cumulative importance
        sorted_importances = sorted(importances, reverse=True)
        cumulative_importance = np.cumsum(sorted_importances) / np.sum(sorted_importances)
        
        # Find number of features for 80% and 95% importance
        features_80 = np.argmax(cumulative_importance >= 0.8) + 1
        features_95 = np.argmax(cumulative_importance >= 0.95) + 1
        
        metrics['features_80_percent'] = features_80
        metrics['features_95_percent'] = features_95
        
        return metrics
    
    except Exception as e:
        print(f"Error calculating feature importance metrics: {str(e)}")
        return {}

def calculate_residual_metrics(residuals):
    """
    Calculate detailed residual analysis metrics
    
    Args:
        residuals (np.array): Residuals (y_true - y_pred)
        
    Returns:
        dict: Residual metrics
    """
    try:
        metrics = {
            'residuals_mean': np.mean(residuals),
            'residuals_median': np.median(residuals),
            'residuals_std': np.std(residuals),
            'residuals_var': np.var(residuals),
            'residuals_min': np.min(residuals),
            'residuals_max': np.max(residuals),
            'residuals_range': np.max(residuals) - np.min(residuals),
            'residuals_skewness': calculate_skewness(residuals),
            'residuals_kurtosis': calculate_kurtosis(residuals)
        }
        
        # Normality test (simplified)
        # Ideally residuals should be normally distributed
        metrics['residuals_normality_score'] = 1 / (1 + abs(metrics['residuals_skewness']) + abs(metrics['residuals_kurtosis']))
        
        # Outlier detection in residuals
        q75, q25 = np.percentile(residuals, [75, 25])
        iqr = q75 - q25
        outlier_threshold = 1.5 * iqr
        outliers = residuals[(residuals < q25 - outlier_threshold) | (residuals > q75 + outlier_threshold)]
        
        metrics['outliers_count'] = len(outliers)
        metrics['outliers_percentage'] = (len(outliers) / len(residuals)) * 100
        
        return metrics
    
    except Exception as e:
        print(f"Error calculating residual metrics: {str(e)}")
        return {}

def calculate_business_metrics(y_true, y_pred, business_context=None):
    """
    Calculate business-specific metrics
    
    Args:
        y_true (np.array): True values
        y_pred (np.array): Predicted values
        business_context (dict): Business context parameters
        
    Returns:
        dict: Business metrics
    """
    try:
        metrics = {}
        
        # Basic business metrics
        prediction_errors = np.abs(y_true - y_pred)
        
        # Thresholds for "good" predictions (can be customized)
        if business_context:
            error_threshold = business_context.get('error_threshold', 1.0)
            critical_threshold = business_context.get('critical_threshold', 2.0)
        else:
            error_threshold = np.std(y_true) * 0.5
            critical_threshold = np.std(y_true)
        
        metrics['predictions_within_threshold'] = np.sum(prediction_errors <= error_threshold) / len(prediction_errors)
        metrics['critical_errors'] = np.sum(prediction_errors > critical_threshold) / len(prediction_errors)
        
        # Direction accuracy (for time series or trending data)
        if len(y_true) > 1:
            true_direction = np.diff(y_true) > 0
            pred_direction = np.diff(y_pred) > 0
            metrics['directional_accuracy'] = np.mean(true_direction == pred_direction)
        
        return metrics
    
    except Exception as e:
        print(f"Error calculating business metrics: {str(e)}")
        return {}

def create_metrics_summary(all_metrics):
    """
    Create a comprehensive summary of all metrics
    
    Args:
        all_metrics (dict): Dictionary containing all calculated metrics
        
    Returns:
        dict: Summary statistics
    """
    try:
        summary = {
            'total_metrics': len(all_metrics),
            'metric_categories': [],
            'key_insights': []
        }
        
        # Categorize metrics
        regression_metrics = ['r2', 'rmse', 'mae', 'mse', 'mape']
        classification_metrics = ['accuracy', 'precision', 'recall', 'f1']
        
        has_regression = any(metric in all_metrics for metric in regression_metrics)
        has_classification = any(metric in all_metrics for metric in classification_metrics)
        
        if has_regression:
            summary['metric_categories'].append('regression')
        if has_classification:
            summary['metric_categories'].append('classification')
        
        # Generate insights
        if 'r2' in all_metrics:
            r2_value = all_metrics['r2']
            if r2_value > 0.8:
                summary['key_insights'].append(f"Excellent model performance (R² = {r2_value:.3f})")
            elif r2_value > 0.6:
                summary['key_insights'].append(f"Good model performance (R² = {r2_value:.3f})")
            else:
                summary['key_insights'].append(f"Model performance needs improvement (R² = {r2_value:.3f})")
        
        if 'rmse' in all_metrics and 'mae' in all_metrics:
            rmse_mae_ratio = all_metrics['rmse'] / all_metrics['mae'] if all_metrics['mae'] > 0 else 1
            if rmse_mae_ratio > 1.5:
                summary['key_insights'].append("Model has some large errors (RMSE >> MAE)")
            else:
                summary['key_insights'].append("Model errors are relatively consistent")
        
        return summary
    
    except Exception as e:
        print(f"Error creating metrics summary: {str(e)}")
        return {}
