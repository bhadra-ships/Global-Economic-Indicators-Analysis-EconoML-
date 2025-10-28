import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, BayesianRidge, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.svm import SVR, SVC
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import time
import joblib
import os

# Import boosting models with error handling
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

try:
    import catboost as cb
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False

def get_all_models():
    """
    Get dictionary of all available ML models
    
    Returns:
        dict: Dictionary mapping model names to model instances
    """
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0),
        'Lasso Regression': Lasso(alpha=1.0),
        'ElasticNet': ElasticNet(alpha=1.0, l1_ratio=0.5),
        'Decision Tree': DecisionTreeRegressor(random_state=42, max_depth=10),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
        'Support Vector Regressor': SVR(kernel='rbf', C=1.0),
        'K-Nearest Neighbors': KNeighborsRegressor(n_neighbors=5),
        'Bayesian Ridge': BayesianRidge()
    }
    
    # Add XGBoost if available
    if XGBOOST_AVAILABLE:
        models['XGBoost'] = xgb.XGBRegressor(
            n_estimators=100,
            random_state=42,
            max_depth=6,
            learning_rate=0.1
        )
    
    # Add LightGBM if available
    if LIGHTGBM_AVAILABLE:
        models['LightGBM'] = lgb.LGBMRegressor(
            n_estimators=100,
            random_state=42,
            max_depth=6,
            learning_rate=0.1,
            verbose=-1
        )
    
    # Add CatBoost if available
    if CATBOOST_AVAILABLE:
        models['CatBoost'] = cb.CatBoostRegressor(
            iterations=100,
            random_state=42,
            depth=6,
            learning_rate=0.1,
            verbose=False
        )
    
    return models

def train_model(model, X_train, y_train):
    """
    Train a single model and return training time
    
    Args:
        model: ML model instance
        X_train: Training features
        y_train: Training targets
        
    Returns:
        tuple: (trained_model, training_time)
    """
    start_time = time.time()
    
    try:
        model.fit(X_train, y_train)
        training_time = time.time() - start_time
        
        return model, training_time
    
    except Exception as e:
        raise Exception(f"Error training model: {str(e)}")

def evaluate_model(model, X_test, y_test):
    """
    Evaluate a trained model on test data
    
    Args:
        model: Trained ML model
        X_test: Test features
        y_test: Test targets
        
    Returns:
        dict: Dictionary containing evaluation metrics
    """
    try:
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        r2 = r2_score(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        
        # Additional metrics
        mape = np.mean(np.abs((y_test - y_pred) / np.maximum(np.abs(y_test), 1e-8))) * 100
        
        metrics = {
            'r2': r2,
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'mape': mape,
            'n_samples': len(y_test)
        }
        
        return metrics
    
    except Exception as e:
        raise Exception(f"Error evaluating model: {str(e)}")

def get_feature_importance(model, feature_names):
    """
    Extract feature importance from tree-based models
    
    Args:
        model: Trained ML model
        feature_names: List of feature names
        
    Returns:
        pd.DataFrame: Feature importance dataframe
    """
    try:
        if hasattr(model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            return importance_df
        
        elif hasattr(model, 'coef_'):
            # For linear models, use absolute coefficients
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': np.abs(model.coef_)
            }).sort_values('importance', ascending=False)
            
            return importance_df
        
        else:
            return None
    
    except Exception as e:
        print(f"Error extracting feature importance: {str(e)}")
        return None

def save_model(model, model_name, target_name, metrics, feature_names, save_dir="models"):
    """
    Save a trained model with metadata
    
    Args:
        model: Trained ML model
        model_name: Name of the model
        target_name: Target variable name
        metrics: Model evaluation metrics
        feature_names: List of feature names
        save_dir: Directory to save model
        
    Returns:
        str: Path to saved model
    """
    try:
        # Create save directory if it doesn't exist
        os.makedirs(save_dir, exist_ok=True)
        
        # Create filename
        filename = f"{model_name.lower().replace(' ', '_')}_{target_name.replace(' ', '_').replace('(%)', '').lower()}.joblib"
        filepath = os.path.join(save_dir, filename)
        
        # Prepare model data
        model_data = {
            'model': model,
            'model_name': model_name,
            'target_name': target_name,
            'metrics': metrics,
            'feature_names': feature_names,
            'save_timestamp': pd.Timestamp.now()
        }
        
        # Save model
        joblib.dump(model_data, filepath)
        
        return filepath
    
    except Exception as e:
        raise Exception(f"Error saving model: {str(e)}")

def load_model(filepath):
    """
    Load a saved model
    
    Args:
        filepath: Path to saved model
        
    Returns:
        dict: Model data including model, metrics, and metadata
    """
    try:
        model_data = joblib.load(filepath)
        return model_data
    
    except Exception as e:
        raise Exception(f"Error loading model: {str(e)}")

def predict_with_confidence(model, X, n_estimations=100):
    """
    Make predictions with confidence intervals (for ensemble methods)
    
    Args:
        model: Trained ensemble model
        X: Input features
        n_estimations: Number of estimations for confidence calculation
        
    Returns:
        tuple: (predictions, confidence_intervals)
    """
    try:
        predictions = model.predict(X)
        
        # Calculate confidence intervals for ensemble methods
        if hasattr(model, 'estimators_'):
            # Bootstrap predictions from individual estimators
            estimator_predictions = np.array([
                estimator.predict(X) for estimator in model.estimators_
            ])
            
            # Calculate confidence intervals
            confidence_intervals = {
                'lower': np.percentile(estimator_predictions, 5, axis=0),
                'upper': np.percentile(estimator_predictions, 95, axis=0),
                'std': np.std(estimator_predictions, axis=0)
            }
            
            return predictions, confidence_intervals
        
        else:
            return predictions, None
    
    except Exception as e:
        raise Exception(f"Error making predictions with confidence: {str(e)}")

def cross_validate_model(model, X, y, cv_folds=5):
    """
    Perform cross-validation on a model
    
    Args:
        model: ML model instance
        X: Features
        y: Targets
        cv_folds: Number of cross-validation folds
        
    Returns:
        dict: Cross-validation results
    """
    try:
        from sklearn.model_selection import cross_val_score, cross_validate
        
        # Define scoring metrics
        scoring = ['r2', 'neg_mean_squared_error', 'neg_mean_absolute_error']
        
        # Perform cross-validation
        cv_results = cross_validate(
            model, X, y, 
            cv=cv_folds, 
            scoring=scoring,
            return_train_score=True
        )
        
        # Calculate summary statistics
        results = {}
        for metric in scoring:
            test_scores = cv_results[f'test_{metric}']
            train_scores = cv_results[f'train_{metric}']
            
            # For negative metrics, convert back to positive
            if 'neg_' in metric:
                test_scores = -test_scores
                train_scores = -train_scores
                metric = metric.replace('neg_', '')
            
            results[metric] = {
                'test_mean': np.mean(test_scores),
                'test_std': np.std(test_scores),
                'train_mean': np.mean(train_scores),
                'train_std': np.std(train_scores),
                'test_scores': test_scores,
                'train_scores': train_scores
            }
        
        return results
    
    except Exception as e:
        raise Exception(f"Error in cross-validation: {str(e)}")

def tune_hyperparameters(model_name, X_train, y_train, X_val=None, y_val=None, search_type='grid', n_iter=20):
    """
    Hyperparameter tuning for models using GridSearchCV or RandomizedSearchCV
    
    Args:
        model_name: Name of the model to tune
        X_train: Training features
        y_train: Training targets
        X_val: Validation features (optional)
        y_val: Validation targets (optional)
        search_type: 'grid' for GridSearchCV or 'random' for RandomizedSearchCV
        n_iter: Number of iterations for RandomizedSearchCV
        
    Returns:
        tuple: (best_model, best_params, best_score, cv_results)
    """
    try:
        from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
        from scipy.stats import uniform, randint
        
        # If no validation set provided, create one
        if X_val is None or y_val is None:
            X_train, X_val, y_train, y_val = train_test_split(
                X_train, y_train, test_size=0.2, random_state=42
            )
        
        # Define parameter grids for different models
        param_grids = {
            'Random Forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 15, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            },
            'Ridge Regression': {
                'alpha': [0.01, 0.1, 1.0, 10.0, 100.0]
            },
            'Lasso Regression': {
                'alpha': [0.01, 0.1, 1.0, 10.0, 100.0]
            },
            'ElasticNet': {
                'alpha': [0.01, 0.1, 1.0, 10.0],
                'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9]
            },
            'Support Vector Regressor': {
                'C': [0.1, 1.0, 10.0, 100.0],
                'gamma': ['scale', 'auto'],
                'epsilon': [0.01, 0.1, 0.2]
            },
            'Gradient Boosting': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7],
                'min_samples_split': [2, 5]
            },
            'Decision Tree': {
                'max_depth': [3, 5, 10, 15, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            },
            'K-Nearest Neighbors': {
                'n_neighbors': [3, 5, 7, 10, 15],
                'weights': ['uniform', 'distance'],
                'p': [1, 2]
            }
        }
        
        # Add XGBoost parameters if available
        if XGBOOST_AVAILABLE:
            param_grids['XGBoost'] = {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7],
                'min_child_weight': [1, 3, 5]
            }
        
        # Add LightGBM parameters if available
        if LIGHTGBM_AVAILABLE:
            param_grids['LightGBM'] = {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7],
                'num_leaves': [15, 31, 63]
            }
        
        if model_name in param_grids:
            # Get base model
            models = get_all_models()
            base_model = models[model_name]
            
            # Perform search
            if search_type == 'random':
                search = RandomizedSearchCV(
                    base_model,
                    param_grids[model_name],
                    n_iter=n_iter,
                    cv=3,
                    scoring='r2',
                    n_jobs=-1,
                    random_state=42
                )
            else:  # grid search
                search = GridSearchCV(
                    base_model,
                    param_grids[model_name],
                    cv=3,
                    scoring='r2',
                    n_jobs=-1
                )
            
            search.fit(X_train, y_train)
            
            return search.best_estimator_, search.best_params_, search.best_score_, search.cv_results_
        
        else:
            # Return default model if no tuning available
            models = get_all_models()
            model = models[model_name]
            model.fit(X_train, y_train)
            score = r2_score(y_val, model.predict(X_val))
            
            return model, {}, score, None
    
    except Exception as e:
        raise Exception(f"Error tuning hyperparameters: {str(e)}")

def ensemble_predictions(models, X, weights=None):
    """
    Create ensemble predictions from multiple models
    
    Args:
        models: List of trained models
        X: Input features
        weights: Optional weights for models
        
    Returns:
        np.array: Ensemble predictions
    """
    try:
        predictions = []
        
        for model in models:
            pred = model.predict(X)
            predictions.append(pred)
        
        predictions = np.array(predictions)
        
        if weights is None:
            # Equal weights
            ensemble_pred = np.mean(predictions, axis=0)
        else:
            # Weighted average
            weights = np.array(weights)
            ensemble_pred = np.average(predictions, axis=0, weights=weights)
        
        return ensemble_pred
    
    except Exception as e:
        raise Exception(f"Error creating ensemble predictions: {str(e)}")

def get_model_complexity(model):
    """
    Get a measure of model complexity
    
    Args:
        model: Trained ML model
        
    Returns:
        dict: Complexity measures
    """
    complexity = {}
    
    try:
        # Tree-based models
        if hasattr(model, 'tree_'):
            complexity['n_nodes'] = model.tree_.node_count
            complexity['max_depth'] = model.tree_.max_depth
        elif hasattr(model, 'estimators_'):
            if hasattr(model.estimators_[0], 'tree_'):
                avg_nodes = np.mean([est.tree_.node_count for est in model.estimators_])
                avg_depth = np.mean([est.tree_.max_depth for est in model.estimators_])
                complexity['avg_nodes'] = avg_nodes
                complexity['avg_depth'] = avg_depth
                complexity['n_estimators'] = len(model.estimators_)
        
        # Linear models
        elif hasattr(model, 'coef_'):
            complexity['n_features'] = len(model.coef_)
            complexity['l1_norm'] = np.sum(np.abs(model.coef_))
            complexity['l2_norm'] = np.sum(model.coef_ ** 2)
        
        # SVM
        elif hasattr(model, 'support_vectors_'):
            complexity['n_support_vectors'] = len(model.support_vectors_)
        
        # KNN
        elif hasattr(model, 'n_neighbors'):
            complexity['n_neighbors'] = model.n_neighbors
        
        return complexity
    
    except Exception as e:
        print(f"Error calculating model complexity: {str(e)}")
        return {}

def compare_models(models_dict, X_test, y_test):
    """
    Compare multiple trained models on the same test set
    
    Args:
        models_dict: Dictionary of model_name -> trained_model
        X_test: Test features
        y_test: Test targets
        
    Returns:
        pd.DataFrame: Comparison results
    """
    try:
        comparison_results = []
        
        for model_name, model in models_dict.items():
            try:
                # Evaluate model
                metrics = evaluate_model(model, X_test, y_test)
                
                # Get complexity
                complexity = get_model_complexity(model)
                
                result = {
                    'Model': model_name,
                    'R²': metrics['r2'],
                    'RMSE': metrics['rmse'],
                    'MAE': metrics['mae'],
                    'MAPE': metrics['mape']
                }
                
                # Add complexity measures
                result.update(complexity)
                
                comparison_results.append(result)
            
            except Exception as e:
                print(f"Error evaluating {model_name}: {str(e)}")
                continue
        
        comparison_df = pd.DataFrame(comparison_results)
        return comparison_df.sort_values('R²', ascending=False)
    
    except Exception as e:
        raise Exception(f"Error comparing models: {str(e)}")

def categorize_gdp_growth(gdp_values, low_threshold=0, high_threshold=5):
    """
    Categorize GDP growth values into Low/Medium/High categories
    
    Args:
        gdp_values: Array of GDP growth values
        low_threshold: Threshold for low category (default: 0)
        high_threshold: Threshold for high category (default: 5)
        
    Returns:
        np.array: Categorical labels (0=Low, 1=Medium, 2=High)
    """
    categories = np.zeros(len(gdp_values), dtype=int)
    categories[gdp_values < low_threshold] = 0  # Low
    categories[(gdp_values >= low_threshold) & (gdp_values < high_threshold)] = 1  # Medium
    categories[gdp_values >= high_threshold] = 2  # High
    
    return categories

def get_category_label(category_num):
    """
    Convert category number to label
    
    Args:
        category_num: Category number (0, 1, or 2)
        
    Returns:
        str: Category label
    """
    labels = {0: 'Low (<0%)', 1: 'Medium (0-5%)', 2: 'High (>5%)'}
    return labels.get(category_num, 'Unknown')

def get_all_classification_models():
    """
    Get dictionary of all available classification models
    
    Returns:
        dict: Dictionary mapping model names to classifier instances
    """
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
        'AdaBoost': AdaBoostClassifier(n_estimators=100, random_state=42),
        'Support Vector Classifier': SVC(kernel='rbf', C=1.0, random_state=42, probability=True),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
        'Naive Bayes': GaussianNB()
    }
    
    # Add XGBoost Classifier if available
    if XGBOOST_AVAILABLE:
        models['XGBoost'] = xgb.XGBClassifier(
            n_estimators=100,
            random_state=42,
            max_depth=6,
            learning_rate=0.1,
            eval_metric='mlogloss'
        )
    
    # Add LightGBM Classifier if available
    if LIGHTGBM_AVAILABLE:
        models['LightGBM'] = lgb.LGBMClassifier(
            n_estimators=100,
            random_state=42,
            max_depth=6,
            learning_rate=0.1,
            verbose=-1
        )
    
    # Add CatBoost Classifier if available
    if CATBOOST_AVAILABLE:
        models['CatBoost'] = cb.CatBoostClassifier(
            iterations=100,
            random_state=42,
            depth=6,
            learning_rate=0.1,
            verbose=False
        )
    
    return models

def evaluate_classification_model(model, X_test, y_test):
    """
    Evaluate a trained classification model on test data
    
    Args:
        model: Trained classification model
        X_test: Test features
        y_test: Test targets (categorical)
        
    Returns:
        dict: Dictionary containing evaluation metrics
    """
    try:
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        
        # Handle multi-class metrics
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        # Confusion matrix
        conf_matrix = confusion_matrix(y_test, y_pred)
        
        # Classification report
        class_report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': conf_matrix,
            'classification_report': class_report,
            'n_samples': len(y_test)
        }
        
        return metrics
    
    except Exception as e:
        raise Exception(f"Error evaluating classification model: {str(e)}")

def compare_classification_models(models_dict, X_test, y_test):
    """
    Compare multiple trained classification models on the same test set
    
    Args:
        models_dict: Dictionary of model_name -> trained_model
        X_test: Test features
        y_test: Test targets
        
    Returns:
        pd.DataFrame: Comparison results
    """
    try:
        comparison_results = []
        
        for model_name, model in models_dict.items():
            try:
                # Evaluate model
                metrics = evaluate_classification_model(model, X_test, y_test)
                
                result = {
                    'Model': model_name,
                    'Accuracy': metrics['accuracy'],
                    'Precision': metrics['precision'],
                    'Recall': metrics['recall'],
                    'F1 Score': metrics['f1_score']
                }
                
                comparison_results.append(result)
            
            except Exception as e:
                print(f"Error evaluating {model_name}: {str(e)}")
                continue
        
        comparison_df = pd.DataFrame(comparison_results)
        return comparison_df.sort_values('Accuracy', ascending=False)
    
    except Exception as e:
        raise Exception(f"Error comparing classification models: {str(e)}")
