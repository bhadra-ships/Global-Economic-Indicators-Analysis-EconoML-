import numpy as np
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression, RFE
from sklearn.ensemble import RandomForestRegressor
from itertools import combinations

def create_polynomial_features(X, feature_names, degree=2, include_bias=False):
    """
    Create polynomial features up to a specified degree
    
    Args:
        X: Feature matrix (numpy array or DataFrame)
        feature_names: List of feature names
        degree: Polynomial degree (default: 2)
        include_bias: Whether to include bias column (default: False)
        
    Returns:
        tuple: (X_poly, poly_feature_names, poly_transformer)
    """
    try:
        poly = PolynomialFeatures(degree=degree, include_bias=include_bias)
        X_poly = poly.fit_transform(X)
        
        # Generate feature names
        poly_feature_names = poly.get_feature_names_out(feature_names)
        
        return X_poly, poly_feature_names.tolist(), poly
    
    except Exception as e:
        raise Exception(f"Error creating polynomial features: {str(e)}")

def create_interaction_features(df, feature_list, interaction_type='multiply'):
    """
    Create interaction features between specified features
    
    Args:
        df: DataFrame containing features
        feature_list: List of features to create interactions from
        interaction_type: Type of interaction ('multiply', 'add', 'divide', 'subtract')
        
    Returns:
        pd.DataFrame: DataFrame with original and interaction features
    """
    try:
        df_result = df.copy()
        interaction_names = []
        
        # Create pairwise interactions
        for feat1, feat2 in combinations(feature_list, 2):
            if interaction_type == 'multiply':
                new_feature = f"{feat1}_x_{feat2}"
                df_result[new_feature] = df[feat1] * df[feat2]
            elif interaction_type == 'add':
                new_feature = f"{feat1}_plus_{feat2}"
                df_result[new_feature] = df[feat1] + df[feat2]
            elif interaction_type == 'divide':
                new_feature = f"{feat1}_div_{feat2}"
                # Avoid division by zero
                df_result[new_feature] = df[feat1] / (df[feat2] + 1e-8)
            elif interaction_type == 'subtract':
                new_feature = f"{feat1}_minus_{feat2}"
                df_result[new_feature] = df[feat1] - df[feat2]
            
            interaction_names.append(new_feature)
        
        return df_result, interaction_names
    
    except Exception as e:
        raise Exception(f"Error creating interaction features: {str(e)}")

def create_lag_features(df, feature_cols, lag_periods=[1, 2, 3], group_col=None):
    """
    Create lag features for time series data
    
    Args:
        df: DataFrame containing time series data
        feature_cols: List of feature columns to create lags for
        lag_periods: List of lag periods (default: [1, 2, 3])
        group_col: Column to group by (e.g., 'Country' for multiple series)
        
    Returns:
        tuple: (df_with_lags, lag_feature_names)
    """
    try:
        df_result = df.copy()
        lag_feature_names = []
        
        for feature in feature_cols:
            for lag in lag_periods:
                lag_col_name = f"{feature}_lag_{lag}"
                
                if group_col is not None:
                    # Create lags within each group
                    df_result[lag_col_name] = df_result.groupby(group_col)[feature].shift(lag)
                else:
                    # Create lags for entire series
                    df_result[lag_col_name] = df_result[feature].shift(lag)
                
                lag_feature_names.append(lag_col_name)
        
        # Drop rows with NaN values created by lagging
        df_result = df_result.dropna()
        
        return df_result, lag_feature_names
    
    except Exception as e:
        raise Exception(f"Error creating lag features: {str(e)}")

def create_rolling_features(df, feature_cols, window_sizes=[3, 6, 12], 
                           stats=['mean', 'std', 'min', 'max'], group_col=None):
    """
    Create rolling window statistics features
    
    Args:
        df: DataFrame containing time series data
        feature_cols: List of feature columns to create rolling stats for
        window_sizes: List of window sizes (default: [3, 6, 12])
        stats: List of statistics to compute (default: ['mean', 'std', 'min', 'max'])
        group_col: Column to group by (e.g., 'Country')
        
    Returns:
        tuple: (df_with_rolling, rolling_feature_names)
    """
    try:
        df_result = df.copy()
        rolling_feature_names = []
        
        for feature in feature_cols:
            for window in window_sizes:
                for stat in stats:
                    rolling_col_name = f"{feature}_rolling_{window}_{stat}"
                    
                    if group_col is not None:
                        # Compute rolling stats within each group
                        if stat == 'mean':
                            df_result[rolling_col_name] = df_result.groupby(group_col)[feature].transform(
                                lambda x: x.rolling(window=window, min_periods=1).mean()
                            )
                        elif stat == 'std':
                            df_result[rolling_col_name] = df_result.groupby(group_col)[feature].transform(
                                lambda x: x.rolling(window=window, min_periods=1).std()
                            )
                        elif stat == 'min':
                            df_result[rolling_col_name] = df_result.groupby(group_col)[feature].transform(
                                lambda x: x.rolling(window=window, min_periods=1).min()
                            )
                        elif stat == 'max':
                            df_result[rolling_col_name] = df_result.groupby(group_col)[feature].transform(
                                lambda x: x.rolling(window=window, min_periods=1).max()
                            )
                    else:
                        # Compute rolling stats for entire series
                        if stat == 'mean':
                            df_result[rolling_col_name] = df_result[feature].rolling(
                                window=window, min_periods=1
                            ).mean()
                        elif stat == 'std':
                            df_result[rolling_col_name] = df_result[feature].rolling(
                                window=window, min_periods=1
                            ).std()
                        elif stat == 'min':
                            df_result[rolling_col_name] = df_result[feature].rolling(
                                window=window, min_periods=1
                            ).min()
                        elif stat == 'max':
                            df_result[rolling_col_name] = df_result[feature].rolling(
                                window=window, min_periods=1
                            ).max()
                    
                    rolling_feature_names.append(rolling_col_name)
        
        # Fill NaN values with 0 or forward fill
        df_result = df_result.fillna(method='ffill').fillna(0)
        
        return df_result, rolling_feature_names
    
    except Exception as e:
        raise Exception(f"Error creating rolling features: {str(e)}")

def create_date_features(df, date_col='Date'):
    """
    Extract date-based features from datetime column
    
    Args:
        df: DataFrame with datetime column
        date_col: Name of datetime column (default: 'Date')
        
    Returns:
        tuple: (df_with_date_features, date_feature_names)
    """
    try:
        df_result = df.copy()
        date_feature_names = []
        
        # Convert to datetime if not already
        if not pd.api.types.is_datetime64_any_dtype(df_result[date_col]):
            df_result[date_col] = pd.to_datetime(df_result[date_col])
        
        # Extract features
        df_result['Year'] = df_result[date_col].dt.year
        df_result['Month'] = df_result[date_col].dt.month
        df_result['Quarter'] = df_result[date_col].dt.quarter
        df_result['DayOfYear'] = df_result[date_col].dt.dayofyear
        df_result['WeekOfYear'] = df_result[date_col].dt.isocalendar().week
        
        date_feature_names = ['Year', 'Month', 'Quarter', 'DayOfYear', 'WeekOfYear']
        
        return df_result, date_feature_names
    
    except Exception as e:
        raise Exception(f"Error creating date features: {str(e)}")

def select_k_best_features(X, y, feature_names, k=10, score_func=f_regression):
    """
    Select k best features using statistical tests
    
    Args:
        X: Feature matrix
        y: Target variable
        feature_names: List of feature names
        k: Number of features to select
        score_func: Scoring function (default: f_regression)
        
    Returns:
        tuple: (selected_features_indices, selected_feature_names, scores)
    """
    try:
        selector = SelectKBest(score_func=score_func, k=min(k, len(feature_names)))
        selector.fit(X, y)
        
        # Get selected feature indices
        selected_indices = selector.get_support(indices=True)
        selected_features = [feature_names[i] for i in selected_indices]
        
        # Get scores for all features
        scores = pd.DataFrame({
            'feature': feature_names,
            'score': selector.scores_
        }).sort_values('score', ascending=False)
        
        return selected_indices, selected_features, scores
    
    except Exception as e:
        raise Exception(f"Error selecting k best features: {str(e)}")

def select_features_rfe(X, y, feature_names, n_features=10, estimator=None):
    """
    Select features using Recursive Feature Elimination
    
    Args:
        X: Feature matrix
        y: Target variable
        feature_names: List of feature names
        n_features: Number of features to select
        estimator: Base estimator (default: RandomForestRegressor)
        
    Returns:
        tuple: (selected_features_indices, selected_feature_names, rankings)
    """
    try:
        if estimator is None:
            estimator = RandomForestRegressor(n_estimators=50, random_state=42)
        
        rfe = RFE(estimator=estimator, n_features_to_select=min(n_features, len(feature_names)))
        rfe.fit(X, y)
        
        # Get selected feature indices
        selected_indices = rfe.get_support(indices=True)
        selected_features = [feature_names[i] for i in selected_indices]
        
        # Get rankings
        rankings = pd.DataFrame({
            'feature': feature_names,
            'ranking': rfe.ranking_
        }).sort_values('ranking')
        
        return selected_indices, selected_features, rankings
    
    except Exception as e:
        raise Exception(f"Error in RFE feature selection: {str(e)}")

def create_ratio_features(df, numerator_cols, denominator_cols):
    """
    Create ratio features between pairs of columns
    
    Args:
        df: DataFrame
        numerator_cols: List of numerator columns
        denominator_cols: List of denominator columns
        
    Returns:
        tuple: (df_with_ratios, ratio_feature_names)
    """
    try:
        df_result = df.copy()
        ratio_feature_names = []
        
        for num_col in numerator_cols:
            for denom_col in denominator_cols:
                if num_col != denom_col:
                    ratio_col_name = f"{num_col}_to_{denom_col}_ratio"
                    # Avoid division by zero
                    df_result[ratio_col_name] = df_result[num_col] / (df_result[denom_col] + 1e-8)
                    ratio_feature_names.append(ratio_col_name)
        
        return df_result, ratio_feature_names
    
    except Exception as e:
        raise Exception(f"Error creating ratio features: {str(e)}")

def create_log_features(df, feature_cols, handle_negative='abs'):
    """
    Create log-transformed features
    
    Args:
        df: DataFrame
        feature_cols: List of features to log-transform
        handle_negative: How to handle negative values ('abs', 'shift', 'skip')
        
    Returns:
        tuple: (df_with_log_features, log_feature_names)
    """
    try:
        df_result = df.copy()
        log_feature_names = []
        
        for feature in feature_cols:
            log_col_name = f"{feature}_log"
            
            if handle_negative == 'abs':
                # Take log of absolute value and preserve sign
                df_result[log_col_name] = np.sign(df_result[feature]) * np.log1p(np.abs(df_result[feature]))
            elif handle_negative == 'shift':
                # Shift to make all values positive
                min_val = df_result[feature].min()
                if min_val < 0:
                    shift = abs(min_val) + 1
                    df_result[log_col_name] = np.log1p(df_result[feature] + shift)
                else:
                    df_result[log_col_name] = np.log1p(df_result[feature])
            elif handle_negative == 'skip':
                # Only log positive values, set negative to NaN
                df_result[log_col_name] = np.where(
                    df_result[feature] > 0,
                    np.log1p(df_result[feature]),
                    np.nan
                )
            
            log_feature_names.append(log_col_name)
        
        return df_result, log_feature_names
    
    except Exception as e:
        raise Exception(f"Error creating log features: {str(e)}")

def create_binned_features(df, feature_cols, n_bins=5, strategy='quantile'):
    """
    Create binned/discretized versions of continuous features
    
    Args:
        df: DataFrame
        feature_cols: List of features to bin
        n_bins: Number of bins (default: 5)
        strategy: Binning strategy ('quantile', 'uniform', 'kmeans')
        
    Returns:
        tuple: (df_with_binned_features, binned_feature_names)
    """
    try:
        from sklearn.preprocessing import KBinsDiscretizer
        
        df_result = df.copy()
        binned_feature_names = []
        
        for feature in feature_cols:
            binned_col_name = f"{feature}_binned"
            
            # Create binner
            binner = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy=strategy)
            
            # Fit and transform
            df_result[binned_col_name] = binner.fit_transform(
                df_result[[feature]]
            ).flatten()
            
            binned_feature_names.append(binned_col_name)
        
        return df_result, binned_feature_names
    
    except Exception as e:
        raise Exception(f"Error creating binned features: {str(e)}")

def get_feature_engineering_summary(original_features, engineered_df):
    """
    Get summary of feature engineering operations
    
    Args:
        original_features: List of original feature names
        engineered_df: DataFrame after feature engineering
        
    Returns:
        dict: Summary statistics
    """
    try:
        new_features = [col for col in engineered_df.columns if col not in original_features]
        
        summary = {
            'original_feature_count': len(original_features),
            'new_feature_count': len(new_features),
            'total_feature_count': len(engineered_df.columns),
            'new_features': new_features,
            'feature_expansion_ratio': len(engineered_df.columns) / len(original_features)
        }
        
        return summary
    
    except Exception as e:
        raise Exception(f"Error creating feature engineering summary: {str(e)}")
