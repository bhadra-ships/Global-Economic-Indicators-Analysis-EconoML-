import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import streamlit as st
import os

def load_and_preprocess_data():
    """
    Load and preprocess the economic indicators dataset
    
    Returns:
        pd.DataFrame: Cleaned and preprocessed dataset
    """
    try:
        # Try to load the dataset
        data_path = "data/economic_indicators_dataset_2010_2023.csv"
        
        if not os.path.exists(data_path):
            st.error(f"Dataset not found at {data_path}")
            return None
        
        # Load the dataset
        df = pd.read_csv(data_path)
        
        # Basic data cleaning
        df = clean_data(df)
        
        return df
    
    except Exception as e:
        st.error(f"Error loading dataset: {str(e)}")
        return None

def clean_data(df):
    """
    Clean the dataset by handling missing values, duplicates, and data types
    
    Args:
        df (pd.DataFrame): Raw dataset
        
    Returns:
        pd.DataFrame: Cleaned dataset
    """
    # Make a copy to avoid modifying original
    df_clean = df.copy()
    
    # Convert Date to datetime if it exists
    if 'Date' in df_clean.columns:
        df_clean['Date'] = pd.to_datetime(df_clean['Date'], errors='coerce')
        
        # Extract year if not already present
        if 'Year' not in df_clean.columns:
            df_clean['Year'] = df_clean['Date'].dt.year
    
    # Identify numeric columns
    numeric_columns = df_clean.select_dtypes(include=[np.number]).columns.tolist()
    
    # Handle missing values in numeric columns
    for col in numeric_columns:
        if df_clean[col].isnull().sum() > 0:
            # Use median imputation for numeric columns
            median_value = df_clean[col].median()
            df_clean[col].fillna(median_value, inplace=True)
    
    # Handle missing values in categorical columns
    categorical_columns = df_clean.select_dtypes(include=['object']).columns.tolist()
    for col in categorical_columns:
        if col not in ['Date']:  # Don't fill Date column
            df_clean[col].fillna('Unknown', inplace=True)
    
    # Remove duplicates
    df_clean = df_clean.drop_duplicates()
    
    # Remove rows where all numeric values are zero or missing
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
    df_clean = df_clean[~(df_clean[numeric_cols] == 0).all(axis=1)]
    
    # Basic outlier detection and capping (using IQR method)
    for col in numeric_columns:
        Q1 = df_clean[col].quantile(0.25)
        Q3 = df_clean[col].quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 3 * IQR  # More lenient than 1.5 * IQR
        upper_bound = Q3 + 3 * IQR
        
        # Cap outliers instead of removing them
        df_clean[col] = np.clip(df_clean[col], lower_bound, upper_bound)
    
    return df_clean

def prepare_features_target(df, feature_columns, target_column):
    """
    Prepare features and target for machine learning
    
    Args:
        df (pd.DataFrame): Dataset
        feature_columns (list): List of feature column names
        target_column (str): Target column name
        
    Returns:
        tuple: (X, y, feature_names, scaler)
    """
    try:
        # Select features and target
        X = df[feature_columns].copy()
        y = df[target_column].copy()
        
        # Remove any remaining missing values
        mask = ~(X.isnull().any(axis=1) | y.isnull())
        X = X[mask]
        y = y[mask]
        
        if len(X) == 0:
            raise ValueError("No valid samples after removing missing values")
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        return X_scaled, y.values, feature_columns, scaler
    
    except Exception as e:
        raise Exception(f"Error preparing features and target: {str(e)}")

def encode_categorical_features(df, categorical_columns):
    """
    Encode categorical features using Label Encoding
    
    Args:
        df (pd.DataFrame): Dataset
        categorical_columns (list): List of categorical column names
        
    Returns:
        tuple: (encoded_df, encoders)
    """
    df_encoded = df.copy()
    encoders = {}
    
    for col in categorical_columns:
        if col in df_encoded.columns:
            le = LabelEncoder()
            df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
            encoders[col] = le
    
    return df_encoded, encoders

def create_time_based_features(df):
    """
    Create time-based features from date column
    
    Args:
        df (pd.DataFrame): Dataset with Date column
        
    Returns:
        pd.DataFrame: Dataset with additional time-based features
    """
    df_time = df.copy()
    
    if 'Date' in df_time.columns:
        df_time['Date'] = pd.to_datetime(df_time['Date'])
        
        # Extract time-based features
        df_time['Year'] = df_time['Date'].dt.year
        df_time['Month'] = df_time['Date'].dt.month
        df_time['Quarter'] = df_time['Date'].dt.quarter
        df_time['DayOfYear'] = df_time['Date'].dt.dayofyear
        
        # Create cyclical features for month
        df_time['Month_sin'] = np.sin(2 * np.pi * df_time['Month'] / 12)
        df_time['Month_cos'] = np.cos(2 * np.pi * df_time['Month'] / 12)
    
    return df_time

def create_lag_features(df, columns, lags=[1, 2, 3]):
    """
    Create lagged features for time series analysis
    
    Args:
        df (pd.DataFrame): Dataset sorted by time
        columns (list): Columns to create lags for
        lags (list): List of lag periods
        
    Returns:
        pd.DataFrame: Dataset with lag features
    """
    df_lag = df.copy()
    
    for col in columns:
        if col in df_lag.columns:
            for lag in lags:
                df_lag[f'{col}_lag_{lag}'] = df_lag[col].shift(lag)
    
    # Remove rows with NaN values created by lagging
    df_lag = df_lag.dropna()
    
    return df_lag

def split_data_by_time(df, test_size=0.2, time_column='Date'):
    """
    Split data maintaining temporal order
    
    Args:
        df (pd.DataFrame): Dataset
        test_size (float): Proportion of data for testing
        time_column (str): Column to use for temporal splitting
        
    Returns:
        tuple: (train_df, test_df)
    """
    if time_column not in df.columns:
        # Fallback to random split
        return train_test_split(df, test_size=test_size, random_state=42)
    
    # Sort by time
    df_sorted = df.sort_values(time_column)
    
    # Calculate split point
    split_idx = int(len(df_sorted) * (1 - test_size))
    
    train_df = df_sorted.iloc[:split_idx]
    test_df = df_sorted.iloc[split_idx:]
    
    return train_df, test_df

def get_feature_statistics(df):
    """
    Get comprehensive statistics for all features
    
    Args:
        df (pd.DataFrame): Dataset
        
    Returns:
        pd.DataFrame: Feature statistics
    """
    stats = []
    
    for col in df.columns:
        if df[col].dtype in ['int64', 'float64']:
            stats.append({
                'Feature': col,
                'Type': 'Numeric',
                'Missing': df[col].isnull().sum(),
                'Missing_Pct': (df[col].isnull().sum() / len(df)) * 100,
                'Mean': df[col].mean(),
                'Std': df[col].std(),
                'Min': df[col].min(),
                'Max': df[col].max(),
                'Unique_Values': df[col].nunique()
            })
        else:
            stats.append({
                'Feature': col,
                'Type': 'Categorical',
                'Missing': df[col].isnull().sum(),
                'Missing_Pct': (df[col].isnull().sum() / len(df)) * 100,
                'Mean': None,
                'Std': None,
                'Min': None,
                'Max': None,
                'Unique_Values': df[col].nunique()
            })
    
    return pd.DataFrame(stats)

def detect_outliers(df, method='iqr', threshold=1.5):
    """
    Detect outliers in numeric columns
    
    Args:
        df (pd.DataFrame): Dataset
        method (str): Method to use ('iqr', 'zscore')
        threshold (float): Threshold for outlier detection
        
    Returns:
        dict: Dictionary with outlier information for each column
    """
    outliers_info = {}
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    
    for col in numeric_columns:
        if method == 'iqr':
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            
            outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
            
        elif method == 'zscore':
            z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
            outliers = df[z_scores > threshold]
        
        outliers_info[col] = {
            'count': len(outliers),
            'percentage': (len(outliers) / len(df)) * 100,
            'indices': outliers.index.tolist()
        }
    
    return outliers_info

@st.cache_data
def load_cached_data():
    """
    Cached version of data loading for better performance
    """
    return load_and_preprocess_data()

def validate_data(df):
    """
    Validate the dataset for common issues
    
    Args:
        df (pd.DataFrame): Dataset to validate
        
    Returns:
        dict: Validation results
    """
    validation_results = {
        'is_valid': True,
        'issues': [],
        'warnings': [],
        'info': []
    }
    
    # Check if dataset is empty
    if len(df) == 0:
        validation_results['is_valid'] = False
        validation_results['issues'].append("Dataset is empty")
        return validation_results
    
    # Check for required columns
    required_columns = ['Country', 'GDP Growth Rate (%)', 'Inflation Rate (%)']
    missing_required = [col for col in required_columns if col not in df.columns]
    
    if missing_required:
        validation_results['is_valid'] = False
        validation_results['issues'].append(f"Missing required columns: {missing_required}")
    
    # Check data types
    numeric_columns = ['GDP Growth Rate (%)', 'Inflation Rate (%)', 'Unemployment Rate (%)', 'Interest Rate (%)']
    for col in numeric_columns:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            validation_results['warnings'].append(f"Column '{col}' should be numeric")
    
    # Check for excessive missing values
    missing_threshold = 0.5  # 50%
    for col in df.columns:
        missing_pct = df[col].isnull().sum() / len(df)
        if missing_pct > missing_threshold:
            validation_results['warnings'].append(f"Column '{col}' has {missing_pct:.1%} missing values")
    
    # Check date range
    if 'Date' in df.columns:
        try:
            dates = pd.to_datetime(df['Date'])
            date_range = dates.max() - dates.min()
            validation_results['info'].append(f"Date range: {dates.min().date()} to {dates.max().date()} ({date_range.days} days)")
        except:
            validation_results['warnings'].append("Date column could not be parsed")
    
    # Check number of countries
    if 'Country' in df.columns:
        country_count = df['Country'].nunique()
        validation_results['info'].append(f"Number of countries: {country_count}")
        
        if country_count < 2:
            validation_results['warnings'].append("Dataset contains data for fewer than 2 countries")
    
    return validation_results
