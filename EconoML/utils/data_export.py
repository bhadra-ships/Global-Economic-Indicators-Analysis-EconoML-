import pandas as pd
import json
import io
from datetime import datetime

def export_to_csv(df, filename=None):
    """
    Export DataFrame to CSV format
    
    Args:
        df: DataFrame to export
        filename: Optional filename (auto-generated if not provided)
        
    Returns:
        tuple: (csv_string, filename)
    """
    try:
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"data_export_{timestamp}.csv"
        
        csv_string = df.to_csv(index=False)
        
        return csv_string, filename
    
    except Exception as e:
        raise Exception(f"Error exporting to CSV: {str(e)}")

def export_to_excel(df, filename=None, sheet_name='Data'):
    """
    Export DataFrame to Excel format
    
    Args:
        df: DataFrame to export
        filename: Optional filename (auto-generated if not provided)
        sheet_name: Name of the Excel sheet
        
    Returns:
        tuple: (excel_bytes, filename)
    """
    try:
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"data_export_{timestamp}.xlsx"
        
        # Create Excel file in memory
        output = io.BytesIO()
        
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            df.to_excel(writer, index=False, sheet_name=sheet_name)
        
        excel_bytes = output.getvalue()
        
        return excel_bytes, filename
    
    except Exception as e:
        raise Exception(f"Error exporting to Excel: {str(e)}")

def export_to_json(df, filename=None, orient='records', indent=2):
    """
    Export DataFrame to JSON format
    
    Args:
        df: DataFrame to export
        filename: Optional filename (auto-generated if not provided)
        orient: JSON orientation ('records', 'index', 'columns', 'values')
        indent: JSON indentation
        
    Returns:
        tuple: (json_string, filename)
    """
    try:
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"data_export_{timestamp}.json"
        
        json_string = df.to_json(orient=orient, indent=indent)
        
        return json_string, filename
    
    except Exception as e:
        raise Exception(f"Error exporting to JSON: {str(e)}")

def export_multiple_sheets_excel(dataframes_dict, filename=None):
    """
    Export multiple DataFrames to a single Excel file with multiple sheets
    
    Args:
        dataframes_dict: Dictionary mapping sheet names to DataFrames
        filename: Optional filename (auto-generated if not provided)
        
    Returns:
        tuple: (excel_bytes, filename)
    """
    try:
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"data_export_multi_{timestamp}.xlsx"
        
        # Create Excel file in memory
        output = io.BytesIO()
        
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            for sheet_name, df in dataframes_dict.items():
                df.to_excel(writer, index=False, sheet_name=sheet_name)
        
        excel_bytes = output.getvalue()
        
        return excel_bytes, filename
    
    except Exception as e:
        raise Exception(f"Error exporting to multi-sheet Excel: {str(e)}")

def create_export_summary(df):
    """
    Create a summary dictionary for exported data
    
    Args:
        df: DataFrame
        
    Returns:
        dict: Summary information
    """
    summary = {
        'export_timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'total_rows': len(df),
        'total_columns': len(df.columns),
        'columns': df.columns.tolist(),
        'dtypes': df.dtypes.astype(str).to_dict(),
        'memory_usage_mb': df.memory_usage(deep=True).sum() / (1024 * 1024)
    }
    
    return summary
