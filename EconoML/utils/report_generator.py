import os
import io
import base64
from datetime import datetime
import pandas as pd
import numpy as np

# Import ReportLab with error handling
try:
    from reportlab.lib.pagesizes import letter, A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.lib.colors import HexColor
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image
    from reportlab.platypus.flowables import HRFlowable
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
    from reportlab.lib import colors
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False

def generate_pdf_report(report_data):
    """
    Generate PDF report using ReportLab
    
    Args:
        report_data (dict): Report configuration and data
        
    Returns:
        bytes: PDF report as bytes buffer
    """
    if not REPORTLAB_AVAILABLE:
        return generate_simple_text_report(report_data)
    
    try:
        # Create a bytes buffer for the PDF
        buffer = io.BytesIO()
        
        # Create the PDF document
        doc = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            rightMargin=72,
            leftMargin=72,
            topMargin=72,
            bottomMargin=72
        )
        
        # Get styles
        styles = getSampleStyleSheet()
        
        # Custom styles
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            spaceAfter=30,
            alignment=TA_CENTER,
            textColor=HexColor('#2E86AB')
        )
        
        heading_style = ParagraphStyle(
            'CustomHeading',
            parent=styles['Heading2'],
            fontSize=16,
            spaceAfter=12,
            textColor=HexColor('#A23B72')
        )
        
        # Story elements
        story = []
        
        # Title page
        story.extend(_create_title_page(report_data, title_style, styles))
        story.append(PageBreak())
        
        # Executive summary
        story.extend(_create_executive_summary(report_data, heading_style, styles))
        
        # Dataset overview
        if report_data.get('dataset') is not None:
            story.extend(_create_dataset_overview(report_data, heading_style, styles))
        
        # Model performance
        if report_data.get('models'):
            story.extend(_create_model_performance_section(report_data, heading_style, styles))
        
        # Predictions summary
        if report_data.get('predictions'):
            story.extend(_create_predictions_section(report_data, heading_style, styles))
        
        # Methodology (if requested)
        if report_data.get('include_methodology', True):
            story.extend(_create_methodology_section(report_data, heading_style, styles))
        
        # Conclusions
        story.extend(_create_conclusions_section(report_data, heading_style, styles))
        
        # Build PDF
        doc.build(story)
        
        # Get the value from the buffer
        pdf_bytes = buffer.getvalue()
        buffer.close()
        
        return pdf_bytes
    
    except Exception as e:
        print(f"Error generating PDF report: {str(e)}")
        return None

def _create_title_page(report_data, title_style, styles):
    """Create title page elements"""
    elements = []
    
    # Title
    elements.append(Paragraph(report_data.get('title', 'Economic Analysis Report'), title_style))
    elements.append(Spacer(1, 0.5*inch))
    
    # Report metadata
    metadata_data = [
        ['Author:', report_data.get('author', 'Data Science Team')],
        ['Organization:', report_data.get('organization', 'Economic Research Institute')],
        ['Date:', report_data.get('date', datetime.now().strftime('%Y-%m-%d'))],
        ['Report Type:', report_data.get('report_type', 'Comprehensive Analysis')]
    ]
    
    metadata_table = Table(metadata_data, colWidths=[2*inch, 3*inch])
    metadata_table.setStyle(TableStyle([
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 12),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
    ]))
    
    elements.append(metadata_table)
    elements.append(Spacer(1, 1*inch))
    
    # Abstract
    abstract_text = """
    This report presents a comprehensive analysis of global economic indicators using 
    machine learning techniques. The analysis covers GDP growth, inflation rates, 
    unemployment, and interest rates across multiple countries and time periods.
    """
    
    elements.append(Paragraph("Abstract", styles['Heading2']))
    elements.append(Paragraph(abstract_text, styles['Normal']))
    
    return elements

def _create_executive_summary(report_data, heading_style, styles):
    """Create executive summary section"""
    elements = []
    
    elements.append(Paragraph("Executive Summary", heading_style))
    elements.append(HRFlowable(width="100%", thickness=1, color=colors.grey))
    elements.append(Spacer(1, 12))
    
    # Key findings
    summary_text = "This economic analysis provides insights into global economic trends and relationships between key indicators."
    
    if report_data.get('models'):
        models_count = len(report_data['models'])
        summary_text += f" A total of {models_count} machine learning models were trained and evaluated."
        
        # Find best performing model
        best_model = None
        best_r2 = -1
        
        for model_name, model_info in report_data['models'].items():
            if model_info['metrics']['r2'] > best_r2:
                best_r2 = model_info['metrics']['r2']
                best_model = model_name
        
        if best_model:
            summary_text += f" The best performing model was {best_model.split('_')[0]} with an R² score of {best_r2:.3f}."
    
    if report_data.get('predictions'):
        pred_count = len(report_data['predictions'])
        summary_text += f" {pred_count} predictions were made and analyzed."
    
    elements.append(Paragraph(summary_text, styles['Normal']))
    elements.append(Spacer(1, 24))
    
    return elements

def _create_dataset_overview(report_data, heading_style, styles):
    """Create dataset overview section"""
    elements = []
    df = report_data['dataset']
    
    elements.append(Paragraph("Dataset Overview", heading_style))
    elements.append(HRFlowable(width="100%", thickness=1, color=colors.grey))
    elements.append(Spacer(1, 12))
    
    # Basic statistics
    overview_text = f"""
    The dataset contains {len(df)} records across {df['Country'].nunique()} countries. 
    The data spans from {df['Date'].min() if 'Date' in df.columns else 'N/A'} to 
    {df['Date'].max() if 'Date' in df.columns else 'N/A'}.
    """
    
    elements.append(Paragraph(overview_text, styles['Normal']))
    elements.append(Spacer(1, 12))
    
    # Summary statistics table
    numeric_columns = df.select_dtypes(include=[np.number]).columns[:4]  # Limit columns
    summary_stats = df[numeric_columns].describe().round(3)
    
    # Convert to table format
    table_data = [['Statistic'] + list(summary_stats.columns)]
    for idx in summary_stats.index:
        row = [idx] + [f"{val:.3f}" for val in summary_stats.loc[idx]]
        table_data.append(row)
    
    stats_table = Table(table_data)
    stats_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    
    elements.append(Paragraph("Summary Statistics", styles['Heading3']))
    elements.append(stats_table)
    elements.append(Spacer(1, 24))
    
    return elements

def _create_model_performance_section(report_data, heading_style, styles):
    """Create model performance section"""
    elements = []
    models = report_data['models']
    
    elements.append(Paragraph("Model Performance Analysis", heading_style))
    elements.append(HRFlowable(width="100%", thickness=1, color=colors.grey))
    elements.append(Spacer(1, 12))
    
    # Model comparison table
    table_data = [['Model', 'Target', 'R²', 'RMSE', 'MAE']]
    
    for model_name, model_info in models.items():
        metrics = model_info['metrics']
        row = [
            model_name.split('_')[0],  # Remove target suffix
            model_info['target_name'],
            f"{metrics['r2']:.3f}",
            f"{metrics['rmse']:.3f}",
            f"{metrics['mae']:.3f}"
        ]
        table_data.append(row)
    
    performance_table = Table(table_data, colWidths=[1.5*inch, 1.5*inch, 1*inch, 1*inch, 1*inch])
    performance_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    
    elements.append(performance_table)
    elements.append(Spacer(1, 12))
    
    # Best model highlight
    best_model = max(models.items(), key=lambda x: x[1]['metrics']['r2'])
    best_text = f"""
    Best Performing Model: {best_model[0].split('_')[0]} achieved the highest R² score of 
    {best_model[1]['metrics']['r2']:.3f} with RMSE of {best_model[1]['metrics']['rmse']:.3f}.
    """
    
    elements.append(Paragraph("Key Findings", styles['Heading3']))
    elements.append(Paragraph(best_text, styles['Normal']))
    elements.append(Spacer(1, 24))
    
    return elements

def _create_predictions_section(report_data, heading_style, styles):
    """Create predictions section"""
    elements = []
    predictions = report_data['predictions']
    
    elements.append(Paragraph("Predictions Summary", heading_style))
    elements.append(HRFlowable(width="100%", thickness=1, color=colors.grey))
    elements.append(Spacer(1, 12))
    
    # Recent predictions table (last 5)
    recent_predictions = predictions[-5:] if len(predictions) > 5 else predictions
    
    table_data = [['Date', 'Model', 'Prediction', 'Country']]
    
    for pred in recent_predictions:
        row = [
            pred['timestamp'].strftime('%Y-%m-%d %H:%M'),
            pred['model'].split('_')[0],
            f"{pred['prediction']:.2f}",
            pred['country_context']
        ]
        table_data.append(row)
    
    predictions_table = Table(table_data, colWidths=[1.5*inch, 1.5*inch, 1*inch, 1.5*inch])
    predictions_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    
    elements.append(Paragraph("Recent Predictions", styles['Heading3']))
    elements.append(predictions_table)
    
    # Predictions statistics
    pred_values = [p['prediction'] for p in predictions]
    avg_prediction = np.mean(pred_values)
    std_prediction = np.std(pred_values)
    
    stats_text = f"""
    Total predictions made: {len(predictions)}
    Average prediction: {avg_prediction:.3f}
    Standard deviation: {std_prediction:.3f}
    """
    
    elements.append(Spacer(1, 12))
    elements.append(Paragraph("Prediction Statistics", styles['Heading3']))
    elements.append(Paragraph(stats_text, styles['Normal']))
    elements.append(Spacer(1, 24))
    
    return elements

def _create_methodology_section(report_data, heading_style, styles):
    """Create methodology section"""
    elements = []
    
    elements.append(Paragraph("Methodology", heading_style))
    elements.append(HRFlowable(width="100%", thickness=1, color=colors.grey))
    elements.append(Spacer(1, 12))
    
    methodology_text = """
    <b>Data Processing:</b> The economic indicators dataset was cleaned and preprocessed using 
    standard techniques including missing value imputation, outlier detection, and feature scaling.
    
    <b>Model Training:</b> Multiple machine learning algorithms were employed including:
    • Linear models (Linear Regression, Ridge, Lasso, ElasticNet)
    • Tree-based models (Decision Tree, Random Forest, Gradient Boosting)
    • Advanced models (XGBoost, LightGBM, CatBoost)
    • Other algorithms (SVR, KNN, Bayesian Ridge)
    
    <b>Model Evaluation:</b> Models were evaluated using standard regression metrics:
    • R² (Coefficient of Determination)
    • RMSE (Root Mean Square Error)
    • MAE (Mean Absolute Error)
    
    <b>Model Selection:</b> The best performing model was selected based on cross-validation 
    results and generalization performance on test data.
    
    <b>Explainability:</b> LIME and SHAP techniques were used to provide interpretable 
    explanations for model predictions.
    """
    
    elements.append(Paragraph(methodology_text, styles['Normal']))
    elements.append(Spacer(1, 24))
    
    return elements

def _create_conclusions_section(report_data, heading_style, styles):
    """Create conclusions section"""
    elements = []
    
    elements.append(Paragraph("Conclusions and Recommendations", heading_style))
    elements.append(HRFlowable(width="100%", thickness=1, color=colors.grey))
    elements.append(Spacer(1, 12))
    
    conclusions_text = """
    <b>Key Findings:</b>
    • Machine learning models successfully captured relationships between economic indicators
    • Model performance varied across different algorithms and target variables
    • Feature importance analysis revealed key drivers of economic outcomes
    
    <b>Recommendations:</b>
    • Continue monitoring economic indicators for trend changes
    • Consider ensemble methods for improved prediction accuracy
    • Regular model retraining is recommended as new data becomes available
    • Incorporate additional economic factors for enhanced predictions
    
    <b>Future Work:</b>
    • Explore deep learning approaches for complex economic relationships
    • Implement real-time prediction systems
    • Expand analysis to include more countries and indicators
    • Develop early warning systems for economic downturns
    """
    
    elements.append(Paragraph(conclusions_text, styles['Normal']))
    elements.append(Spacer(1, 24))
    
    return elements

def create_summary_statistics(df):
    """Create summary statistics for the report"""
    try:
        summary = {
            'total_records': len(df),
            'countries_count': df['Country'].nunique() if 'Country' in df.columns else 0,
            'date_range': {
                'start': df['Date'].min() if 'Date' in df.columns else 'N/A',
                'end': df['Date'].max() if 'Date' in df.columns else 'N/A'
            },
            'indicators': {}
        }
        
        # Calculate statistics for numeric columns
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            summary['indicators'][col] = {
                'mean': df[col].mean(),
                'std': df[col].std(),
                'min': df[col].min(),
                'max': df[col].max(),
                'missing_count': df[col].isnull().sum()
            }
        
        return summary
    except Exception as e:
        print(f"Error creating summary statistics: {str(e)}")
        return {}

def create_model_comparison_table(models_data):
    """Create model comparison table data"""
    try:
        comparison_data = []
        
        for model_name, model_info in models_data.items():
            metrics = model_info['metrics']
            comparison_data.append({
                'Model': model_name.split('_')[0],
                'Target': model_info['target_name'],
                'R²': metrics['r2'],
                'RMSE': metrics['rmse'],
                'MAE': metrics['mae'],
                'Training_Date': model_info.get('training_date', 'N/A')
            })
        
        return pd.DataFrame(comparison_data).sort_values('R²', ascending=False)
    
    except Exception as e:
        print(f"Error creating model comparison table: {str(e)}")
        return pd.DataFrame()

def generate_simple_text_report(report_data):
    """Generate a simple text-based report when ReportLab is not available"""
    try:
        report_content = []
        
        # Title
        report_content.append("=" * 50)
        report_content.append(report_data.get('title', 'Economic Analysis Report').upper())
        report_content.append("=" * 50)
        report_content.append("")
        
        # Metadata
        report_content.append(f"Author: {report_data.get('author', 'Data Science Team')}")
        report_content.append(f"Organization: {report_data.get('organization', 'Economic Research Institute')}")
        report_content.append(f"Date: {report_data.get('date', datetime.now().strftime('%Y-%m-%d'))}")
        report_content.append(f"Report Type: {report_data.get('report_type', 'Comprehensive Analysis')}")
        report_content.append("")
        
        # Executive Summary
        report_content.append("EXECUTIVE SUMMARY")
        report_content.append("-" * 17)
        report_content.append("This report presents analysis of global economic indicators.")
        
        if report_data.get('models'):
            report_content.append(f"Total models trained: {len(report_data['models'])}")
        
        if report_data.get('predictions'):
            report_content.append(f"Total predictions made: {len(report_data['predictions'])}")
        
        report_content.append("")
        
        # Model Performance
        if report_data.get('models'):
            report_content.append("MODEL PERFORMANCE")
            report_content.append("-" * 17)
            
            for model_name, model_info in report_data['models'].items():
                metrics = model_info['metrics']
                report_content.append(f"Model: {model_name.split('_')[0]}")
                report_content.append(f"  Target: {model_info['target_name']}")
                report_content.append(f"  R²: {metrics['r2']:.3f}")
                report_content.append(f"  RMSE: {metrics['rmse']:.3f}")
                report_content.append(f"  MAE: {metrics['mae']:.3f}")
                report_content.append("")
        
        # Convert to bytes
        report_text = "\n".join(report_content)
        return report_text.encode('utf-8')
    
    except Exception as e:
        print(f"Error generating text report: {str(e)}")
        return b"Error generating report"

def validate_report_data(report_data):
    """Validate report data structure"""
    required_fields = ['title', 'author', 'organization', 'date']
    validation_results = {
        'is_valid': True,
        'missing_fields': [],
        'warnings': []
    }
    
    for field in required_fields:
        if field not in report_data or not report_data[field]:
            validation_results['missing_fields'].append(field)
            validation_results['is_valid'] = False
    
    if not report_data.get('models') and not report_data.get('predictions'):
        validation_results['warnings'].append("No models or predictions data available")
    
    return validation_results

def estimate_report_size(report_data):
    """Estimate report size in bytes"""
    base_size = 50000  # Base PDF size (~50KB)
    
    # Add size for models
    if report_data.get('models'):
        base_size += len(report_data['models']) * 1000
    
    # Add size for predictions
    if report_data.get('predictions'):
        base_size += len(report_data['predictions']) * 500
    
    # Add size for dataset
    if report_data.get('dataset') is not None:
        base_size += 10000  # Dataset statistics
    
    return base_size
