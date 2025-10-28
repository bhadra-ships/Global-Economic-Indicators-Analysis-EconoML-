import streamlit as st
import pandas as pd
import numpy as np
import io
import base64
from datetime import datetime
import sys
import os

# Add utils directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))

from report_generator import generate_pdf_report, create_summary_statistics, create_model_comparison_table

st.set_page_config(
    page_title="Report Download",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Report Download")
st.markdown("### Generate and download comprehensive analysis reports")

def get_available_data():
    """Get available data for report generation"""
    available_data = {
        'models': st.session_state.get('trained_models', {}),
        'predictions': st.session_state.get('predictions_history', []),
        'dataset': None
    }
    
    # Try to load dataset info
    try:
        from data_processing import load_and_preprocess_data
        available_data['dataset'] = load_and_preprocess_data()
    except:
        pass
    
    return available_data

def create_model_summary(models_data):
    """Create summary of trained models"""
    if not models_data:
        return None
    
    summary_data = []
    for model_name, info in models_data.items():
        summary_data.append({
            'Model': model_name.split('_')[0],
            'Target': info['target_name'],
            'R²': info['metrics']['r2'],
            'RMSE': info['metrics']['rmse'],
            'MAE': info['metrics']['mae'],
            'Training Date': info['training_date']
        })
    
    return pd.DataFrame(summary_data)

def create_predictions_summary(predictions_data):
    """Create summary of predictions"""
    if not predictions_data:
        return None
    
    summary_data = []
    for pred in predictions_data:
        row = {
            'Timestamp': pred['timestamp'].strftime('%Y-%m-%d %H:%M:%S'),
            'Model': pred['model'],
            'Prediction': f"{pred['prediction']:.2f}",
            'Country Context': pred['country_context']
        }
        
        # Add input features
        for feature, value in pred['inputs'].items():
            row[f'Input_{feature}'] = f"{value:.2f}"
        
        summary_data.append(row)
    
    return pd.DataFrame(summary_data)

def main():
    # Get available data
    available_data = get_available_data()
    
    # Check data availability
    has_models = bool(available_data['models'])
    has_predictions = bool(available_data['predictions'])
    has_dataset = available_data['dataset'] is not None
    
    # Data availability overview
    st.header("📊 Available Data")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        status = "✅" if has_models else "❌"
        count = len(available_data['models'])
        st.metric("Trained Models", f"{status} {count} models")
    
    with col2:
        status = "✅" if has_predictions else "❌"
        count = len(available_data['predictions'])
        st.metric("Predictions Made", f"{status} {count} predictions")
    
    with col3:
        status = "✅" if has_dataset else "❌"
        st.metric("Dataset", f"{status} Available")
    
    if not any([has_models, has_predictions, has_dataset]):
        st.warning("""
        No data available for report generation. Please:
        1. Train some models in the Model Training page
        2. Make predictions in the Prediction page
        3. Ensure the dataset is properly loaded
        """)
        return
    
    # Report Configuration
    st.header("⚙️ Report Configuration")
    
    # Report type selection
    report_types = []
    if has_dataset:
        report_types.extend(["Data Analysis Summary", "Economic Insights Report"])
    if has_models:
        report_types.extend(["Model Performance Report", "Model Comparison Report"])
    if has_predictions:
        report_types.append("Predictions Report")
    
    report_types.append("Comprehensive Report")
    
    selected_report_type = st.selectbox(
        "Select Report Type",
        report_types
    )
    
    # Report customization
    col1, col2 = st.columns(2)
    
    with col1:
        include_visualizations = st.checkbox("Include Visualizations", value=True)
        include_raw_data = st.checkbox("Include Raw Data Tables", value=False)
    
    with col2:
        report_format = st.selectbox("Report Format", ["PDF", "HTML"])
        include_methodology = st.checkbox("Include Methodology", value=True)
    
    # Custom report title and author
    st.subheader("📝 Report Metadata")
    
    col1, col2 = st.columns(2)
    
    with col1:
        report_title = st.text_input(
            "Report Title", 
            value=f"Global Economic Analysis - {selected_report_type}"
        )
        report_author = st.text_input("Author", value="Data Science Team")
    
    with col2:
        company_name = st.text_input("Organization", value="Economic Research Institute")
        report_date = st.date_input("Report Date", value=datetime.now().date())
    
    # Content Selection
    st.header("📋 Report Content")
    
    if selected_report_type == "Comprehensive Report":
        st.subheader("Select Sections to Include")
        
        sections = {}
        if has_dataset:
            sections['data_overview'] = st.checkbox("Data Overview & Statistics", value=True)
            sections['correlation_analysis'] = st.checkbox("Correlation Analysis", value=True)
        
        if has_models:
            sections['model_performance'] = st.checkbox("Model Performance", value=True)
            sections['model_comparison'] = st.checkbox("Model Comparison", value=True)
            sections['feature_importance'] = st.checkbox("Feature Importance", value=True)
        
        if has_predictions:
            sections['predictions_summary'] = st.checkbox("Predictions Summary", value=True)
        
        sections['methodology'] = st.checkbox("Methodology & Technical Details", value=include_methodology)
        sections['conclusions'] = st.checkbox("Conclusions & Recommendations", value=True)
    
    # Data Preview
    st.header("👀 Data Preview")
    
    # Show summaries of available data
    if has_models:
        st.subheader("Model Performance Summary")
        model_summary = create_model_summary(available_data['models'])
        if model_summary is not None:
            st.dataframe(model_summary)
    
    if has_predictions:
        st.subheader("Recent Predictions")
        predictions_summary = create_predictions_summary(available_data['predictions'][-5:])  # Last 5
        if predictions_summary is not None:
            st.dataframe(predictions_summary)
    
    if has_dataset:
        st.subheader("Dataset Overview")
        df = available_data['dataset']
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Records", len(df))
        with col2:
            st.metric("Countries", df['Country'].nunique())
        with col3:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            st.metric("Indicators", len(numeric_cols))
    
    # Report Generation
    st.header("🚀 Generate Report")
    
    if st.button("Generate Report", type="primary"):
        
        with st.spinner("Generating report... This may take a few moments."):
            
            try:
                # Prepare report data
                report_data = {
                    'title': report_title,
                    'author': report_author,
                    'organization': company_name,
                    'date': report_date.strftime('%Y-%m-%d'),
                    'report_type': selected_report_type,
                    'include_visualizations': include_visualizations,
                    'include_raw_data': include_raw_data,
                    'models': available_data['models'],
                    'predictions': available_data['predictions'],
                    'dataset': available_data['dataset']
                }
                
                # Add section selections for comprehensive report
                if selected_report_type == "Comprehensive Report":
                    report_data['sections'] = sections
                
                # Generate PDF report
                if report_format == "PDF":
                    pdf_buffer = generate_pdf_report(report_data)
                    
                    if pdf_buffer:
                        # Provide download button
                        st.success("✅ Report generated successfully!")
                        
                        # Create download filename
                        safe_title = "".join(c for c in report_title if c.isalnum() or c in (' ', '-', '_')).rstrip()
                        filename = f"{safe_title.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
                        
                        st.download_button(
                            label="📥 Download PDF Report",
                            data=pdf_buffer,
                            file_name=filename,
                            mime="application/pdf"
                        )
                        
                        # Display PDF size
                        pdf_size = len(pdf_buffer) / 1024  # KB
                        st.info(f"Report size: {pdf_size:.1f} KB")
                    
                    else:
                        st.error("Failed to generate PDF report.")
                
                elif report_format == "HTML":
                    # Generate HTML report
                    html_content = generate_html_report(report_data)
                    
                    if html_content:
                        st.success("✅ HTML Report generated successfully!")
                        
                        # Create download filename
                        safe_title = "".join(c for c in report_title if c.isalnum() or c in (' ', '-', '_')).rstrip()
                        filename = f"{safe_title.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
                        
                        st.download_button(
                            label="📥 Download HTML Report",
                            data=html_content,
                            file_name=filename,
                            mime="text/html"
                        )
                        
                        # Preview HTML (first 2000 characters)
                        st.subheader("📄 HTML Preview")
                        st.text_area("HTML Content (Preview)", html_content[:2000], height=200)
                    
                    else:
                        st.error("Failed to generate HTML report.")
            
            except Exception as e:
                st.error(f"Error generating report: {str(e)}")
                st.error("Please ensure all required data is available and try again.")
    
    # Report History
    st.header("📚 Report History")
    
    # Initialize report history if not exists
    if 'report_history' not in st.session_state:
        st.session_state.report_history = []
    
    if st.session_state.report_history:
        history_df = pd.DataFrame(st.session_state.report_history)
        st.dataframe(history_df)
        
        if st.button("Clear Report History"):
            st.session_state.report_history = []
            st.success("Report history cleared!")
            st.experimental_rerun()
    else:
        st.info("No reports generated yet.")
    
    # Report Templates
    st.header("📋 Report Templates")
    
    templates = {
        "Executive Summary": {
            "description": "High-level overview for executives and decision-makers",
            "sections": ["Key Metrics", "Performance Summary", "Recommendations"],
            "pages": "2-3 pages"
        },
        "Technical Analysis": {
            "description": "Detailed technical analysis for data scientists and analysts",
            "sections": ["Model Details", "Feature Analysis", "Statistical Tests", "Methodology"],
            "pages": "8-12 pages"
        },
        "Business Intelligence": {
            "description": "Business-focused insights and actionable recommendations",
            "sections": ["Market Analysis", "Trends", "Opportunities", "Risk Assessment"],
            "pages": "5-7 pages"
        },
        "Academic Research": {
            "description": "Research-oriented report with methodology and citations",
            "sections": ["Literature Review", "Methodology", "Results", "Discussion", "Conclusions"],
            "pages": "15-20 pages"
        }
    }
    
    template_cols = st.columns(2)
    
    for i, (template_name, template_info) in enumerate(templates.items()):
        col_idx = i % 2
        with template_cols[col_idx]:
            with st.expander(f"📄 {template_name}"):
                st.write(f"**Description:** {template_info['description']}")
                st.write(f"**Typical Length:** {template_info['pages']}")
                st.write("**Main Sections:**")
                for section in template_info['sections']:
                    st.write(f"• {section}")
                
                if st.button(f"Use {template_name} Template", key=f"template_{i}"):
                    st.info(f"Template '{template_name}' settings applied!")
                    # Here you would apply template-specific settings
                    # This is a placeholder for template logic
    
    # Help and Tips
    st.header("💡 Tips for Better Reports")
    
    tips = [
        "**Include visualizations** to make reports more engaging and easier to understand",
        "**Use descriptive titles** that clearly indicate the report's purpose and scope",
        "**Add context** about the business problem and why the analysis was conducted",
        "**Include methodology** to ensure reproducibility and credibility",
        "**Provide actionable recommendations** based on your findings",
        "**Consider your audience** when selecting report format and technical detail level"
    ]
    
    for tip in tips:
        st.markdown(f"• {tip}")
    
    # Troubleshooting
    with st.expander("🔧 Troubleshooting"):
        st.markdown("""
        **Common Issues and Solutions:**
        
        **Report generation fails:**
        - Ensure you have trained at least one model
        - Check that predictions have been made
        - Verify dataset is properly loaded
        
        **PDF is too large:**
        - Disable "Include Raw Data Tables"
        - Reduce visualization complexity
        - Generate separate reports for different components
        
        **Missing content:**
        - Train models before generating model reports
        - Make predictions before generating prediction reports
        - Explore data before generating analysis reports
        
        **Performance issues:**
        - Use smaller datasets for testing
        - Generate reports during off-peak hours
        - Consider HTML format for faster generation
        """)

def generate_html_report(report_data):
    """Generate HTML report (simplified version)"""
    try:
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>{report_data['title']}</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; }}
                h1 {{ color: #2E86AB; }}
                h2 {{ color: #A23B72; }}
                table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
                .metric {{ background-color: #f9f9f9; padding: 15px; margin: 10px 0; border-left: 4px solid #2E86AB; }}
            </style>
        </head>
        <body>
            <h1>{report_data['title']}</h1>
            <p><strong>Author:</strong> {report_data['author']}</p>
            <p><strong>Organization:</strong> {report_data['organization']}</p>
            <p><strong>Date:</strong> {report_data['date']}</p>
            <hr>
            
            <h2>Executive Summary</h2>
            <p>This report provides a comprehensive analysis of global economic indicators using machine learning models.</p>
        """
        
        # Add model summary if available
        if report_data['models']:
            html_content += "<h2>Model Performance Summary</h2>\n"
            model_summary = create_model_summary(report_data['models'])
            html_content += model_summary.to_html()
        
        # Add predictions summary if available
        if report_data['predictions']:
            html_content += "<h2>Recent Predictions</h2>\n"
            pred_summary = create_predictions_summary(report_data['predictions'][-10:])
            if pred_summary is not None:
                html_content += pred_summary.to_html()
        
        html_content += """
            <h2>Methodology</h2>
            <p>This analysis uses multiple machine learning algorithms including regression models to predict economic indicators.</p>
            
            <h2>Conclusions</h2>
            <p>The analysis provides insights into global economic trends and relationships between key indicators.</p>
            
        </body>
        </html>
        """
        
        return html_content
    
    except Exception as e:
        st.error(f"Error generating HTML report: {str(e)}")
        return None

if __name__ == "__main__":
    main()
