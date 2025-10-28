import streamlit as st
import pandas as pd
import os

# Set page configuration
st.set_page_config(
    page_title="Global Economic Indicators Analysis",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Create necessary directories
os.makedirs("models", exist_ok=True)

def main():
    st.title("🌍 Global Economic Indicators Analysis")
    st.markdown("### Exploring the Correlation Between GDP Growth and Inflation")
    
    st.sidebar.title("Navigation")
    st.sidebar.markdown("---")
    
    # Main content
    st.markdown("""
    ## Welcome to the Global Economic Indicators Analysis Platform
    
    This comprehensive data science platform allows you to:
    
    **📊 Data Exploration**
    - Analyze economic indicators from 2010-2023
    - Visualize GDP growth and inflation relationships
    - Explore correlations across multiple countries
    
    **🤖 Machine Learning**
    - Train and compare 12+ regression models
    - Predict GDP growth and inflation rates
    - Compare model performance with detailed metrics
    
    **🔍 Model Explainability**
    - LIME and SHAP explanations
    - Feature importance analysis
    - Local and global model interpretability
    
    **📈 Economic Insights**
    - Country and regional trend analysis
    - Correlation exploration
    - Automated insight generation
    
    **📄 Report Generation**
    - Download PDF reports
    - Include visualizations and predictions
    - Comprehensive model summaries
    
    ---
    
    ### Getting Started
    
    1. **Data Exploration**: Start by exploring the dataset and understanding the relationships between economic indicators
    2. **Model Training**: Train multiple ML models to predict GDP growth or inflation
    3. **Make Predictions**: Use trained models to make predictions with custom inputs
    4. **Compare Models**: Analyze and compare model performance
    5. **Explainability**: Understand model decisions with LIME and SHAP
    6. **Economic Insights**: Discover trends and patterns in economic data
    7. **Generate Reports**: Download comprehensive PDF reports
    
    Use the navigation in the sidebar to access different features of the platform.
    """)
    
    # Dataset info
    st.markdown("### Dataset Information")
    
    try:
        # Load and display basic dataset info
        df = pd.read_csv("data/economic_indicators_dataset_2010_2023.csv")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Records", len(df))
        
        with col2:
            st.metric("Countries", df['Country'].nunique())
        
        with col3:
            st.metric("Years Covered", f"{df['Date'].str[:4].min()}-{df['Date'].str[:4].max()}")
        
        with col4:
            st.metric("Indicators", len(df.columns) - 2)  # Exclude Date and Country
        
        st.markdown("**Available Indicators:**")
        indicators = [col for col in df.columns if col not in ['Date', 'Country']]
        st.write(", ".join(indicators))
        
    except FileNotFoundError:
        st.error("Dataset not found. Please ensure 'data/economic_indicators_dataset_2010_2023.csv' exists.")
    except Exception as e:
        st.error(f"Error loading dataset: {str(e)}")
    
    st.markdown("---")
    st.markdown("*Navigate to different pages using the sidebar to explore the full functionality of this platform.*")

if __name__ == "__main__":
    main()
