import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os

# Add utils directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'utils'))

from visualization import create_model_comparison_chart, plot_feature_importance_comparison
from data_export import export_to_csv, export_to_excel, export_to_json

st.set_page_config(
    page_title="Model Comparison",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Model Comparison")
st.markdown("### Compare performance across different ML models")

def create_metrics_comparison(models_data):
    """Create comparison charts for model metrics"""
    
    # Prepare data
    comparison_data = []
    for model_name, info in models_data.items():
        metrics = info['metrics']
        comparison_data.append({
            'Model': model_name.split('_')[0],  # Remove target suffix
            'Target': info['target_name'],
            'R²': metrics['r2'],
            'RMSE': metrics['rmse'],
            'MAE': metrics['mae'],
            'Training_Time': metrics.get('training_time', 0)
        })
    
    return pd.DataFrame(comparison_data)

def create_performance_radar(df):
    """Create radar chart for model performance"""
    
    # Normalize metrics for radar chart (higher is better)
    df_radar = df.copy()
    df_radar['R²_norm'] = df_radar['R²']  # Already 0-1, higher is better
    df_radar['RMSE_norm'] = 1 - (df_radar['RMSE'] - df_radar['RMSE'].min()) / (df_radar['RMSE'].max() - df_radar['RMSE'].min() + 1e-8)
    df_radar['MAE_norm'] = 1 - (df_radar['MAE'] - df_radar['MAE'].min()) / (df_radar['MAE'].max() - df_radar['MAE'].min() + 1e-8)
    df_radar['Speed_norm'] = 1 - (df_radar['Training_Time'] - df_radar['Training_Time'].min()) / (df_radar['Training_Time'].max() - df_radar['Training_Time'].min() + 1e-8)
    
    return df_radar

def main():
    # Check if models are available
    if 'trained_models' not in st.session_state or not st.session_state.trained_models:
        st.warning("No trained models found. Please train some models first in the Model Training page.")
        return
    
    models_data = st.session_state.trained_models
    
    # Filter models
    st.sidebar.header("Filters")
    
    # Target filter
    available_targets = list(set([info['target_name'] for info in models_data.values()]))
    selected_targets = st.sidebar.multiselect(
        "Select Target Variables",
        available_targets,
        default=available_targets
    )
    
    # Filter models by target
    filtered_models = {
        name: info for name, info in models_data.items()
        if info['target_name'] in selected_targets
    }
    
    if not filtered_models:
        st.warning("No models available for the selected targets.")
        return
    
    # Create comparison dataframe
    comparison_df = create_metrics_comparison(filtered_models)
    
    # Overview section
    st.header("📈 Performance Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Models", len(comparison_df))
    
    with col2:
        best_r2 = comparison_df['R²'].max()
        best_model = comparison_df.loc[comparison_df['R²'].idxmax(), 'Model']
        st.metric("Best R²", f"{best_r2:.4f}", f"{best_model}")
    
    with col3:
        best_rmse = comparison_df['RMSE'].min()
        best_rmse_model = comparison_df.loc[comparison_df['RMSE'].idxmin(), 'Model']
        st.metric("Best RMSE", f"{best_rmse:.4f}", f"{best_rmse_model}")
    
    with col4:
        avg_training_time = comparison_df['Training_Time'].mean()
        st.metric("Avg Training Time", f"{avg_training_time:.2f}s")
    
    # Model Leaderboard
    st.header("🏆 Model Leaderboard")
    
    # Sort by R² score
    leaderboard_df = comparison_df.sort_values('R²', ascending=False).reset_index(drop=True)
    leaderboard_df['Rank'] = leaderboard_df.index + 1
    
    # Style the leaderboard
    def style_leaderboard(row):
        if row['Rank'] == 1:
            return ['background-color: #FFD700'] * len(row)  # Gold
        elif row['Rank'] == 2:
            return ['background-color: #C0C0C0'] * len(row)  # Silver
        elif row['Rank'] == 3:
            return ['background-color: #CD7F32'] * len(row)  # Bronze
        else:
            return [''] * len(row)
    
    styled_leaderboard = leaderboard_df.style.apply(style_leaderboard, axis=1)
    st.dataframe(styled_leaderboard, use_container_width=True)
    
    # Export Model Comparison Results
    st.subheader("💾 Export Comparison Results")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        csv_data, csv_filename = export_to_csv(comparison_df, "model_comparison_results.csv")
        st.download_button(
            label="📥 Download CSV",
            data=csv_data,
            file_name=csv_filename,
            mime="text/csv"
        )
    
    with col2:
        excel_data, excel_filename = export_to_excel(comparison_df, "model_comparison_results.xlsx", sheet_name='Model Comparison')
        st.download_button(
            label="📊 Download Excel",
            data=excel_data,
            file_name=excel_filename,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
    
    with col3:
        json_data, json_filename = export_to_json(comparison_df, "model_comparison_results.json")
        st.download_button(
            label="📋 Download JSON",
            data=json_data,
            file_name=json_filename,
            mime="application/json"
        )
    
    st.info(f"💡 Exporting comparison data for {len(comparison_df)} models")
    
    # Performance Metrics Comparison
    st.header("📊 Performance Metrics Comparison")
    
    # Tabs for different views
    tab1, tab2, tab3, tab4 = st.tabs(["Bar Charts", "Radar Chart", "Scatter Plot", "Training Time"])
    
    with tab1:
        # R² Comparison
        fig_r2 = px.bar(
            comparison_df, 
            x='Model', 
            y='R²', 
            color='Target',
            title='R² Score Comparison',
            text='R²'
        )
        fig_r2.update_traces(texttemplate='%{text:.3f}', textposition='outside')
        fig_r2.update_layout(height=400)
        st.plotly_chart(fig_r2, use_container_width=True)
        
        # RMSE Comparison
        fig_rmse = px.bar(
            comparison_df, 
            x='Model', 
            y='RMSE', 
            color='Target',
            title='RMSE Comparison (Lower is Better)',
            text='RMSE'
        )
        fig_rmse.update_traces(texttemplate='%{text:.3f}', textposition='outside')
        fig_rmse.update_layout(height=400)
        st.plotly_chart(fig_rmse, use_container_width=True)
        
        # MAE Comparison
        fig_mae = px.bar(
            comparison_df, 
            x='Model', 
            y='MAE', 
            color='Target',
            title='MAE Comparison (Lower is Better)',
            text='MAE'
        )
        fig_mae.update_traces(texttemplate='%{text:.3f}', textposition='outside')
        fig_mae.update_layout(height=400)
        st.plotly_chart(fig_mae, use_container_width=True)
    
    with tab2:
        # Radar Chart
        if len(comparison_df) > 0:
            df_radar = create_performance_radar(comparison_df)
            
            fig_radar = go.Figure()
            
            for idx, row in df_radar.iterrows():
                fig_radar.add_trace(go.Scatterpolar(
                    r=[row['R²_norm'], row['RMSE_norm'], row['MAE_norm'], row['Speed_norm']],
                    theta=['R²', 'RMSE', 'MAE', 'Speed'],
                    fill='toself',
                    name=f"{row['Model']} ({row['Target']})",
                    line=dict(width=2)
                ))
            
            fig_radar.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 1]
                    )
                ),
                title="Model Performance Radar Chart (Normalized)",
                height=500
            )
            
            st.plotly_chart(fig_radar, use_container_width=True)
            
            st.info("""
            **Radar Chart Explanation:**
            - All metrics are normalized (0-1 scale, higher is better)
            - **R²**: Model accuracy (higher is better)
            - **RMSE**: Prediction error (inverted - higher means lower error)
            - **MAE**: Absolute error (inverted - higher means lower error)
            - **Speed**: Training speed (inverted - higher means faster)
            """)
    
    with tab3:
        # Scatter Plot: R² vs RMSE
        fig_scatter = px.scatter(
            comparison_df,
            x='RMSE',
            y='R²',
            color='Target',
            size='Training_Time',
            hover_data=['MAE'],
            title='R² vs RMSE (Size = Training Time)',
            text='Model'
        )
        fig_scatter.update_traces(textposition="top center")
        fig_scatter.update_layout(height=500)
        st.plotly_chart(fig_scatter, use_container_width=True)
        
        st.info("**Ideal models** appear in the top-left corner (high R², low RMSE)")
    
    with tab4:
        # Training Time Analysis
        fig_time = px.bar(
            comparison_df.sort_values('Training_Time'),
            x='Training_Time',
            y='Model',
            color='Target',
            title='Training Time Comparison',
            orientation='h',
            text='Training_Time'
        )
        fig_time.update_traces(texttemplate='%{text:.2f}s', textposition='outside')
        fig_time.update_layout(height=500)
        st.plotly_chart(fig_time, use_container_width=True)
    
    # Feature Importance Comparison
    st.header("🔍 Feature Importance Comparison")
    
    # Get tree-based models for feature importance
    tree_models = []
    tree_model_names = ['Random Forest', 'Decision Tree', 'Gradient Boosting', 'XGBoost', 'LightGBM', 'CatBoost']
    
    for model_name, info in filtered_models.items():
        model = info['model']
        if hasattr(model, 'feature_importances_') and any(tree_name in model_name for tree_name in tree_model_names):
            tree_models.append({
                'name': model_name,
                'model': model,
                'feature_names': info['feature_names'],
                'target': info['target_name']
            })
    
    if tree_models:
        # Create feature importance comparison
        importance_data = []
        
        for model_info in tree_models:
            model = model_info['model']
            feature_names = model_info['feature_names']
            
            for feature, importance in zip(feature_names, model.feature_importances_):
                importance_data.append({
                    'Model': model_info['name'].split('_')[0],
                    'Target': model_info['target'],
                    'Feature': feature,
                    'Importance': importance
                })
        
        if importance_data:
            importance_df = pd.DataFrame(importance_data)
            
            # Pivot for heatmap
            pivot_df = importance_df.pivot_table(
                index='Feature',
                columns='Model',
                values='Importance',
                fill_value=0
            )
            
            # Create heatmap
            fig_heatmap = px.imshow(
                pivot_df.values,
                x=pivot_df.columns,
                y=pivot_df.index,
                color_continuous_scale='Viridis',
                title='Feature Importance Heatmap Across Models',
                aspect='auto'
            )
            fig_heatmap.update_layout(height=600)
            st.plotly_chart(fig_heatmap, use_container_width=True)
            
            # Top features across models
            st.subheader("🎯 Most Important Features")
            
            avg_importance = importance_df.groupby('Feature')['Importance'].mean().sort_values(ascending=False)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Average Feature Importance:**")
                for feature, importance in avg_importance.head(5).items():
                    st.write(f"• {feature}: {importance:.3f}")
            
            with col2:
                # Create bar chart of top features
                fig_top = px.bar(
                    x=avg_importance.head(10).values,
                    y=avg_importance.head(10).index,
                    orientation='h',
                    title='Top 10 Most Important Features (Average)',
                    labels={'x': 'Average Importance', 'y': 'Feature'}
                )
                st.plotly_chart(fig_top, use_container_width=True)
    
    else:
        st.info("No tree-based models available for feature importance comparison.")
    
    # Model Performance Summary
    st.header("📋 Performance Summary")
    
    # Group by target
    for target in selected_targets:
        target_models = comparison_df[comparison_df['Target'] == target]
        
        if not target_models.empty:
            st.subheader(f"Target: {target}")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Best Performers:**")
                best_r2 = target_models.loc[target_models['R²'].idxmax()]
                best_rmse = target_models.loc[target_models['RMSE'].idxmin()]
                best_mae = target_models.loc[target_models['MAE'].idxmin()]
                fastest = target_models.loc[target_models['Training_Time'].idxmin()]
                
                st.write(f"• **Best R²**: {best_r2['Model']} ({best_r2['R²']:.4f})")
                st.write(f"• **Best RMSE**: {best_rmse['Model']} ({best_rmse['RMSE']:.4f})")
                st.write(f"• **Best MAE**: {best_mae['Model']} ({best_mae['MAE']:.4f})")
                st.write(f"• **Fastest**: {fastest['Model']} ({fastest['Training_Time']:.2f}s)")
            
            with col2:
                st.write("**Recommendations:**")
                
                # Simple recommendation logic
                best_overall = target_models.loc[target_models['R²'].idxmax()]
                
                if best_overall['R²'] > 0.8:
                    recommendation = f"🟢 **{best_overall['Model']}** shows excellent performance"
                elif best_overall['R²'] > 0.6:
                    recommendation = f"🟡 **{best_overall['Model']}** shows good performance"
                else:
                    recommendation = f"🔴 Consider feature engineering or more data"
                
                st.write(f"• {recommendation}")
                
                if fastest['Training_Time'] < 1:
                    st.write(f"• 🚀 **{fastest['Model']}** for fast deployment")
                
                balanced_score = target_models['R²'] - (target_models['RMSE'] / target_models['RMSE'].max()) - (target_models['Training_Time'] / target_models['Training_Time'].max())
                balanced_best = target_models.loc[balanced_score.idxmax()]
                st.write(f"• ⚖️ **{balanced_best['Model']}** for balanced performance")
    
    # Export comparison results
    st.header("💾 Export Results")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("Download Comparison Report"):
            csv = comparison_df.to_csv(index=False)
            st.download_button(
                label="Click to Download CSV",
                data=csv,
                file_name=f"model_comparison_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
    
    with col2:
        if st.button("Clear All Models"):
            st.session_state.trained_models = {}
            st.success("All models cleared!")
            st.experimental_rerun()

if __name__ == "__main__":
    main()
