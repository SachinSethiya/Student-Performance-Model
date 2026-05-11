"""
Student Performance Prediction System - Streamlit Web Application
====================================================================

This web application allows users to predict student math scores based on
various input features using a trained Linear Regression model.

Author: AI Assistant
Date: 2025
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Set page configuration
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2c3e50;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 0.5rem 0;
    }
    .excellent { border-left-color: #28a745; }
    .good { border-left-color: #17a2b8; }
    .average { border-left-color: #ffc107; }
    .needs-support { border-left-color: #dc3545; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model_and_metadata():
    """Load the trained model and necessary metadata"""
    try:
        model = joblib.load('model.pkl')
        label_encoders = joblib.load('label_encoders.pkl')
        feature_columns = joblib.load('feature_columns.pkl')
        return model, label_encoders, feature_columns
    except FileNotFoundError:
        st.error("Model files not found! Please run train_model.py first.")
        return None, None, None

def get_performance_category(score):
    """Determine performance category based on score"""
    if score >= 85:
        return "Excellent", "#28a745"
    elif score >= 70:
        return "Good", "#17a2b8"
    elif score >= 50:
        return "Average", "#ffc107"
    else:
        return "Needs Support", "#dc3545"

def create_prediction_chart(predicted_score):
    """Create a simple chart showing the predicted score"""
    fig, ax = plt.subplots(figsize=(8, 4))
    
    # Create a bar chart
    categories = ['Your Predicted\nScore']
    scores = [predicted_score]
    colors = [get_performance_category(predicted_score)[1]]
    
    bars = ax.bar(categories, scores, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
    
    # Add score text on top of bar
    for bar, score in zip(bars, scores):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{score:.1f}', ha='center', va='bottom', fontsize=14, fontweight='bold')
    
    # Set chart properties
    ax.set_ylim(0, 100)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Predicted Math Score', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Add reference lines
    ax.axhline(y=85, color='green', linestyle='--', alpha=0.5, label='Excellent')
    ax.axhline(y=70, color='blue', linestyle='--', alpha=0.5, label='Good')
    ax.axhline(y=50, color='orange', linestyle='--', alpha=0.5, label='Average')
    
    ax.legend(loc='upper right')
    plt.tight_layout()
    
    return fig

def create_feature_importance_chart(model, feature_columns):
    """Create a chart showing feature importance (coefficients)"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    coefficients = model.coef_
    features = [col.replace(' ', '\n') for col in feature_columns]
    
    # Create horizontal bar chart
    bars = ax.barh(features, coefficients, color='skyblue', alpha=0.7, edgecolor='navy')
    
    # Add coefficient values
    for i, (bar, coef) in enumerate(zip(bars, coefficients)):
        width = bar.get_width()
        ax.text(width + 0.001 if width >= 0 else width - 0.001, 
                bar.get_y() + bar.get_height()/2.,
                f'{coef:.3f}', ha='left' if width >= 0 else 'right', 
                va='center', fontsize=10)
    
    # Set chart properties
    ax.set_xlabel('Coefficient Value', fontsize=12)
    ax.set_title('Feature Importance (Model Coefficients)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    
    # Add vertical line at x=0
    ax.axvline(x=0, color='black', linestyle='-', alpha=0.3)
    
    plt.tight_layout()
    
    return fig

def main():
    """Main function for the Streamlit app"""
    
    # Load model and metadata
    model, label_encoders, feature_columns = load_model_and_metadata()
    
    if model is None:
        st.stop()
    
    # Main header
    st.markdown('<h1 class="main-header">🎓 Student Performance Predictor</h1>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    <div style="text-align: center; margin-bottom: 2rem;">
        <p>Predict student math scores based on demographic and academic factors using Machine Learning</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar for inputs
    st.sidebar.markdown('<h2 class="sub-header">📊 Input Parameters</h2>', 
                       unsafe_allow_html=True)
    
    # Get unique values for categorical features
    try:
        # Load a sample of the data to get unique values
        df_sample = pd.read_csv('data/StudentsPerformance.csv')
        
        gender_options = sorted(df_sample['gender'].unique())
        race_options = sorted(df_sample['race/ethnicity'].unique())
        education_options = sorted(df_sample['parental level of education'].unique())
        lunch_options = sorted(df_sample['lunch'].unique())
        test_prep_options = sorted(df_sample['test preparation course'].unique())
        
    except FileNotFoundError:
        st.error("Dataset not found! Please ensure data/StudentsPerformance.csv exists.")
        st.stop()
    
    # Input fields in sidebar
    gender = st.sidebar.selectbox("Gender", gender_options)
    race_ethnicity = st.sidebar.selectbox("Race/Ethnicity", race_options)
    parental_education = st.sidebar.selectbox("Parental Level of Education", education_options)
    lunch = st.sidebar.selectbox("Lunch Type", lunch_options)
    test_prep = st.sidebar.selectbox("Test Preparation Course", test_prep_options)
    
    # Numeric inputs with sliders
    reading_score = st.sidebar.slider("Reading Score", 0, 100, 70, 5)
    writing_score = st.sidebar.slider("Writing Score", 0, 100, 70, 5)
    
    # Predict button
    predict_button = st.sidebar.button("🔮 Predict Score", type="primary", use_container_width=True)
    
    if predict_button:
        # Prepare input data
        input_data = pd.DataFrame({
            'gender': [gender],
            'race/ethnicity': [race_ethnicity],
            'parental level of education': [parental_education],
            'lunch': [lunch],
            'test preparation course': [test_prep],
            'reading score': [reading_score],
            'writing score': [writing_score]
        })
        
        # Encode categorical variables
        for col in ['gender', 'race/ethnicity', 'parental level of education', 
                   'lunch', 'test preparation course']:
            if col in label_encoders:
                try:
                    input_data[col] = label_encoders[col].transform(input_data[col])
                except ValueError as e:
                    st.error(f"Error encoding {col}: {e}")
                    st.stop()
        
        # Ensure correct feature order
        input_data = input_data[feature_columns]
        
        # Make prediction
        try:
            prediction = model.predict(input_data)[0]
            prediction = max(0, min(100, prediction))  # Clamp between 0-100
            
            # Display results
            st.markdown('<h2 class="sub-header">📈 Prediction Results</h2>', 
                       unsafe_allow_html=True)
            
            # Main prediction display
            col1, col2 = st.columns([2, 1])
            
            with col1:
                fig = create_prediction_chart(prediction)
                st.pyplot(fig)
            
            with col2:
                category, color = get_performance_category(prediction)
                
                st.markdown(f"""
                <div class="metric-card" style="border-left-color: {color};">
                    <h3 style="color: {color}; margin: 0;">{category}</h3>
                    <p style="margin: 0.5rem 0 0 0; font-size: 0.9rem; color: #666;">
                        Performance Level
                    </p>
                </div>
                """, unsafe_allow_html=True)
                
                # Score details
                st.markdown("""
                <div class="metric-card">
                    <h4 style="margin: 0;">Score Details</h4>
                    <p style="margin: 0.5rem 0;">Predicted: <strong>{:.1f}</strong></p>
                    <p style="margin: 0;">Range: 0-100</p>
                </div>
                """.format(prediction), unsafe_allow_html=True)
            
            # Performance interpretation
            st.markdown("### 📋 Performance Interpretation")
            
            if category == "Excellent":
                st.success("🌟 Outstanding performance! The student is likely to excel in mathematics.")
            elif category == "Good":
                st.info("👍 Good performance! The student shows strong mathematical abilities.")
            elif category == "Average":
                st.warning("📚 Average performance. The student may benefit from additional practice and support.")
            else:
                st.error("⚠️ The student may need significant academic support and intervention.")
            
            # Feature importance chart
            st.markdown("### 📊 Feature Importance")
            fig_importance = create_feature_importance_chart(model, feature_columns)
            st.pyplot(fig_importance)
            
            # Input summary
            st.markdown("### 📝 Input Summary")
            input_summary = pd.DataFrame({
                'Feature': ['Gender', 'Race/Ethnicity', 'Parental Education', 'Lunch Type', 
                           'Test Preparation', 'Reading Score', 'Writing Score'],
                'Value': [gender, race_ethnicity, parental_education, lunch, 
                         test_prep, reading_score, writing_score]
            })
            st.table(input_summary)
            
        except Exception as e:
            st.error(f"Error making prediction: {e}")
    
    # Instructions section
    with st.expander("📖 How to Use This App"):
        st.markdown("""
        1. **Select Input Parameters**: Use the sidebar to choose demographic information and academic factors.
        2. **Adjust Scores**: Use the sliders to set reading and writing scores.
        3. **Click Predict**: Press the "Predict Score" button to get the prediction.
        4. **Review Results**: View the predicted math score and performance category.
        
        **About the Model:**
        - Algorithm: Linear Regression
        - Training Data: 1000 student records
        - Features: 7 input variables
        - Target: Math score (0-100)
        
        **Performance Categories:**
        - 🟢 **Excellent** (85-100): Outstanding performance
        - 🔵 **Good** (70-84): Strong performance  
        - 🟡 **Average** (50-69): Satisfactory performance
        - 🔴 **Needs Support** (0-49): Requires intervention
        """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; font-size: 0.9rem;">
        <p>Student Performance Prediction System | Built with Streamlit & Scikit-learn</p>
        <p>© 2025 | Educational ML Project</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
