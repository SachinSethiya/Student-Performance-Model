"""
Student Performance Prediction System - Model Training Script
===============================================================

This script trains a Linear Regression model to predict student performance
based on various features like demographics, preparation, and previous scores.

Author: AI Assistant
Date: 2025
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

def load_and_explore_data():
    """Load the dataset and perform basic exploration"""
    print("Loading dataset...")
    df = pd.read_csv('data/StudentsPerformance.csv')
    
    print("\nDataset Information:")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    print("\nFirst 5 rows:")
    print(df.head())
    
    print("\nData types and missing values:")
    print(df.info())
    
    print("\nBasic statistics:")
    print(df.describe())
    
    return df

def preprocess_data(df):
    """Preprocess the data for training"""
    print("\nPreprocessing data...")
    
    # Create a copy to avoid modifying original data
    df_processed = df.copy()
    
    # Handle missing values (if any)
    print(f"Missing values before cleaning: {df_processed.isnull().sum().sum()}")
    df_processed = df_processed.dropna()
    print(f"Missing values after cleaning: {df_processed.isnull().sum().sum()}")
    
    # Encode categorical variables
    categorical_columns = ['gender', 'race/ethnicity', 'parental level of education', 
                          'lunch', 'test preparation course']
    
    label_encoders = {}
    
    for col in categorical_columns:
        le = LabelEncoder()
        df_processed[col] = le.fit_transform(df_processed[col])
        label_encoders[col] = le
        print(f"Encoded {col}: {dict(zip(le.classes_, le.transform(le.classes_)))}")
    
    # Create features and target
    # We'll predict math score as our target variable
    # Features include: gender, race/ethnicity, parental education, lunch, test prep, reading score, writing score
    feature_columns = ['gender', 'race/ethnicity', 'parental level of education', 
                      'lunch', 'test preparation course', 'reading score', 'writing score']
    
    X = df_processed[feature_columns]
    y = df_processed['math score']
    
    print(f"\nFeatures: {feature_columns}")
    print(f"Target: math score")
    print(f"Feature matrix shape: {X.shape}")
    print(f"Target vector shape: {y.shape}")
    
    return X, y, label_encoders, feature_columns

def train_model(X, y):
    """Train the Linear Regression model"""
    print("\nTraining model...")
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"Training set size: {X_train.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")
    
    # Create and train the model
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Evaluate the model
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    
    print(f"\nModel Performance:")
    print(f"Training RMSE: {train_rmse:.2f}")
    print(f"Test RMSE: {test_rmse:.2f}")
    print(f"Training R²: {train_r2:.4f}")
    print(f"Test R²: {test_r2:.4f}")
    
    # Display feature coefficients
    feature_names = X.columns
    coefficients = model.coef_
    
    print(f"\nFeature Coefficients:")
    for feature, coef in zip(feature_names, coefficients):
        print(f"{feature}: {coef:.4f}")
    
    return model, X_train, X_test, y_train, y_test, y_train_pred, y_test_pred

def create_visualizations(df, X_test, y_test, y_test_pred):
    """Create simple visualizations for EDA"""
    print("\nCreating visualizations...")
    
    # Set up the plotting style
    plt.style.use('default')
    
    # 1. Correlation heatmap
    plt.figure(figsize=(10, 8))
    
    # Select only numeric columns for correlation
    numeric_df = df.select_dtypes(include=[np.number])
    correlation_matrix = numeric_df.corr()
    
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                square=True, fmt='.2f')
    plt.title('Correlation Heatmap of Student Performance Features')
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Score distribution
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 3, 1)
    plt.hist(df['math score'], bins=20, alpha=0.7, color='blue', edgecolor='black')
    plt.title('Math Score Distribution')
    plt.xlabel('Score')
    plt.ylabel('Frequency')
    
    plt.subplot(1, 3, 2)
    plt.hist(df['reading score'], bins=20, alpha=0.7, color='green', edgecolor='black')
    plt.title('Reading Score Distribution')
    plt.xlabel('Score')
    
    plt.subplot(1, 3, 3)
    plt.hist(df['writing score'], bins=20, alpha=0.7, color='red', edgecolor='black')
    plt.title('Writing Score Distribution')
    plt.xlabel('Score')
    
    plt.tight_layout()
    plt.savefig('score_distributions.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Actual vs Predicted scatter plot
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_test_pred, alpha=0.6, color='purple')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual Math Score')
    plt.ylabel('Predicted Math Score')
    plt.title('Actual vs Predicted Math Scores')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('actual_vs_predicted.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Visualizations saved as PNG files:")
    print("- correlation_heatmap.png")
    print("- score_distributions.png")
    print("- actual_vs_predicted.png")

def save_model_and_metadata(model, label_encoders, feature_columns):
    """Save the trained model and necessary metadata"""
    print("\nSaving model and metadata...")
    
    # Save the model
    joblib.dump(model, 'model.pkl')
    print("Model saved as 'model.pkl'")
    
    # Save label encoders
    joblib.dump(label_encoders, 'label_encoders.pkl')
    print("Label encoders saved as 'label_encoders.pkl'")
    
    # Save feature columns
    joblib.dump(feature_columns, 'feature_columns.pkl')
    print("Feature columns saved as 'feature_columns.pkl'")

def main():
    """Main function to run the entire training pipeline"""
    print("=" * 60)
    print("Student Performance Prediction System - Model Training")
    print("=" * 60)
    
    # Load and explore data
    df = load_and_explore_data()
    
    # Preprocess data
    X, y, label_encoders, feature_columns = preprocess_data(df)
    
    # Train model
    model, X_train, X_test, y_train, y_test, y_train_pred, y_test_pred = train_model(X, y)
    
    # Create visualizations
    create_visualizations(df, X_test, y_test, y_test_pred)
    
    # Save model and metadata
    save_model_and_metadata(model, label_encoders, feature_columns)
    
    print("\n" + "=" * 60)
    print("Training completed successfully!")
    print("=" * 60)
    
    # Final summary
    print(f"\nModel Summary:")
    print(f"- Algorithm: Linear Regression")
    print(f"- Features used: {len(feature_columns)}")
    print(f"- Training samples: {X_train.shape[0]}")
    print(f"- Test samples: {X_test.shape[0]}")
    print(f"- Test RMSE: {np.sqrt(mean_squared_error(y_test, y_test_pred)):.2f}")
    print(f"- Test R²: {r2_score(y_test, y_test_pred):.4f}")

if __name__ == "__main__":
    main()
