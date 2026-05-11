# Student Performance Prediction System 🎓

A beginner-friendly machine learning project that predicts students' math scores using Linear Regression. This project demonstrates the complete ML pipeline from data preprocessing to model deployment with a web interface.

## 🎯 Project Objective

Build a basic machine learning system that predicts students' final exam scores using simple regression techniques. The goal is to help identify students who may need academic support based on various demographic and academic factors.

## 🛠️ Technologies Used

- **Python** - Programming language
- **Pandas** - Data manipulation and analysis
- **NumPy** - Numerical computing
- **Scikit-learn** - Machine learning library
- **Streamlit** - Web application framework
- **Matplotlib** - Data visualization
- **Seaborn** - Statistical data visualization
- **Joblib** - Model serialization

## 📊 Dataset

The project uses the `StudentsPerformance.csv` dataset containing 1000 student records with the following features:

- **gender**: Student gender (male/female)
- **race/ethnicity**: Racial/ethnic group (group A-E)
- **parental level of education**: Parent's highest education level
- **lunch**: Lunch type (standard/free-reduced)
- **test preparation course**: Test prep completion status
- **math score**: Math exam score (0-100) - *Target variable*
- **reading score**: Reading exam score (0-100)
- **writing score**: Writing exam score (0-100)

## 📁 Project Structure

```
student-performance-prediction/
│
├── data/
│   └── StudentsPerformance.csv
│
├── train_model.py          # Model training script
├── app.py                  # Streamlit web application
├── model.pkl               # Trained model (generated)
├── label_encoders.pkl      # Encoded categorical variables (generated)
├── feature_columns.pkl     # Feature column names (generated)
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## 🚀 Installation Steps

### 1. Clone or Download the Project

If you have this project folder, skip to step 2. Otherwise:

```bash
git clone <repository-url>
cd student-performance-prediction
```

### 2. Create Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Verify Dataset

Make sure the dataset file exists at:
```
data/StudentsPerformance.csv
```

## 🏃‍♂️ How to Train the Model

1. **Open terminal/command prompt** in the project directory
2. **Run the training script**:

```bash
python train_model.py
```

### What the Training Script Does:

- Loads and explores the dataset
- Preprocesses data (handles missing values, encodes categorical variables)
- Splits data into training (80%) and testing (20%) sets
- Trains a Linear Regression model
- Evaluates model performance (RMSE and R² score)
- Saves the trained model as `model.pkl`
- Generates visualization files:
  - `correlation_heatmap.png`
  - `score_distributions.png`
  - `actual_vs_predicted.png`

### Expected Output:

```
============================================================
Student Performance Prediction System - Model Training
============================================================
Loading dataset...
Dataset Information:
Shape: (1000, 8)
Columns: ['gender', 'race/ethnicity', 'parental level of education', 'lunch', 'test preparation course', 'math score', 'reading score', 'writing score']

Model Performance:
Training RMSE: 5.32
Test RMSE: 5.47
Training R²: 0.8156
Test R²: 0.8082

Training completed successfully!
============================================================
```

## 🌐 How to Run the Streamlit Application

1. **Make sure the model is trained** (run `train_model.py` first)
2. **Start the Streamlit app**:

```bash
streamlit run app.py
```

3. **Open your web browser** and navigate to:
   - Usually: `http://localhost:8501`
   - Or check the terminal output for the correct URL

### Using the Web App:

1. **Input Parameters** (sidebar):
   - Select demographic information
   - Choose academic factors
   - Adjust reading and writing scores with sliders

2. **Make Prediction**:
   - Click the "Predict Score" button
   - View the predicted math score
   - See performance category (Excellent/Good/Average/Needs Support)

3. **Analyze Results**:
   - View prediction visualization
   - Check feature importance chart
   - Review input summary

## 🧪 How to Test Predictions

### Example Test Cases:

1. **High Performer**:
   - Gender: female
   - Race/Ethnicity: group E
   - Parental Education: master's degree
   - Lunch: standard
   - Test Preparation: completed
   - Reading Score: 95
   - Writing Score: 93
   - *Expected: High score (85+)*

2. **Average Performer**:
   - Gender: male
   - Race/Ethnicity: group C
   - Parental Education: some college
   - Lunch: standard
   - Test Preparation: none
   - Reading Score: 70
   - Writing Score: 68
   - *Expected: Average score (50-84)*

3. **Needs Support**:
   - Gender: male
   - Race/Ethnicity: group A
   - Parental Education: high school
   - Lunch: free/reduced
   - Test Preparation: none
   - Reading Score: 40
   - Writing Score: 35
   - *Expected: Low score (<50)*

### Performance Categories:

- 🟢 **Excellent** (85-100): Outstanding performance
- 🔵 **Good** (70-84): Strong performance
- 🟡 **Average** (50-69): Satisfactory performance
- 🔴 **Needs Support** (0-49): Requires intervention

## 📈 Model Performance

The Linear Regression model typically achieves:
- **RMSE**: ~5.5 (lower is better)
- **R² Score**: ~0.81 (higher is better)

This means the model explains about 81% of the variance in math scores using the selected features.

## 🔧 Features Used for Prediction

1. **Demographic Factors**:
   - Gender
   - Race/Ethnicity
   - Parental Education Level

2. **Socioeconomic Factors**:
   - Lunch Type (proxy for socioeconomic status)

3. **Academic Preparation**:
   - Test Preparation Course Completion

4. **Previous Performance**:
   - Reading Score
   - Writing Score

## 🐛 Troubleshooting

### Common Issues:

1. **"Model files not found"**:
   - Solution: Run `python train_model.py` first

2. **"Dataset not found"**:
   - Solution: Ensure `data/StudentsPerformance.csv` exists

3. **Import errors**:
   - Solution: Install dependencies with `pip install -r requirements.txt`

4. **Streamlit not opening**:
   - Solution: Check if port 8501 is available, or use `streamlit run app.py --server.port 8502`

5. **Virtual environment issues**:
   - Solution: Make sure venv is activated before installing packages

## 📚 Learning Outcomes

This project demonstrates:
- **Data Preprocessing**: Handling categorical variables and missing data
- **Feature Engineering**: Selecting relevant features for prediction
- **Model Training**: Using Linear Regression for regression tasks
- **Model Evaluation**: Understanding RMSE and R² metrics
- **Model Deployment**: Creating interactive web applications with Streamlit
- **Data Visualization**: Creating charts and graphs for insights

## 🎨 Customization Ideas

1. **Add more features**: Include attendance, study hours, etc.
2. **Try different models**: Random Forest, Gradient Boosting, etc.
3. **Add more visualizations**: Learning curves, residual plots
4. **Implement cross-validation**: For more robust evaluation
5. **Add export functionality**: Save predictions to CSV
6. **Create API endpoints**: Deploy as REST API

## 📄 License

This project is for educational purposes. Feel free to use and modify for learning.

## 👤 Author

Created as an educational machine learning project for beginners.

---

**Happy Learning! 🎓**
