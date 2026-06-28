# Real Estate Investment Advisor
## Predicting Property Profitability & Future Value

---

## 1. Project Overview

This project builds a Machine Learning application that helps 
investors make smarter real estate decisions in India.

The system does two things:
- **Classifies** whether a property is a "Good Investment"
- **Predicts** the estimated property price

---

## 2. Business Use Cases

- Empower real estate investors with intelligent tools
- Help buyers choose high-return properties
- Automate investment analysis for real estate companies
- Improve customer trust with data-backed predictions

---

## 3. Dataset Description

- **Source:** india_housing_prices.csv
- **Total Records:** 2,50,000 properties
- **After Cleaning:** 2,40,172 properties
- **Features:** 23 columns including:
  - Location (State, City, Locality)
  - Property details (BHK, Size, Floor, Age)
  - Nearby amenities (Schools, Hospitals, Transport)
  - Price information (Price in Lakhs, Price per SqFt)

---

## 4. Methodology

### Step 1: Data Preprocessing (02_data_cleaning.py)
- Removed duplicate rows
- Removed outliers (bottom 1% and top 1% prices)
- Fixed data types for numeric columns
- Cleaned whitespace from text columns
- **Result:** Reduced from 2,50,000 to 2,40,172 rows

### Step 2: Exploratory Data Analysis (01_EDA.py)
- Analyzed price distributions
- Studied city-wise and state-wise price trends
- Examined correlations between features
- Created 10 visualization charts

### Step 3: Feature Engineering (03_feature_engineering.py)
Created new features:
- **Amenity_Score:** Sum of nearby schools, hospitals, transport, parking
- **Age_Category:** New / Relatively New / Old / Very Old
- **Is_Top_Floor:** Whether property is on the top floor
- **Floor_Ratio:** Floor number divided by total floors
- **Future_Price_5Y:** Price after 5 years at 8% annual growth

Created target variables:
- **Good_Investment:** 1 if price per sqft is below state median, 0 otherwise
- **Price_in_Lakhs:** Used as regression target

### Step 4: Model Development (04_model_training.py)

#### Classification Models (Target: Good_Investment)
| Model | Accuracy | F1 Score | ROC AUC |
|-------|----------|----------|---------|
| Logistic Regression | 71.72% | 0.7266 | 0.7908 |
| Decision Tree | 71.04% | 0.7236 | 0.7787 |
| Random Forest | 71.70% | 0.7260 | 0.7889 |
| Gradient Boosting | 71.60% | 0.7261 | 0.7899 |
| XGBoost | 71.36% | 0.7233 | 0.7870 |
| KNN | 66.00% | 0.6708 | 0.7025 |

**Best Classification Model:** Logistic Regression (Accuracy: 71.72%)

#### Regression Models (Target: Price_in_Lakhs)
| Model | RMSE | MAE | R² |
|-------|------|-----|----|
| Linear Regression | 96.09 | 76.68 | 0.5177 |
| Decision Tree | 13.65 | 10.29 | 0.9903 |
| Random Forest | 10.46 | 8.21 | 0.9943 |
| Gradient Boosting | 9.20 | 7.36 | 0.9956 |
| XGBoost | 9.27 | 7.39 | 0.9955 |

**Best Regression Model:** Gradient Boosting (R²: 0.9956)

### Step 5: MLflow Tracking (05_mlflow_tracking.py)
- Logged all 11 models to MLflow
- Tracked parameters and metrics for each model
- Stored model artifacts for future use
- Experiments: Real_Estate_Classification, Real_Estate_Regression

### Step 6: Streamlit Application (06_streamlit_app.py)
Built a 4-page interactive web application:
- **Home:** Dataset overview and model performance metrics
- **Investment Predictor:** Enter property details → Get prediction
- **Data Explorer:** Filter and explore properties
- **Market Insights:** Charts and trends

---

## 5. Key Findings

1. **Mumbai, Delhi, Bangalore** have the highest average property prices
2. **3 BHK properties** are the most common across all cities
3. Properties with **more nearby schools and hospitals** tend to be
   priced higher
4. **Fully furnished** properties command a significant price premium
5. **Gradient Boosting** performed best for price prediction (R²: 0.9956)
6. **Logistic Regression** performed best for investment classification
   (Accuracy: 71.72%)
7. Properties below the **state median price per sqft** are more likely
   to be good investments

---

## 6. Project Files

| File | Description |
|------|-------------|
| 01_EDA.py | Exploratory Data Analysis & 10 charts |
| 02_data_cleaning.py | Data cleaning & preprocessing |
| 03_feature_engineering.py | Feature creation & target variables |
| 04_model_training.py | ML model training & evaluation |
| 05_mlflow_tracking.py | MLflow experiment tracking |
| 06_streamlit_app.py | Streamlit web application |
| india_housing_prices.csv | Original raw dataset |
| cleaned_data.csv | Cleaned dataset |
| featured_data.csv | Final dataset with engineered features |
| classification_results.csv | Classification model results |
| regression_results.csv | Regression model results |

---

## 7. Technologies Used

| Technology | Purpose |
|------------|---------|
| Python 3.13 | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computing |
| Matplotlib & Seaborn | Data visualization |
| Scikit-learn | ML model building |
| XGBoost | Advanced ML models |
| MLflow | Experiment tracking |
| Streamlit | Web application |

---

## 8. How to Run the Project

### Run EDA:
```bash
python 01_EDA.py
```

### Run Data Cleaning:
```bash
python 02_data_cleaning.py
```

### Run Feature Engineering:
```bash
python 03_feature_engineering.py
```

### Run Model Training:
```bash
python 04_model_training.py
```

### Run MLflow Tracking:
```bash
python 05_mlflow_tracking.py
```

### View MLflow Dashboard:
```bash
python -m mlflow ui
```
Then open: http://127.0.0.1:5000

### Run Streamlit App:
```bash
python -m streamlit run 06_streamlit_app.py
```
Then open: http://localhost:8501

---

## 9. Future Improvements

- Add more cities and states to the dataset
- Include crime rate and infrastructure score features
- Build a map-based visualization of property prices
- Add user authentication to the Streamlit app
- Deploy the app to cloud (AWS / GCP / Heroku)
- Retrain models with newer data periodically

---

*Project completed*