import sys
sys.stdout.reconfigure(encoding='utf-8')
import pandas as pd
import numpy as np
import os
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier, XGBRegressor
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             roc_auc_score, f1_score,
                             mean_squared_error, mean_absolute_error, r2_score)
import warnings
warnings.filterwarnings('ignore')

# ========================
# STEP 1: Load Data
# ========================
os.chdir(r'C:\Users\Ureka\Desktop\Real Estate Investment_Project')
df = pd.read_csv('featured_data.csv')
print("✅ Data loaded!")

# ========================
# STEP 2: Prepare Features
# ========================
cls_features = [
    'BHK', 'Size_in_SqFt',
    'Floor_No', 'Total_Floors', 'Age_of_Property',
    'Nearby_Schools', 'Nearby_Hospitals',
    'Public_Transport_Accessibility', 'Parking_Space',
    'Amenity_Score', 'Is_Top_Floor', 'Floor_Ratio',
    'Property_Type_encoded', 'Furnished_Status_encoded',
    'City_encoded', 'State_encoded', 'Facing_encoded',
    'Owner_Type_encoded', 'Availability_Status_encoded'
]

reg_features = cls_features + ['Price_per_SqFt']

X_cls = df[cls_features]
X_reg = df[reg_features]
y_cls = df['Good_Investment']
y_reg = df['Price_in_Lakhs']

# Split
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X_cls, y_cls, test_size=0.2, random_state=42)
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42)

# Scale
scaler_c = StandardScaler()
X_train_c_sc = scaler_c.fit_transform(X_train_c)
X_test_c_sc  = scaler_c.transform(X_test_c)

scaler_r = StandardScaler()
X_train_r_sc = scaler_r.fit_transform(X_train_r)
X_test_r_sc  = scaler_r.transform(X_test_r)

# ========================
# STEP 3: MLflow - Classification
# ========================
mlflow.set_experiment("Real_Estate_Classification")
print("\n📊 Logging Classification Models to MLflow...")

classifiers = {
    'Logistic_Regression': LogisticRegression(max_iter=1000),
    'Decision_Tree':       DecisionTreeClassifier(random_state=42, max_depth=10),
    'Random_Forest':       RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10),
    'Gradient_Boosting':   GradientBoostingClassifier(random_state=42, max_depth=5),
    'XGBoost':             XGBClassifier(random_state=42, eval_metric='logloss', max_depth=5),
    'KNN':                 KNeighborsClassifier(n_neighbors=5)
}

for name, model in classifiers.items():
    with mlflow.start_run(run_name=name):
        # Train
        model.fit(X_train_c_sc, y_train_c)
        y_pred = model.predict(X_test_c_sc)
        y_prob = model.predict_proba(X_test_c_sc)[:, 1]

        # Metrics
        acc  = accuracy_score(y_test_c, y_pred)
        prec = precision_score(y_test_c, y_pred)
        rec  = recall_score(y_test_c, y_pred)
        f1   = f1_score(y_test_c, y_pred)
        auc  = roc_auc_score(y_test_c, y_prob)

        # Log to MLflow
        mlflow.log_param("model_type", name)
        mlflow.log_metric("accuracy",  acc)
        mlflow.log_metric("precision", prec)
        mlflow.log_metric("recall",    rec)
        mlflow.log_metric("f1_score",  f1)
        mlflow.log_metric("roc_auc",   auc)
        mlflow.sklearn.log_model(model, name)

        print(f"✅ {name} logged → Accuracy: {acc:.4f}")

# ========================
# STEP 4: MLflow - Regression
# ========================
mlflow.set_experiment("Real_Estate_Regression")
print("\n📊 Logging Regression Models to MLflow...")

regressors = {
    'Linear_Regression':  LinearRegression(),
    'Decision_Tree':      DecisionTreeRegressor(random_state=42, max_depth=10),
    'Random_Forest':      RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10),
    'Gradient_Boosting':  GradientBoostingRegressor(random_state=42, max_depth=5),
    'XGBoost':            XGBRegressor(random_state=42, max_depth=5)
}

for name, model in regressors.items():
    with mlflow.start_run(run_name=name):
        # Train
        model.fit(X_train_r_sc, y_train_r)
        y_pred = model.predict(X_test_r_sc)

        # Metrics
        rmse = np.sqrt(mean_squared_error(y_test_r, y_pred))
        mae  = mean_absolute_error(y_test_r, y_pred)
        r2   = r2_score(y_test_r, y_pred)

        # Log to MLflow
        mlflow.log_param("model_type", name)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae",  mae)
        mlflow.log_metric("r2",   r2)
        mlflow.sklearn.log_model(model, name)

        print(f"✅ {name} logged → R²: {r2:.4f}")

print("\n🎉 MLflow Tracking Complete!")
print("\n👉 To view MLflow dashboard, run this in terminal:")
print("   mlflow ui")
