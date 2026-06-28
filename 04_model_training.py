import pandas as pd
import numpy as np
import os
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
print("✅ Featured data loaded!")
print("Shape:", df.shape)

# ========================
# STEP 2: Prepare Features
# ========================
# Features for Classification (no price info)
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

# Features for Regression (include price per sqft)
reg_features = [
    'BHK', 'Size_in_SqFt', 'Price_per_SqFt',
    'Floor_No', 'Total_Floors', 'Age_of_Property',
    'Nearby_Schools', 'Nearby_Hospitals',
    'Public_Transport_Accessibility', 'Parking_Space',
    'Amenity_Score', 'Is_Top_Floor', 'Floor_Ratio',
    'Property_Type_encoded', 'Furnished_Status_encoded',
    'City_encoded', 'State_encoded', 'Facing_encoded',
    'Owner_Type_encoded', 'Availability_Status_encoded'
]

X_cls = df[cls_features]
X_reg = df[reg_features]
y_cls = df['Good_Investment']
y_reg = df['Price_in_Lakhs']

print(f"✅ Classification features: {X_cls.shape}")
print(f"✅ Regression features:     {X_reg.shape}")

# ========================
# STEP 3: Split Data
# ========================
print("\n🔧 Splitting data...")

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X_cls, y_cls, test_size=0.2, random_state=42)

X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42)

print(f"✅ Train: {X_train_c.shape[0]} rows")
print(f"✅ Test:  {X_test_c.shape[0]} rows")

# ========================
# STEP 4: Scale Features
# ========================
scaler_c = StandardScaler()
X_train_c_sc = scaler_c.fit_transform(X_train_c)
X_test_c_sc  = scaler_c.transform(X_test_c)

scaler_r = StandardScaler()
X_train_r_sc = scaler_r.fit_transform(X_train_r)
X_test_r_sc  = scaler_r.transform(X_test_r)
print("✅ Features scaled!")

# ========================
# STEP 5: Classification Models
# ========================
print("\n" + "="*50)
print("📊 CLASSIFICATION MODELS")
print("="*50)

classifiers = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Decision Tree':       DecisionTreeClassifier(random_state=42, max_depth=10),
    'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10),
    'Gradient Boosting':   GradientBoostingClassifier(random_state=42, max_depth=5),
    'XGBoost':             XGBClassifier(random_state=42, eval_metric='logloss', max_depth=5),
    'KNN':                 KNeighborsClassifier(n_neighbors=5)
}

class_results = {}

for name, model in classifiers.items():
    print(f"\n🔄 Training {name}...")
    model.fit(X_train_c_sc, y_train_c)
    y_pred = model.predict(X_test_c_sc)
    y_prob = model.predict_proba(X_test_c_sc)[:, 1]

    class_results[name] = {
        'Accuracy':  accuracy_score(y_test_c, y_pred),
        'Precision': precision_score(y_test_c, y_pred),
        'Recall':    recall_score(y_test_c, y_pred),
        'F1':        f1_score(y_test_c, y_pred),
        'ROC_AUC':   roc_auc_score(y_test_c, y_prob)
    }

    for metric, value in class_results[name].items():
        print(f"  ✅ {metric}: {value:.4f}")

print("\n" + "="*50)
print("🏆 BEST CLASSIFICATION MODEL")
print("="*50)
best_cls = max(class_results, key=lambda x: class_results[x]['Accuracy'])
print(f"🥇 {best_cls} → Accuracy: {class_results[best_cls]['Accuracy']:.4f}")

# ========================
# STEP 6: Regression Models
# ========================
print("\n" + "="*50)
print("📊 REGRESSION MODELS")
print("="*50)

regressors = {
    'Linear Regression':  LinearRegression(),
    'Decision Tree':      DecisionTreeRegressor(random_state=42, max_depth=10),
    'Random Forest':      RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10),
    'Gradient Boosting':  GradientBoostingRegressor(random_state=42, max_depth=5),
    'XGBoost':            XGBRegressor(random_state=42, max_depth=5)
}

reg_results = {}

for name, model in regressors.items():
    print(f"\n🔄 Training {name}...")
    model.fit(X_train_r_sc, y_train_r)
    y_pred = model.predict(X_test_r_sc)

    reg_results[name] = {
        'RMSE': np.sqrt(mean_squared_error(y_test_r, y_pred)),
        'MAE':  mean_absolute_error(y_test_r, y_pred),
        'R2':   r2_score(y_test_r, y_pred)
    }

    for metric, value in reg_results[name].items():
        print(f"  ✅ {metric}: {value:.4f}")

print("\n" + "="*50)
print("🏆 BEST REGRESSION MODEL")
print("="*50)
best_reg = max(reg_results, key=lambda x: reg_results[x]['R2'])
print(f"🥇 {best_reg} → R²: {reg_results[best_reg]['R2']:.4f}")

# ========================
# STEP 7: Save Results
# ========================
pd.DataFrame(class_results).T.to_csv('classification_results.csv')
pd.DataFrame(reg_results).T.to_csv('regression_results.csv')

print("\n📊 Classification Summary:")
print(pd.DataFrame(class_results).T.round(4))

print("\n📊 Regression Summary:")
print(pd.DataFrame(reg_results).T.round(4))

print("\n🎉 Model Training Complete!")