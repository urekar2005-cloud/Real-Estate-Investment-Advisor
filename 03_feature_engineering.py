import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder

# ========================
# STEP 1: Load Cleaned Data
# ========================
os.chdir(r'C:\Users\Ureka\Desktop\Real Estate Investment_Project')
df = pd.read_csv('cleaned_data.csv')
print("✅ Cleaned data loaded!")
print("Shape:", df.shape)

# ========================
# STEP 2: Create New Features
# ========================
print("\n🔧 Creating new features...")

# Feature 1: Price per SqFt
if 'Price_per_SqFt' not in df.columns:
    df['Price_per_SqFt'] = df['Price_in_Lakhs'] / df['Size_in_SqFt']
print("✅ Price_per_SqFt done!")

# Feature 2: Amenity Score
df['Nearby_Schools'] = pd.to_numeric(df['Nearby_Schools'], errors='coerce').fillna(0)
df['Nearby_Hospitals'] = pd.to_numeric(df['Nearby_Hospitals'], errors='coerce').fillna(0)
df['Public_Transport_Accessibility'] = pd.to_numeric(df['Public_Transport_Accessibility'], errors='coerce').fillna(0)
df['Parking_Space'] = pd.to_numeric(df['Parking_Space'], errors='coerce').fillna(0)

df['Amenity_Score'] = (
    df['Nearby_Schools'] +
    df['Nearby_Hospitals'] +
    df['Public_Transport_Accessibility'] +
    df['Parking_Space']
)
print("✅ Amenity_Score done!")

# Feature 3: Age Category
df['Age_Category'] = pd.cut(
    df['Age_of_Property'],
    bins=[0, 5, 10, 20, 100],
    labels=['New', 'Relatively New', 'Old', 'Very Old']
)
print("✅ Age_Category done!")

# Feature 4: Is Top Floor
df['Is_Top_Floor'] = (df['Floor_No'] == df['Total_Floors']).astype(int)
print("✅ Is_Top_Floor done!")

# Feature 5: Floor Ratio
df['Floor_Ratio'] = df['Floor_No'] / df['Total_Floors']
print("✅ Floor_Ratio done!")

# ========================
# STEP 3: Create Target Variables
# ========================
print("\n🎯 Creating Target Variables...")

# Target 1: Future Price after 5 years (8% annual growth)
df['Future_Price_5Y'] = df['Price_in_Lakhs'] * (1.08 ** 5)
df['Future_Price_5Y'] = df['Future_Price_5Y'].round(2)
print("✅ Future_Price_5Y done!")

# Target 2: Good Investment
# Simple rule: below median price per sqft = good investment
median_ppsf = df['Price_per_SqFt'].median()
df['Good_Investment'] = (df['Price_per_SqFt'] <= median_ppsf).astype(int)

good  = df['Good_Investment'].sum()
total = len(df)
print(f"✅ Good_Investment done!")
print(f"   Good:     {good} ({good/total*100:.1f}%)")
print(f"   Not Good: {total-good} ({(total-good)/total*100:.1f}%)")

# ========================
# STEP 4: Encode Categorical Columns
# ========================
print("\n🔧 Encoding categorical columns...")

le = LabelEncoder()
categorical_cols = [
    'State', 'City', 'Locality', 'Property_Type',
    'Furnished_Status', 'Facing', 'Owner_Type',
    'Availability_Status', 'Security', 'Amenities'
]

for col in categorical_cols:
    df[col + '_encoded'] = le.fit_transform(df[col].astype(str))
    print(f"✅ {col} encoded!")

# ========================
# STEP 5: Save Final Data
# ========================
df.to_csv('featured_data.csv', index=False)
print("\n✅ Saved as 'featured_data.csv'!")
print("Final Shape:", df.shape)
print("\n🎉 Feature Engineering Complete!")