import pandas as pd
import numpy as np
import os

# Tell Python exactly where your files are
os.chdir(r'C:\Users\Ureka\Desktop\Real Estate Investment_Project')

# Verify we're in the right folder
print("📁 Current folder:", os.getcwd())
print("📄 Files here:", os.listdir())

# Load the dataset
df = pd.read_csv('Data/india_housing_prices.csv')
print("✅ Dataset loaded!")
print("Original Shape:", df.shape)

# ========================
# STEP 2: Check Duplicates
# ========================
duplicates = df.duplicated().sum()
print(f"\n🔍 Duplicate rows found: {duplicates}")

# Remove duplicates if any
df = df.drop_duplicates()
print(f"✅ After removing duplicates: {df.shape}")

# ========================
# STEP 3: Check Missing Values
# ========================
print("\n🔍 Missing Values:")
print(df.isnull().sum())

# ========================
# STEP 4: Remove Outliers
# ========================
print("\n🔍 Removing Outliers...")

# Remove extreme prices (below 1% and above 99%)
low_price = df['Price_in_Lakhs'].quantile(0.01)
high_price = df['Price_in_Lakhs'].quantile(0.99)
df = df[(df['Price_in_Lakhs'] >= low_price) & 
        (df['Price_in_Lakhs'] <= high_price)]
print(f"✅ After removing price outliers: {df.shape}")

# Remove extreme sizes
low_size = df['Size_in_SqFt'].quantile(0.01)
high_size = df['Size_in_SqFt'].quantile(0.99)
df = df[(df['Size_in_SqFt'] >= low_size) & 
        (df['Size_in_SqFt'] <= high_size)]
print(f"✅ After removing size outliers: {df.shape}")

# ========================
# STEP 5: Fix Data Types
# ========================
print("\n🔍 Fixing Data Types...")

# Make sure numeric columns are correct type
df['BHK'] = df['BHK'].astype(int)
df['Floor_No'] = df['Floor_No'].astype(int)
df['Total_Floors'] = df['Total_Floors'].astype(int)
df['Year_Built'] = df['Year_Built'].astype(int)

print("✅ Data types fixed!")
print(df.dtypes)

# ========================
# STEP 6: Clean Text Columns
# ========================
print("\n🔍 Cleaning text columns...")

# Remove extra spaces from text columns
text_cols = ['State', 'City', 'Locality', 'Property_Type', 
             'Furnished_Status', 'Facing', 'Owner_Type', 
             'Availability_Status']

for col in text_cols:
    df[col] = df[col].str.strip()

print("✅ Text columns cleaned!")

# ========================
# STEP 7: Save Cleaned Data
# ========================
df.to_csv('cleaned_data.csv', index=False)
print("\n✅ Cleaned data saved as 'cleaned_data.csv'!")
print("Final Shape:", df.shape)
print("\n🎉 Data Cleaning Complete!")