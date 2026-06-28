import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# =====================
# STEP 1: Load the Data
# =====================
df = pd.read_csv('data/india_housing_prices.csv')

print("✅ Dataset loaded successfully!")
print("Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

print("\nColumn Names:")
for col in df.columns:
    print("→", col)

print("\nBasic Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nBasic Statistics:")
print(df.describe())


# ========================
# STEP 2: Basic Exploration
# ========================
print("\n--- First 5 Rows ---")
print(df.head())

print("\n--- Column Names ---")
for col in df.columns:
    print("→", col)

print("\n--- Missing Values ---")
print(df.isnull().sum())

print("\n--- Basic Statistics ---")
print(df.describe())


# ========================
# STEP 3: EDA Charts
# ========================

# Chart 1: Distribution of Property Prices
plt.figure(figsize=(10, 5))
sns.histplot(df['Price_in_Lakhs'], bins=50, color='steelblue')
plt.title('Distribution of Property Prices')
plt.xlabel('Price in Lakhs')
plt.ylabel('Number of Properties')
plt.tight_layout()
plt.savefig('chart1_price_distribution.png')
plt.show()
print("✅ Chart 1 saved!")

# Chart 2: Price per SqFt by Property Type
plt.figure(figsize=(10, 5))
sns.boxplot(x='Property_Type', y='Price_per_SqFt', data=df)
plt.title('Price per SqFt by Property Type')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('chart2_price_by_property_type.png')
plt.show()
print("✅ Chart 2 saved!")

# Chart 3: Average Price by City (Top 10)
plt.figure(figsize=(12, 5))
city_price = df.groupby('City')['Price_in_Lakhs'].mean().sort_values(ascending=False).head(10)
sns.barplot(x=city_price.index, y=city_price.values, palette='viridis')
plt.title('Top 10 Cities by Average Property Price')
plt.xlabel('City')
plt.ylabel('Average Price in Lakhs')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('chart3_top_cities.png')
plt.show()
print("✅ Chart 3 saved!")

# Chart 4: Correlation Heatmap
plt.figure(figsize=(12, 8))
numeric_cols = df.select_dtypes(include=np.number).drop('ID', axis=1)
sns.heatmap(numeric_cols.corr(), annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Correlation Between Features')
plt.tight_layout()
plt.savefig('chart4_correlation.png')
plt.show()
print("✅ Chart 4 saved!")

print("\n🎉 All charts created and saved!")


# ========================
# STEP 4: More EDA Charts
# ========================

# Chart 5: Property Size Distribution
plt.figure(figsize=(10, 5))
sns.histplot(df['Size_in_SqFt'], bins=50, color='green')
plt.title('Distribution of Property Sizes')
plt.xlabel('Size in SqFt')
plt.ylabel('Number of Properties')
plt.tight_layout()
plt.savefig('chart5_size_distribution.png')
plt.show()
print("✅ Chart 5 saved!")

# Chart 6: BHK Distribution across Cities (Top 5 Cities)
plt.figure(figsize=(12, 5))
top5_cities = df['City'].value_counts().head(5).index
df_top5 = df[df['City'].isin(top5_cities)]
sns.countplot(x='City', hue='BHK', data=df_top5, palette='Set2')
plt.title('BHK Distribution in Top 5 Cities')
plt.xlabel('City')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('chart6_bhk_by_city.png')
plt.show()
print("✅ Chart 6 saved!")

# Chart 7: Price by Furnished Status
plt.figure(figsize=(8, 5))
sns.boxplot(x='Furnished_Status', y='Price_in_Lakhs', data=df, palette='pastel')
plt.title('Price by Furnished Status')
plt.xlabel('Furnished Status')
plt.ylabel('Price in Lakhs')
plt.tight_layout()
plt.savefig('chart7_price_by_furnished.png')
plt.show()
print("✅ Chart 7 saved!")

# Chart 8: Nearby Schools vs Price per SqFt
plt.figure(figsize=(10, 5))
sns.scatterplot(x='Nearby_Schools', y='Price_per_SqFt', data=df, alpha=0.3, color='purple')
plt.title('Nearby Schools vs Price per SqFt')
plt.xlabel('Number of Nearby Schools')
plt.ylabel('Price per SqFt')
plt.tight_layout()
plt.savefig('chart8_schools_vs_price.png')
plt.show()
print("✅ Chart 8 saved!")

# Chart 9: Owner Type Distribution
plt.figure(figsize=(8, 5))
df['Owner_Type'].value_counts().plot(kind='pie', autopct='%1.1f%%', colors=['#ff9999','#66b3ff','#99ff99'])
plt.title('Owner Type Distribution')
plt.ylabel('')
plt.tight_layout()
plt.savefig('chart9_owner_type.png')
plt.show()
print("✅ Chart 9 saved!")

# Chart 10: Availability Status Count
plt.figure(figsize=(8, 5))
sns.countplot(x='Availability_Status', data=df, palette='Set1')
plt.title('Property Availability Status')
plt.xlabel('Availability Status')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('chart10_availability.png')
plt.show()
print("✅ Chart 10 saved!")

print("\n🎉 All 10 charts completed!")