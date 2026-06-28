import streamlit as st
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import accuracy_score, r2_score
import warnings
warnings.filterwarnings('ignore')

# ========================
# PAGE CONFIG
# ========================
st.set_page_config(
    page_title="Real Estate Investment Advisor",
    page_icon="🏠",
    layout="wide"
)

# ========================
# LOAD & PREPARE DATA
# ========================
@st.cache_data
def load_data():
    os.chdir(r'C:\Users\Ureka\Desktop\Real Estate Investment_Project')
    df = pd.read_csv('featured_data.csv')
    return df

@st.cache_resource
def train_models(df):
    le = LabelEncoder()
    cat_cols = ['State','City','Locality','Property_Type',
                'Furnished_Status','Facing','Owner_Type',
                'Availability_Status','Security','Amenities']
    for col in cat_cols:
        if col+'_encoded' not in df.columns:
            df[col+'_encoded'] = le.fit_transform(df[col].astype(str))

    cls_features = [
        'BHK','Size_in_SqFt','Floor_No','Total_Floors',
        'Age_of_Property','Nearby_Schools','Nearby_Hospitals',
        'Public_Transport_Accessibility','Parking_Space',
        'Amenity_Score','Is_Top_Floor','Floor_Ratio',
        'Property_Type_encoded','Furnished_Status_encoded',
        'City_encoded','State_encoded','Facing_encoded',
        'Owner_Type_encoded','Availability_Status_encoded'
    ]
    reg_features = cls_features + ['Price_per_SqFt']

    X_cls = df[cls_features]
    X_reg = df[reg_features]
    y_cls = df['Good_Investment']
    y_reg = df['Price_in_Lakhs']

    Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(X_cls, y_cls, test_size=0.2, random_state=42)
    Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

    sc = StandardScaler()
    Xc_tr_sc = sc.fit_transform(Xc_tr)
    Xc_te_sc = sc.transform(Xc_te)

    sr = StandardScaler()
    Xr_tr_sc = sr.fit_transform(Xr_tr)
    Xr_te_sc = sr.transform(Xr_te)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(Xc_tr_sc, yc_tr)

    reg = GradientBoostingRegressor(random_state=42, max_depth=5)
    reg.fit(Xr_tr_sc, yr_tr)

    cls_acc = accuracy_score(yc_te, clf.predict(Xc_te_sc))
    reg_r2  = r2_score(yr_te, reg.predict(Xr_te_sc))

    return clf, reg, sc, sr, cls_features, reg_features, cls_acc, reg_r2

# Load data
df = load_data()
clf, reg, sc, sr, cls_features, reg_features, cls_acc, reg_r2 = train_models(df)

# ========================
# SIDEBAR
# ========================
st.sidebar.image("https://img.icons8.com/color/96/home.png", width=80)
st.sidebar.title("🏠 Real Estate Advisor")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate", [
    "🏠 Home",
    "🔍 Investment Predictor",
    "📊 Data Explorer",
    "📈 Market Insights"
])

# ========================
# HOME PAGE
# ========================
if page == "🏠 Home":
    st.title("🏠 Real Estate Investment Advisor")
    st.subheader("Predict Property Profitability & Future Value")
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("📦 Total Properties", f"{len(df):,}")
    col2.metric("🏙️ Cities Covered", f"{df['City'].nunique()}")
    col3.metric("🤖 Classification Accuracy", f"{cls_acc*100:.1f}%")
    col4.metric("📈 Regression R²", f"{reg_r2:.4f}")

    st.markdown("---")
    st.markdown("### 🚀 What This App Does")
    c1, c2 = st.columns(2)
    with c1:
        st.success("### ✅ Good Investment?\nTell us about a property and we'll predict if it's a good investment!")
    with c2:
        st.info("### 💰 Future Price?\nWe predict the estimated property price based on its features!")

    st.markdown("---")
    st.markdown("### 📊 Dataset Overview")
    st.dataframe(df.head(10))

# ========================
# INVESTMENT PREDICTOR
# ========================
elif page == "🔍 Investment Predictor":
    st.title("🔍 Investment Predictor")
    st.markdown("Fill in the property details below:")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("🏗️ Property Details")
        bhk        = st.selectbox("BHK", [1, 2, 3, 4, 5])
        size       = st.slider("Size (SqFt)", 500, 5000, 1500)
        prop_type  = st.selectbox("Property Type", df['Property_Type'].unique())
        furnished  = st.selectbox("Furnished Status", df['Furnished_Status'].unique())
        facing     = st.selectbox("Facing", df['Facing'].unique())

    with col2:
        st.subheader("🏢 Building Details")
        floor_no     = st.slider("Floor Number", 0, 30, 5)
        total_floors = st.slider("Total Floors", 1, 30, 10)
        age          = st.slider("Age of Property (years)", 1, 35, 5)
        owner_type   = st.selectbox("Owner Type", df['Owner_Type'].unique())
        availability = st.selectbox("Availability", df['Availability_Status'].unique())

    with col3:
        st.subheader("🏥 Nearby Amenities")
        schools    = st.slider("Nearby Schools",   1, 10, 5)
        hospitals  = st.slider("Nearby Hospitals", 1, 10, 5)
        transport  = st.slider("Public Transport", 1, 10, 5)
        parking    = st.slider("Parking Spaces",   0, 5,  1)
        price_sqft = st.slider("Price per SqFt",   50, 500, 150)

    st.markdown("---")

    # Location
    col4, col5, col6 = st.columns(3)
    with col4:
        state    = st.selectbox("State",    df['State'].unique())
    with col5:
        city     = st.selectbox("City",     df['City'].unique())
    with col6:
        security = st.selectbox("Security", df['Security'].unique())

    amenities = st.selectbox("Amenities", df['Amenities'].unique())

    st.markdown("---")

    if st.button("🔮 Predict Now!", use_container_width=True):

        # Encode inputs
        def encode(col, val):
            return int(df[col].astype('category').cat.codes[df[col]==val].iloc[0]) if val in df[col].values else 0

        amenity_score = schools + hospitals + transport + parking
        is_top_floor  = 1 if floor_no == total_floors else 0
        floor_ratio   = floor_no / total_floors if total_floors > 0 else 0

        cls_input = [[
            bhk, size, floor_no, total_floors, age,
            schools, hospitals, transport, parking,
            amenity_score, is_top_floor, floor_ratio,
            encode('Property_Type', prop_type),
            encode('Furnished_Status', furnished),
            encode('City', city),
            encode('State', state),
            encode('Facing', facing),
            encode('Owner_Type', owner_type),
            encode('Availability_Status', availability)
        ]]

        reg_input = cls_input[0] + [price_sqft]

        cls_scaled = sc.transform(cls_input)
        reg_scaled = sr.transform([reg_input])

        prediction  = clf.predict(cls_scaled)[0]
        confidence  = clf.predict_proba(cls_scaled)[0][prediction]
        price_pred  = reg.predict(reg_scaled)[0]
        future_price = price_pred * (1.08 ** 5)

        st.markdown("## 🎯 Prediction Results")
        r1, r2, r3 = st.columns(3)

        if prediction == 1:
            r1.success(f"### ✅ GOOD INVESTMENT!\nConfidence: {confidence*100:.1f}%")
        else:
            r1.error(f"### ❌ NOT A GOOD INVESTMENT\nConfidence: {confidence*100:.1f}%")

        r2.info(f"### 💰 Estimated Price\n₹ {price_pred:.1f} Lakhs")
        r3.warning(f"### 📈 Price After 5 Years\n₹ {future_price:.1f} Lakhs")

        st.markdown("---")
        growth = future_price - price_pred
        st.metric("💹 Expected Growth in 5 Years",
                  f"₹ {growth:.1f} Lakhs",
                  f"+{(growth/price_pred)*100:.1f}%")

# ========================
# DATA EXPLORER
# ========================
elif page == "📊 Data Explorer":
    st.title("📊 Data Explorer")
    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        state_filter = st.multiselect("Filter by State", df['State'].unique())
    with col2:
        bhk_filter = st.multiselect("Filter by BHK", sorted(df['BHK'].unique()))

    filtered = df.copy()
    if state_filter:
        filtered = filtered[filtered['State'].isin(state_filter)]
    if bhk_filter:
        filtered = filtered[filtered['BHK'].isin(bhk_filter)]

    st.write(f"Showing {len(filtered):,} properties")
    st.dataframe(filtered[['City','State','Property_Type','BHK',
                            'Size_in_SqFt','Price_in_Lakhs',
                            'Price_per_SqFt','Good_Investment']].head(100))

    st.markdown("---")
    st.subheader("📈 Price Distribution")
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.histplot(filtered['Price_in_Lakhs'], bins=50, color='steelblue', ax=ax)
    ax.set_xlabel("Price in Lakhs")
    st.pyplot(fig)

# ========================
# MARKET INSIGHTS
# ========================
elif page == "📈 Market Insights":
    st.title("📈 Market Insights")
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🏙️ Top 10 Cities by Avg Price")
        city_price = df.groupby('City')['Price_in_Lakhs'].mean().sort_values(ascending=False).head(10)
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(x=city_price.values, y=city_price.index, palette='viridis', ax=ax)
        ax.set_xlabel("Average Price (Lakhs)")
        st.pyplot(fig)

    with col2:
        st.subheader("🏠 Property Type Distribution")
        fig, ax = plt.subplots(figsize=(8, 5))
        df['Property_Type'].value_counts().plot(kind='pie', autopct='%1.1f%%', ax=ax)
        ax.set_ylabel("")
        st.pyplot(fig)

    st.markdown("---")
    col3, col4 = st.columns(2)

    with col3:
        st.subheader("💰 Price by Furnished Status")
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.boxplot(x='Furnished_Status', y='Price_in_Lakhs', data=df, palette='pastel', ax=ax)
        st.pyplot(fig)

    with col4:
        st.subheader("📊 Good Investment by BHK")
        bhk_inv = df.groupby('BHK')['Good_Investment'].mean() * 100
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.barplot(x=bhk_inv.index, y=bhk_inv.values, palette='Set2', ax=ax)
        ax.set_ylabel("% Good Investment")
        ax.set_xlabel("BHK")
        st.pyplot(fig)

    st.markdown("---")
    st.subheader("🗺️ Average Price by State")
    state_price = df.groupby('State')['Price_in_Lakhs'].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(14, 5))
    sns.barplot(x=state_price.index, y=state_price.values, palette='coolwarm', ax=ax)
    ax.set_xlabel("State")
    ax.set_ylabel("Avg Price (Lakhs)")
    plt.xticks(rotation=45)
    st.pyplot(fig)