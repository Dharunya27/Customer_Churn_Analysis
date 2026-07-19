import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns

# Set page configuration
st.set_page_config(page_title="Telecom Churn Analysis", layout="wide")

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        padding: 20px;
    }
    .metric-box {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    </style>
    """, unsafe_allow_html=True)

# Title
st.title("📊 Telecom Customer Churn Analysis Dashboard")
st.markdown("---")

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv('telco_churn.csv')
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(0)
    return df

@st.cache_resource
def load_model():
    model = joblib.load('churn_model.pkl')
    scaler = joblib.load('scaler.pkl')
    return model, scaler

# Load resources
df = load_data()
model, scaler = load_model()

# Sidebar Navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Select a Page:", ["📈 Dashboard", "🔮 Predict Churn", "📊 Customer Segments", "📋 Data Overview"])

# ============ PAGE 1: DASHBOARD ============
if page == "📈 Dashboard":
    st.header("Executive Summary")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_customers = len(df)
        st.metric("Total Customers", f"{total_customers:,}")
    
    with col2:
        churned = len(df[df['Churn'] == 'Yes'])
        churn_rate = (churned / total_customers) * 100
        st.metric("Churned Customers", f"{churned:,}", f"{churn_rate:.1f}%")
    
    with col3:
        avg_tenure = df['tenure'].mean()
        st.metric("Avg Tenure (months)", f"{avg_tenure:.1f}")
    
    with col4:
        avg_charges = df['MonthlyCharges'].mean()
        st.metric("Avg Monthly Charges", f"${avg_charges:.2f}")
    
    st.markdown("---")
    
    # Visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Churn by Contract Type")
        churn_contract = df.groupby('Contract')['Churn'].apply(lambda x: (x == 'Yes').sum() / len(x) * 100)
        fig, ax = plt.subplots(figsize=(8, 5))
        churn_contract.plot(kind='bar', color=['#D62828', '#0077B6', '#003E1F'], ax=ax)
        ax.set_title("Churn Rate by Contract Type", fontsize=14, fontweight='bold')
        ax.set_ylabel("Churn Rate (%)")
        ax.set_xlabel("Contract Type")
        plt.xticks(rotation=45)
        st.pyplot(fig)
    
    with col2:
        st.subheader("Churn by Internet Service")
        churn_internet = df.groupby('InternetService')['Churn'].apply(lambda x: (x == 'Yes').sum() / len(x) * 100)
        fig, ax = plt.subplots(figsize=(8, 5))
        churn_internet.plot(kind='bar', color=['#0077B6', '#D62828', '#003E1F'], ax=ax)
        ax.set_title("Churn Rate by Internet Service", fontsize=14, fontweight='bold')
        ax.set_ylabel("Churn Rate (%)")
        ax.set_xlabel("Internet Service")
        plt.xticks(rotation=45)
        st.pyplot(fig)

# ============ PAGE 2: PREDICT CHURN ============
elif page == "🔮 Predict Churn":
    st.header("Predict Customer Churn Risk")
    st.markdown("Enter customer details below to predict churn probability:")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        tenure = st.slider("Tenure (months)", 0, 72, 24)
        monthly_charges = st.slider("Monthly Charges ($)", 0, 150, 65)
        total_charges = st.number_input("Total Charges ($)", 0, 10000, 1500)
    
    with col2:
        contract = st.selectbox("Contract Type", df['Contract'].unique())
        internet_service = st.selectbox("Internet Service", df['InternetService'].unique())
        tech_support = st.selectbox("Tech Support", ['Yes', 'No'])
    
    with col3:
        online_security = st.selectbox("Online Security", ['Yes', 'No'])
        payment_method = st.selectbox("Payment Method", df['PaymentMethod'].unique())
        senior_citizen = st.selectbox("Senior Citizen", ['Yes', 'No'])
    
    # Prepare input for prediction
    if st.button("🔍 Predict Churn Risk"):
        # We need ALL 19 features in the exact order the model was trained on
        # These are the columns from the original training set (excluding customerID and Churn)
        feature_columns = [
            'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure', 
            'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity', 
            'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 
            'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod', 
            'MonthlyCharges', 'TotalCharges'
        ]
        
        # Create dictionary with inputs and default values for missing columns
        input_data = {
            'gender': 'Male',
            'SeniorCitizen': 1 if senior_citizen == 'Yes' else 0,
            'Partner': 'No',
            'Dependents': 'No',
            'tenure': tenure,
            'PhoneService': 'Yes',
            'MultipleLines': 'No',
            'InternetService': internet_service,
            'OnlineSecurity': online_security,
            'OnlineBackup': 'No',
            'DeviceProtection': 'No',
            'TechSupport': tech_support,
            'StreamingTV': 'No',
            'StreamingMovies': 'No',
            'Contract': contract,
            'PaperlessBilling': 'Yes',
            'PaymentMethod': payment_method,
            'MonthlyCharges': monthly_charges,
            'TotalCharges': total_charges
        }
        
        # Convert to DataFrame in the correct order
        sample = pd.DataFrame([input_data])[feature_columns]
        
        # Encode categorical variables exactly like the training phase
        # Note: In a real app, we should use the same LabelEncoders from training, 
        # but here we'll use a simple mapping to match the training script's behavior
        
        encoding_map = {
            'gender': {'Male': 1, 'Female': 0},
            'Partner': {'Yes': 1, 'No': 0},
            'Dependents': {'Yes': 1, 'No': 0},
            'PhoneService': {'Yes': 1, 'No': 0},
            'MultipleLines': {'Yes': 2, 'No': 0, 'No phone service': 1},
            'InternetService': {'Fiber optic': 1, 'DSL': 0, 'No': 2},
            'OnlineSecurity': {'Yes': 2, 'No': 0, 'No internet service': 1},
            'OnlineBackup': {'Yes': 2, 'No': 0, 'No internet service': 1},
            'DeviceProtection': {'Yes': 2, 'No': 0, 'No internet service': 1},
            'TechSupport': {'Yes': 2, 'No': 0, 'No internet service': 1},
            'StreamingTV': {'Yes': 2, 'No': 0, 'No internet service': 1},
            'StreamingMovies': {'Yes': 2, 'No': 0, 'No internet service': 1},
            'Contract': {'Month-to-month': 0, 'One year': 1, 'Two year': 2},
            'PaperlessBilling': {'Yes': 1, 'No': 0},
            'PaymentMethod': {
                'Electronic check': 2, 
                'Mailed check': 3, 
                'Bank transfer (automatic)': 0, 
                'Credit card (automatic)': 1
            }
        }
        
        for col, mapping in encoding_map.items():
            if col in sample.columns:
                sample[col] = sample[col].map(mapping)
        
        # Scale and predict
        try:
            sample_scaled = scaler.transform(sample)
            churn_prob = model.predict_proba(sample_scaled)[0][1]
            
            # Display result
            st.markdown("---")
            st.subheader("Prediction Result")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if churn_prob > 0.6:
                    st.error(f"⚠️ **HIGH RISK** - Churn Probability: {churn_prob*100:.1f}%")
                    st.write("**Recommendation**: Immediate intervention needed. Consider personalized retention offer.")
                elif churn_prob > 0.3:
                    st.warning(f"⚠️ **MEDIUM RISK** - Churn Probability: {churn_prob*100:.1f}%")
                    st.write("**Recommendation**: Monitor closely. Engage with customer through proactive support.")
                else:
                    st.success(f"✅ **LOW RISK** - Churn Probability: {churn_prob*100:.1f}%")
                    st.write("**Recommendation**: Customer is likely to stay. Focus on satisfaction and upselling.")
            
            with col2:
                # Gauge chart
                fig, ax = plt.subplots(figsize=(6, 2))
                ax.barh(['Risk'], [churn_prob*100], color='#D62828', height=0.5)
                ax.set_xlim(0, 100)
                ax.set_xlabel("Probability (%)")
                st.pyplot(fig)
        except Exception as e:
            st.error(f"Error during prediction: {e}")
            st.write("Ensure the model and scaler files match the expected feature count (19).")

# ============ PAGE 3: CUSTOMER SEGMENTS ============
elif page == "📊 Customer Segments":
    st.header("Customer Segmentation Analysis")
    
    try:
        seg_df = pd.read_csv('customer_segmentation.csv')
        segment_counts = seg_df['Segment'].value_counts()
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Segment Distribution")
            fig, ax = plt.subplots(figsize=(8, 6))
            segment_counts.plot(kind='bar', color='#0077B6', ax=ax)
            plt.xticks(rotation=45)
            st.pyplot(fig)
        
        with col2:
            st.subheader("Segment Breakdown")
            for segment, count in segment_counts.items():
                st.write(f"**{segment}**: {count:,} customers")
    except:
        st.warning("Customer segmentation file not found. Please run 'step3_explain_segment.py' first.")

# ============ PAGE 4: DATA OVERVIEW ============
elif page == "📋 Data Overview":
    st.header("Dataset Overview")
    st.dataframe(df.head(20))
    st.subheader("Statistics")
    st.dataframe(df.describe())

st.markdown("---")
st.markdown("**Dashboard created for Telecom Churn Analysis Project**")
