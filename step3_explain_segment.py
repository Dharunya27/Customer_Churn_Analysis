import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

# Load data and model
df = pd.read_csv('telco_churn.csv')
model = joblib.load('churn_model.pkl')
scaler = joblib.load('scaler.pkl')

# Preprocessing for segmentation
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'] = df['TotalCharges'].fillna(0)

# 1. Model Explainability with SHAP
# Get feature names from the original df (excluding customerID and Churn)
feature_names = df.drop(['customerID', 'Churn'], axis=1).columns

# Prepare sample for SHAP
X_sample = df.drop(['customerID', 'Churn'], axis=1)
# Encode categorical features for the model
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
for col in X_sample.select_dtypes(include=['object']).columns:
    X_sample[col] = le.fit_transform(X_sample[col])

X_sample_scaled = scaler.transform(X_sample)

# Use a smaller sample for SHAP to speed up execution
X_shap_sample = X_sample_scaled[:200]
X_shap_display = X_sample.iloc[:200]

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_shap_sample)

# Plot SHAP summary
plt.figure(figsize=(10, 6))
# For binary classification, shap_values might be a list or array
if isinstance(shap_values, list):
    shap.summary_plot(shap_values[1], X_shap_display, show=False)
else:
    shap.summary_plot(shap_values, X_shap_display, show=False)
plt.title('Feature Importance (SHAP)')
plt.tight_layout()
plt.savefig('shap_summary.png')
plt.close()

# 2. Customer Segmentation
# Define segments based on Churn Probability and Tenure
# Get churn probabilities
probs = model.predict_proba(X_sample_scaled)[:, 1]
df['ChurnProbability'] = probs

def segment_customer(row):
    if row['Churn'] == 'Yes':
        return 'Churned'
    elif row['ChurnProbability'] > 0.6:
        return 'At Risk'
    elif row['tenure'] > 48 and row['ChurnProbability'] < 0.2:
        return 'Loyal'
    elif row['tenure'] < 12 and row['ChurnProbability'] < 0.3:
        return 'New/Low Risk'
    else:
        return 'Standard'

df['Segment'] = df.apply(segment_customer, axis=1)

# Save segmentation results
segment_counts = df['Segment'].value_counts()
print("Customer Segments:")
print(segment_counts)
df.to_csv('customer_segmentation.csv', index=False)

# Visualization of Segments
plt.figure(figsize=(10, 6))
segment_counts.plot(kind='bar', color='skyblue')
plt.title('Customer Segments Distribution')
plt.ylabel('Number of Customers')
plt.savefig('segmentation_distribution.png')
plt.close()

print("Explainability and Segmentation complete.")
