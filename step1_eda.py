import pandas as pd
import sqlite3
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load data
df = pd.read_csv('telco_churn.csv')

# Clean TotalCharges (it has some empty strings)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'] = df['TotalCharges'].fillna(0)

# 1. SQL Aggregation (Simulating the request)
# We'll use sqlite3 to demonstrate SQL skills as requested.
conn = sqlite3.connect(':memory:')
df.to_sql('customers', conn, index=False)

query = """
SELECT 
    Contract,
    InternetService,
    COUNT(customerID) as TotalCustomers,
    AVG(tenure) as AvgTenure,
    AVG(MonthlyCharges) as AvgMonthlyCharges,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(customerID) as ChurnRate
FROM customers
GROUP BY Contract, InternetService
ORDER BY ChurnRate DESC
"""

sql_agg = pd.read_sql_query(query, conn)
print("SQL Aggregation Result (Churn Rate by Contract and Internet Service):")
print(sql_agg)
sql_agg.to_csv('sql_aggregation_results.csv', index=False)

# 2. Exploratory Data Analysis (EDA)
sns.set(style="whitegrid")
plt.figure(figsize=(10, 6))

# Churn Distribution
plt.subplot(1, 2, 1)
sns.countplot(x='Churn', data=df, palette='viridis')
plt.title('Churn Distribution')

# Churn by Contract
plt.subplot(1, 2, 2)
sns.countplot(x='Contract', hue='Churn', data=df, palette='magma')
plt.title('Churn by Contract Type')

plt.tight_layout()
plt.savefig('eda_churn_overview.png')
plt.close()

# Tenure vs Churn
plt.figure(figsize=(10, 6))
sns.kdeplot(df[df['Churn'] == 'No']['tenure'], label='No Churn', fill=True)
sns.kdeplot(df[df['Churn'] == 'Yes']['tenure'], label='Churn', fill=True)
plt.title('Tenure Distribution by Churn')
plt.legend()
plt.savefig('eda_tenure_churn.png')
plt.close()

print("EDA visualizations saved.")
