============================================================
PROJECT: TELECOM CUSTOMER CHURN ANALYSIS & PREDICTION
============================================================

Overview:
This project implements an end-to-end machine learning pipeline to predict customer churn for a telecom provider. It includes data exploration, SQL-based aggregation, predictive modeling, and an interactive web dashboard.

------------------------------------------------------------
1. FOLDER STRUCTURE
------------------------------------------------------------
- telco_churn.csv            : Raw dataset (IBM Telco Churn)
- step1_eda.py               : Data cleaning and SQL-style aggregation
- step2_modeling.py          : Training the Random Forest model
- step3_explain_segment.py   : Model explainability (SHAP) and segmentation
- app.py                     : Streamlit Web Dashboard
- churn_model.pkl            : Saved Machine Learning model
- scaler.pkl                 : Saved data scaler
- customer_churn_report.md   : Technical analysis report
- sql_aggregation_results.csv: Insights from SQL aggregation
- customer_segmentation.csv  : Final customer list with risk segments

------------------------------------------------------------
2. PREREQUISITES
------------------------------------------------------------
Ensure you have Python installed. Install the required libraries using pip:

pip install pandas scikit-learn matplotlib seaborn joblib shap streamlit

------------------------------------------------------------
3. HOW TO RUN
------------------------------------------------------------

Step A: Run the Data Analysis
python step1_eda.py

Step B: Train the Prediction Model
python step2_modeling.py

Step C: Generate Explainability & Segments
python step3_explain_segment.py

Step D: Launch the Web Dashboard (The "Website")
streamlit run app.py

------------------------------------------------------------
4. KEY FEATURES
------------------------------------------------------------
- SQL Insights: Identified high-risk contract types and services.
- ML Model: 79.6% accurate Random Forest classifier.
- Explainability: SHAP values used to interpret model decisions.
- Segmentation: Customers categorized into At Risk, Loyal, and New segments.
- Interactive UI: Real-time churn prediction tool in the dashboard.

------------------------------------------------------------
