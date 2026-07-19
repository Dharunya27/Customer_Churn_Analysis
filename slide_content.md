# Telecom Customer Churn Analysis

## Project Objective and Overview
- Goal: Predict customer churn and derive actionable retention strategies
- Industry: Telecom (Highly competitive environment)
- Key Tools: Python (Scikit-learn, SHAP), SQL, and Data Visualization
- Dataset: IBM Telco Customer Churn (7,043 customers, 21 features)

## SQL Insights: High Churn in Month-to-Month Contracts
- Analysis of Churn Rate by Contract and Internet Service
- Month-to-Month Fiber Optic customers have the highest churn rate (54.6%)
- Two-year contracts show the lowest churn rates (less than 8%)
- Longer contract terms significantly correlate with higher customer retention

## EDA: Tenure is a Critical Predictor of Retention
- Visualizing churn distribution across the customer base
- Strong inverse relationship between tenure and churn probability
- Most churn occurs within the first 12 months of service
- High-risk period identified: First year of customer relationship

## Machine Learning: Predicting Churn with Random Forest
- Built a binary classification model using Random Forest
- Achieved 79.6% accuracy on the test dataset
- Model captures complex interactions between services and contract types
- Precision and Recall balanced for effective business targeting

## Model Explainability: What Drives Customers to Leave?
- SHAP (SHapley Additive exPlanations) used for model transparency
- Top Churn Drivers: Contract Type (Month-to-Month) and Internet Service (Fiber Optic)
- High monthly charges increase churn risk across all segments
- Technical support and online security services act as retention buffers

## Customer Segmentation: Identifying "At Risk" Users
- Segmentation based on churn probability and tenure
- "At Risk" Segment: 52 customers with >60% churn probability
- "Loyal" Segment: 1,927 long-term customers with low risk
- Targeted strategies needed for each segment's unique profile

## Strategic Recommendations for Retention
- Incentive Programs: Encourage migration from Month-to-Month to annual contracts
- Service Quality: Address specific pain points for Fiber Optic subscribers
- Proactive Engagement: Target "At Risk" customers with personalized offers
- Early Loyalty: Focus on the first-year experience to reduce early-stage churn

## Conclusion and Next Steps
- Predictive modeling enables proactive churn management
- Data-driven insights provide a roadmap for competitive advantage
- Continuous monitoring of model performance and segment shifts
- Next Phase: Deploy model into production for real-time risk scoring
