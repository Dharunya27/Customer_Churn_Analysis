# Telecom Customer Churn Analysis Report

## 1. Introduction

This report details a comprehensive customer churn analysis for a telecom company, aiming to predict customer churn and derive actionable strategies for user retention in a highly competitive market. The analysis covers data aggregation, machine learning model building, model explainability, and customer segmentation.

## 2. Data Overview

The analysis utilizes the IBM Telco Customer Churn dataset, which contains information on 7,043 customers and 21 features, including demographic data, services subscribed, contract details, and payment information. The target variable, 'Churn', indicates whether a customer has churned (Yes/No).

## 3. SQL Aggregation and Exploratory Data Analysis (EDA)

Initial data exploration involved cleaning the 'TotalCharges' column by converting it to numeric and handling missing values. A simulated SQL aggregation was performed to understand churn rates across different contract types and internet services. The key findings are summarized in the table below:

**SQL Aggregation Result: Churn Rate by Contract and Internet Service**

| Contract         | InternetService | TotalCustomers | AvgTenure | AvgMonthlyCharges | ChurnRate |
|:-----------------|:----------------|:---------------|:----------|:------------------|:----------|
| Month-to-month   | Fiber optic     | 2128           | 21.55     | 87.02             | 54.61     |
| Month-to-month   | DSL             | 1223           | 15.73     | 50.22             | 32.22     |
| One year         | Fiber optic     | 539            | 52.10     | 98.78             | 19.29     |
| Month-to-month   | No              | 524            | 9.13      | 20.41             | 18.89     |
| One year         | DSL             | 570            | 40.49     | 61.40             | 9.30      |
| Two year         | Fiber optic     | 429            | 65.18     | 104.57            | 7.23      |
| One year         | No              | 364            | 29.60     | 20.82             | 2.47      |
| Two year         | DSL             | 628            | 59.14     | 70.46             | 1.91      |
| Two year         | No              | 638            | 48.68     | 21.78             | 0.78      |

*Note: This table is derived from the `sql_aggregation_results.csv` file.*

**Key EDA Visualizations:**

- **Churn Distribution:** The dataset shows a significant number of customers who have churned, highlighting the importance of this analysis.

![Churn Distribution and Churn by Contract Type](https://private-us-east-1.manuscdn.com/sessionFile/ylpkehz1Hbo8zxkj4tMXxU/sandbox/gpBPcf61nVycdSRCBBGI5B-images_1784442209807_na1fn_L2hvbWUvdWJ1bnR1L3RlbGVjb21fY2h1cm5fcHJvamVjdC9lZGFfY2h1cm5fb3ZlcnZpZXc.png?Policy=eyJTdGF0ZW1lbnQiOlt7IlJlc291cmNlIjoiaHR0cHM6Ly9wcml2YXRlLXVzLWVhc3QtMS5tYW51c2Nkbi5jb20vc2Vzc2lvbkZpbGUveWxwa2VoejFIYm84enhrajR0TVh4VS9zYW5kYm94L2dwQlBjZjYxblZ5Y2RTUkNCQkdJNUItaW1hZ2VzXzE3ODQ0NDIyMDk4MDdfbmExZm5fTDJodmJXVXZkV0oxYm5SMUwzUmxiR1ZqYjIxZlkyaDFjbTVmY0hKdmFtVmpkQzlsWkdGZlkyaDFjbTVmYjNabGNuWnBaWGMucG5nIiwiQ29uZGl0aW9uIjp7IkRhdGVMZXNzVGhhbiI6eyJBV1M6RXBvY2hUaW1lIjoxNzg2NzUyMDAwfX19XX0_&Key-Pair-Id=K2QY5QTL8JSY6C&Signature=MEUCIQDfhFroiNYcnjuxo9wVJsmSDEYGjI0ltmXA8x1IYMDw~QIgCQ6hLZEhaxXlqGHSh07RrQeh4WlvyR11nvzWotag4fo_)

- **Tenure Distribution by Churn:** Customers with shorter tenures are more likely to churn.

![Tenure Distribution by Churn](https://private-us-east-1.manuscdn.com/sessionFile/ylpkehz1Hbo8zxkj4tMXxU/sandbox/gpBPcf61nVycdSRCBBGI5B-images_1784442209807_na1fn_L2hvbWUvdWJ1bnR1L3RlbGVjb21fY2h1cm5fcHJvamVjdC9lZGFfdGVudXJlX2NodXJu.png?Policy=eyJTdGF0ZW1lbnQiOlt7IlJlc291cmNlIjoiaHR0cHM6Ly9wcml2YXRlLXVzLWVhc3QtMS5tYW51c2Nkbi5jb20vc2Vzc2lvbkZpbGUveWxwa2VoejFIYm84enhrajR0TVh4VS9zYW5kYm94L2dwQlBjZjYxblZ5Y2RTUkNCQkdJNUItaW1hZ2VzXzE3ODQ0NDIyMDk4MDdfbmExZm5fTDJodmJXVXZkV0oxYm5SMUwzUmxiR1ZqYjIxZlkyaDFjbTVmY0hKdmFtVmpkQzlsWkdGZmRHVnVkWEpsWDJOb2RYSnUucG5nIiwiQ29uZGl0aW9uIjp7IkRhdGVMZXNzVGhhbiI6eyJBV1M6RXBvY2hUaW1lIjoxNzg2NzUyMDAwfX19XX0_&Key-Pair-Id=K2QY5QTL8JSY6C&Signature=MEUCIGSkykgNBpi5tqWblHc96VO4-sZw3IV6QTXZ9PrtyQBKAiEAwvOJSihc0j88SSgpFb6qSL06Y8Ipci24vbCXGaakNhA_)

## 4. Churn Prediction Model

A Random Forest Classifier was built to predict customer churn. The dataset was preprocessed by encoding categorical variables and scaling numerical features. The model achieved an accuracy of approximately 79.56% on the test set.

**Model Performance Summary:**

| Metric             | Score    |
|:-------------------|:---------|
| Accuracy           | 0.7956   |
| Precision (Churn)  | 0.66     |
| Recall (Churn)     | 0.47     |
| F1-Score (Churn)   | 0.55     |

*Note: Full classification report is available in the `step2_modeling.py` output.*

## 5. Model Explainability (SHAP)

SHAP (SHapley Additive exPlanations) values were used to interpret the model's predictions and understand the contribution of each feature to churn. The summary plot below illustrates the feature importance:

![Feature Importance (SHAP)](https://private-us-east-1.manuscdn.com/sessionFile/ylpkehz1Hbo8zxkj4tMXxU/sandbox/gpBPcf61nVycdSRCBBGI5B-images_1784442209807_na1fn_L2hvbWUvdWJ1bnR1L3RlbGVjb21fY2h1cm5fcHJvamVjdC9zaGFwX3N1bW1hcnk.png?Policy=eyJTdGF0ZW1lbnQiOlt7IlJlc291cmNlIjoiaHR0cHM6Ly9wcml2YXRlLXVzLWVhc3QtMS5tYW51c2Nkbi5jb20vc2Vzc2lvbkZpbGUveWxwa2VoejFIYm84enhrajR0TVh4VS9zYW5kYm94L2dwQlBjZjYxblZ5Y2RTUkNCQkdJNUItaW1hZ2VzXzE3ODQ0NDIyMDk4MDdfbmExZm5fTDJodmJXVXZkV0oxYm5SMUwzUmxiR1ZqYjIxZlkyaDFjbTVmY0hKdmFtVmpkQzl6YUdGd1gzTjFiVzFoY25rLnBuZyIsIkNvbmRpdGlvbiI6eyJEYXRlTGVzc1RoYW4iOnsiQVdTOkVwb2NoVGltZSI6MTc4Njc1MjAwMH19fV19&Key-Pair-Id=K2QY5QTL8JSY6C&Signature=MEUCIQDPSX-uhLmV~8Swlh8CGK4Z7p~~jgTINe9ekeW22zj~xwIgE5bVNdRGdVCx5bT7u784MMRK59qgQxoudFVpQGWPCmc_)

**Key Features Influencing Churn (from SHAP analysis):**

- **Contract Type:** Month-to-month contracts are a strong indicator of churn.
- **Internet Service (Fiber Optic):** Customers with fiber optic internet service show a higher propensity to churn.
- **Tenure:** Shorter tenure is associated with higher churn risk.
- **MonthlyCharges:** Higher monthly charges can also contribute to churn.

## 6. Customer Segmentation

Based on churn probability and tenure, customers were segmented into five categories:

- **Churned:** Customers who have already churned.
- **At Risk:** Customers with a high churn probability (e.g., > 0.6).
- **Loyal:** Long-term customers (e.g., tenure > 48 months) with low churn probability (e.g., < 0.2).
- **New/Low Risk:** New customers (e.g., tenure < 12 months) with low churn probability (e.g., < 0.3).
- **Standard:** All other customers.

**Customer Segments Distribution:**

![Customer Segments Distribution](https://private-us-east-1.manuscdn.com/sessionFile/ylpkehz1Hbo8zxkj4tMXxU/sandbox/gpBPcf61nVycdSRCBBGI5B-images_1784442209807_na1fn_L2hvbWUvdWJ1bnR1L3RlbGVjb21fY2h1cm5fcHJvamVjdC9zZWdtZW50YXRpb25fZGlzdHJpYnV0aW9u.png?Policy=eyJTdGF0ZW1lbnQiOlt7IlJlc291cmNlIjoiaHR0cHM6Ly9wcml2YXRlLXVzLWVhc3QtMS5tYW51c2Nkbi5jb20vc2Vzc2lvbkZpbGUveWxwa2VoejFIYm84enhrajR0TVh4VS9zYW5kYm94L2dwQlBjZjYxblZ5Y2RTUkNCQkdJNUItaW1hZ2VzXzE3ODQ0NDIyMDk4MDdfbmExZm5fTDJodmJXVXZkV0oxYm5SMUwzUmxiR1ZqYjIxZlkyaDFjbTVmY0hKdmFtVmpkQzl6WldkdFpXNTBZWFJwYjI1ZlpHbHpkSEpwWW5WMGFXOXUucG5nIiwiQ29uZGl0aW9uIjp7IkRhdGVMZXNzVGhhbiI6eyJBV1M6RXBvY2hUaW1lIjoxNzg2NzUyMDAwfX19XX0_&Key-Pair-Id=K2QY5QTL8JSY6C&Signature=MEYCIQDwMNsrWvCqJBWMrO0vNJ8035ZBg1u2nyk8i2L6Oieg8AIhALTL0VRHib3IJR6Hxw~8InusQpDuBMe03g7fgTRysAzB)

**Segment Breakdown:**

| Segment        | Count |
|:---------------|:------|
| Standard       | 2306  |
| Loyal          | 1927  |
| Churned        | 1869  |
| New/Low Risk   | 889   |
| At Risk        | 52    |

*Note: This table is derived from the `customer_segmentation.csv` file.*

## 7. Final Recommendations

Based on the analysis, the following actionable strategies are recommended to retain users:

1.  **Target Month-to-Month Customers:** Offer incentives for month-to-month customers to switch to longer-term contracts (e.g., one-year or two-year) by highlighting benefits like lower monthly rates or bundled services.
2.  **Improve Fiber Optic Service Experience:** Invest in improving the reliability and customer support for fiber optic internet services, as customers with this service show a high churn rate.
3.  **Early Intervention for New Customers:** Implement proactive engagement programs for new customers, especially those in the 'New/Low Risk' segment, to build loyalty and address any initial concerns.
4.  **Identify and Address 'At Risk' Customers:** Develop targeted retention campaigns for 'At Risk' customers, offering personalized discounts, loyalty programs, or enhanced support to prevent churn.
5.  **Monitor Monthly Charges:** Regularly review pricing strategies and ensure that monthly charges remain competitive and perceived as fair value for the services provided.
6.  **Enhance Customer Service:** Improve overall customer service quality, particularly for issues related to internet service and billing, as these are often pain points leading to churn.

## 8. Conclusion

This churn analysis provides valuable insights into the factors driving customer attrition in the telecom industry. By leveraging machine learning and explainability techniques, we can identify at-risk customers and implement targeted strategies to improve retention and foster long-term customer relationships. Continuous monitoring and refinement of these strategies will be crucial for sustained success.
