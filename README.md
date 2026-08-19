# 📊 Customer Churn Prediction

## Internship Project – Task 1

A machine learning project that predicts whether a customer is likely to churn from a telecom service using customer demographic, service, contract, and billing information.

---

## 📌 Project Overview

Customer churn is a major challenge for subscription-based businesses. When customers stop using a company's services, the organization may lose recurring revenue and customer lifetime value.

The objective of this project is to build a machine learning classification system that can identify customers who are likely to churn.

The project follows a complete machine learning workflow:

**Data Collection → Data Cleaning → Exploratory Data Analysis → Feature Engineering → Preprocessing → Model Training → Model Evaluation → Model Comparison → Business Insights**

---

## 🎯 Objectives

The main objectives of this project are:

* Analyze customer churn patterns using Exploratory Data Analysis.
* Identify factors associated with customer churn.
* Clean and preprocess the customer dataset.
* Encode categorical variables.
* Scale numerical features.
* Train multiple classification algorithms.
* Compare Logistic Regression, Random Forest, and XGBoost.
* Evaluate models using Accuracy, Recall, and ROC-AUC.
* Analyze confusion matrices and ROC curves.
* Select the best-performing model.
* Save trained machine learning models.
* Generate actionable business recommendations.

---

## 📂 Dataset

The project uses the **Telco Customer Churn dataset**.

The dataset contains customer information including:

* Customer demographics
* Gender
* Senior citizen status
* Partner and dependent information
* Customer tenure
* Phone services
* Internet services
* Online services
* Contract type
* Payment method
* Monthly charges
* Total charges
* Customer churn status

### Target Variable

The target variable is:

`Churn`

| Value | Meaning           |
| ----- | ----------------- |
| `Yes` | Customer churned  |
| `No`  | Customer remained |

---

## 🗂️ Project Structure

```text
Customer-Churn-Prediction/
│
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── notebooks/
│   └── Customer_Churn_Prediction.ipynb
│
├── images/
│   ├── churn_distribution.png
│   ├── churn_by_contract.png
│   ├── churn_by_tenure.png
│   ├── monthly_charges_churn.png
│   ├── churn_by_internet_service.png
│   ├── churn_by_payment_method.png
│   ├── correlation_heatmap.png
│   ├── confusion_matrix_lr.png
│   ├── confusion_matrix_rf.png
│   ├── confusion_matrix_xgb.png
│   ├── model_comparison.png
│   └── roc_curve.png
│
├── models/
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   └── xgboost.pkl
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

# 🔍 Exploratory Data Analysis

Exploratory Data Analysis was performed to understand customer behavior and identify patterns related to churn.

## 1. Customer Churn Distribution

The target distribution shows the proportion of customers who churned and those who remained with the service.

![Customer Churn Distribution](images/churn_distribution.png)

---

## 2. Churn Rate by Contract Type

Contract type is analyzed to determine whether customers with different contract durations have different churn behavior.

![Churn by Contract](images/churn_by_contract.png)

### Insight

Customers with shorter-term contracts generally show a higher tendency to churn compared with customers having longer-term contracts.

---

## 3. Customer Tenure vs Churn

Customer tenure is analyzed to understand whether newer or long-term customers are more likely to leave.

![Customer Tenure vs Churn](images/churn_by_tenure.png)

### Insight

Customers with shorter tenure generally represent a higher-risk group and may require additional retention efforts.

---

## 4. Monthly Charges vs Churn

Monthly charges are compared between customers who churned and those who remained.

![Monthly Charges vs Churn](images/monthly_charges_churn.png)

### Insight

Monthly pricing can be an important factor in customer retention, particularly when combined with other service and contract characteristics.

---

## 5. Churn Rate by Internet Service

The churn rate is compared across different internet service categories.

![Churn by Internet Service](images/churn_by_internet_service.png)

---

## 6. Churn Rate by Payment Method

Payment methods are analyzed to identify differences in churn behavior.

![Churn by Payment Method](images/churn_by_payment_method.png)

---

## 7. Correlation Analysis

A correlation heatmap is used to examine relationships between numerical variables.

![Correlation Heatmap](images/correlation_heatmap.png)

---

# 🧹 Data Preprocessing

The following preprocessing steps were performed:

1. Loaded the dataset using Pandas.
2. Checked dataset dimensions and data types.
3. Identified missing values.
4. Checked duplicate records.
5. Converted `TotalCharges` to numeric format.
6. Removed invalid/missing `TotalCharges` records.
7. Removed `customerID` because it is an identifier and does not provide predictive value.
8. Converted the target variable:

   * `No → 0`
   * `Yes → 1`
9. Separated features and target variable.
10. Identified numerical and categorical features.
11. Applied StandardScaler to numerical features.
12. Applied One-Hot Encoding to categorical features.
13. Split the dataset into training and testing sets using an 80:20 ratio.

---

# 🤖 Machine Learning Models

Three classification algorithms were implemented.

## 1. Logistic Regression

Logistic Regression was used as the baseline classification model.

Advantages:

* Simple and interpretable
* Fast to train
* Suitable for binary classification
* Provides probability estimates

---

## 2. Random Forest

Random Forest is an ensemble learning algorithm that combines multiple decision trees.

Advantages:

* Handles nonlinear relationships
* Robust to different feature types
* Reduces overfitting compared with a single decision tree
* Performs well on structured datasets

---

## 3. XGBoost

XGBoost is a gradient boosting algorithm designed for high-performance classification and regression tasks.

Advantages:

* Strong performance on tabular data
* Captures nonlinear relationships
* Uses sequential boosting
* Provides probability estimates for classification

---

# 📈 Model Evaluation

The models were evaluated using the following metrics:

### Accuracy

Measures the overall percentage of correctly classified customers.

### Recall

Measures the proportion of actual churned customers that were correctly identified.

Recall is particularly important in churn prediction because failing to identify a customer who is likely to churn may result in lost business.

### ROC-AUC

Measures the model's ability to distinguish between churned and non-churned customers.

A higher ROC-AUC indicates better classification performance.

---

# 📊 Model Performance Comparison

The performance of all three models is compared using Accuracy, Recall, and ROC-AUC.

![Model Performance Comparison](images/model_comparison.png)

### Results

The final numerical results are generated directly from the trained models in the Jupyter Notebook.

| Model               |               Accuracy |                 Recall |                ROC-AUC |
| ------------------- | ---------------------: | ---------------------: | ---------------------: |
| Logistic Regression | Calculated in Notebook | Calculated in Notebook | Calculated in Notebook |
| Random Forest       | Calculated in Notebook | Calculated in Notebook | Calculated in Notebook |
| XGBoost             | Calculated in Notebook | Calculated in Notebook | Calculated in Notebook |

> **Note:** Replace the values in this table with your actual results after running the complete notebook. Do not manually invent the scores.

---

# 🔲 Confusion Matrix

## Logistic Regression

![Logistic Regression Confusion Matrix](images/confusion_matrix_lr.png)

## Random Forest

![Random Forest Confusion Matrix](images/confusion_matrix_rf.png)

## XGBoost

![XGBoost Confusion Matrix](images/confusion_matrix_xgb.png)

The confusion matrices provide a detailed view of:

* True Positives
* True Negatives
* False Positives
* False Negatives

---

# 📉 ROC Curve Comparison

The ROC curves compare the classification ability of Logistic Regression, Random Forest, and XGBoost.

![ROC Curve Comparison](images/roc_curve.png)

A model with a higher ROC-AUC generally provides better discrimination between customers who are likely to churn and customers who are likely to stay.

---

# 💡 Business Insights

Based on the exploratory analysis and model results, the following business insights can be derived:

### 1. Contract Type

Customers on shorter-term contracts are generally more likely to churn.

**Recommendation:** Encourage customers to move toward longer-term contracts through discounts or loyalty benefits.

### 2. Customer Tenure

Newer customers can represent a higher churn-risk group.

**Recommendation:** Develop onboarding and early-stage customer retention programs.

### 3. Monthly Charges

Customers with higher monthly charges may require additional attention.

**Recommendation:** Provide personalized plans or offers to customers with high charges and elevated churn probability.

### 4. Internet Services

Different internet service categories can demonstrate different churn patterns.

**Recommendation:** Monitor customer satisfaction and service quality for higher-risk service categories.

### 5. Payment Methods

Certain payment methods may be associated with different churn rates.

**Recommendation:** Investigate payment-related customer experience and encourage convenient automatic payment options where appropriate.

---

# 🚀 Business Use Case

The trained model can be used by a telecom company to assign a churn probability to each customer.

A possible workflow is:

```text
Customer Data
      ↓
Preprocessing
      ↓
Trained ML Model
      ↓
Churn Probability
      ↓
Identify High-Risk Customers
      ↓
Targeted Retention Campaign
      ↓
Reduced Customer Churn
```

The company could use these predictions to:

* Prioritize customer retention campaigns.
* Offer discounts to high-risk customers.
* Provide personalized plans.
* Improve customer support.
* Monitor high-risk customers.
* Reduce potential revenue loss.

---

# 💾 Saved Models

The trained models are saved using Joblib.

```text
models/
├── logistic_regression.pkl
├── random_forest.pkl
└── xgboost.pkl
```

These files allow the trained models to be loaded later without retraining them.

---

# 🛠️ Technologies Used

### Programming Language

* Python

### Libraries

* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* XGBoost
* Joblib

### Development Environment

* Jupyter Notebook
* VS Code

### Version Control

* Git
* GitHub

---

# 📦 Installation

Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

Navigate to the project directory:

```bash
cd Customer-Churn-Prediction
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Start Jupyter Notebook:

```bash
jupyter notebook
```

Open:

```text
notebooks/Customer_Churn_Prediction.ipynb
```

Run the notebook cells sequentially.

---

# ▶️ How to Run the Project

### Step 1

Download or clone the repository.

### Step 2

Install the required Python libraries.

### Step 3

Place the dataset inside:

```text
data/
```

### Step 4

Open:

```text
notebooks/Customer_Churn_Prediction.ipynb
```

### Step 5

Run all notebook cells sequentially.

### Step 6

The EDA visualizations will be saved automatically inside:

```text
images/
```

### Step 7

The trained machine learning models will be saved inside:

```text
models/
```

---

# 📌 Key Skills Demonstrated

This project demonstrates practical knowledge of:

* Data Cleaning
* Data Preprocessing
* Exploratory Data Analysis
* Data Visualization
* Feature Engineering
* Categorical Encoding
* Feature Scaling
* Classification
* Logistic Regression
* Random Forest
* XGBoost
* Model Evaluation
* Accuracy
* Recall
* ROC-AUC
* Confusion Matrix
* ROC Curve
* Model Comparison
* Model Persistence
* Business Analytics
* Git and GitHub

---

# 🔮 Future Improvements

Future versions of this project could include:

* Hyperparameter tuning using GridSearchCV or RandomizedSearchCV.
* Handling class imbalance using SMOTE or other techniques.
* Feature importance analysis.
* Explainable AI using SHAP.
* A web application for real-time churn prediction.
* Customer churn probability dashboard.
* Automated retention recommendations.
* Deployment using Flask, FastAPI, or Streamlit.

---

# 🏁 Conclusion

This project demonstrates how machine learning can be applied to predict customer churn using real-world telecom customer data.

The complete workflow includes data cleaning, exploratory data analysis, preprocessing, classification model development, model evaluation, and business interpretation.

Logistic Regression, Random Forest, and XGBoost are trained and compared using Accuracy, Recall, and ROC-AUC.

The resulting churn prediction system can help businesses identify high-risk customers and take proactive measures to improve customer retention and reduce potential revenue loss.

---

## 👨‍💻 Project

**Customer Churn Prediction**

**Internship Task:** Task 1 – Customer Churn Prediction

**Domain:** Machine Learning / Data Science

**Dataset:** Telco Customer Churn

**Models:** Logistic Regression, Random Forest, XGBoost

**Evaluation Metrics:** Accuracy, Recall, ROC-AUC
