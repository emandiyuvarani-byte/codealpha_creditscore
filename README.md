# Credit Score Prediction Using Machine Learning

## Overview

This project was developed as part of the **CodeAlpha Internship Program**. The objective of this project is to predict loan repayment status using Machine Learning techniques and analyze customer credit-related information.

## Features

* Data Cleaning and Preprocessing
* Missing Value Handling
* Label Encoding for Categorical Data
* Feature Scaling using StandardScaler
* Logistic Regression Model
* Model Evaluation using Accuracy, Classification Report, and ROC-AUC Score
* Data Visualization and Exploratory Data Analysis

## Technologies Used

* Python
* Pandas
* Scikit-Learn
* Matplotlib
* Seaborn

## Dataset Information

The dataset contains customer loan and credit-related information including:

* Age
* Income
* Home Ownership
* Employment Length
* Loan Intent
* Loan Grade
* Loan Amount
* Interest Rate
* Credit History Length
* Previous Default Status
* Loan Status

Total Records: **32,581**

## Machine Learning Workflow

1. Load Dataset
2. Handle Missing Values
3. Encode Categorical Features
4. Split Dataset into Training and Testing Sets
5. Apply Feature Scaling
6. Train Logistic Regression Model
7. Predict Loan Status
8. Evaluate Model Performance

## Results

### Model Performance

* Accuracy: **83.72%**
* ROC-AUC Score: **0.695**

### Classification Report

| Class | Precision | Recall | F1-Score |
| ----- | --------- | ------ | -------- |
| 0     | 0.86      | 0.95   | 0.90     |
| 1     | 0.72      | 0.44   | 0.55     |

## Visualizations

The project includes:

* Loan Status Distribution
* Feature Correlation Heatmap
* Income vs Loan Amount Scatter Plot
* Age Distribution Histogram

## Conclusion

The Logistic Regression model successfully predicts loan repayment outcomes with an accuracy of approximately 84%. The project demonstrates the practical application of Machine Learning in credit risk assessment and financial decision-making.

## Author

Emandi Yuvarani

## Internship

**CodeAlpha Internship Program**
