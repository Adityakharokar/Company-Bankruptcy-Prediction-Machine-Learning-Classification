Company Bankruptcy Prediction — Machine Learning Classification
📌 Project Overview

This project focuses on predicting whether a company will go bankrupt or remain solvent using financial ratio data. Bankruptcy prediction is an important problem in financial risk management, helping investors, banks, and regulators identify companies that may face financial distress.

The dataset contains 6,819 companies with 92 financial features, representing different financial ratios such as profitability, liquidity, leverage, and operational efficiency.

The main objective of this project is to build and evaluate machine learning models that can identify companies at risk of bankruptcy.

📊 Dataset Information

Total observations: 6,819 companies

Total features: 92 financial indicators

Target variable: Bankrupt

1 → Bankrupt company

0 → Non-bankrupt company

Key Characteristics

Dataset is clean with no missing values.

All features are numerical financial ratios.

There is a severe class imbalance:

Only ~3.23% companies are bankrupt.

The remaining ~96.77% are non-bankrupt.

This imbalance makes the problem challenging because models can easily achieve high accuracy while failing to correctly detect bankrupt companies.

🔎 Exploratory Data Analysis (EDA)
Target Distribution

The dataset shows a strong imbalance toward non-bankrupt companies, which required careful model evaluation using metrics beyond accuracy.

Correlation Analysis

Feature–Target Correlation

Most financial ratios show weak to moderate correlation with bankruptcy.

The strongest observed relationship was approximately −0.32 for Net Income to Total Assets, indicating that higher profitability tends to reduce bankruptcy risk.

Feature–Feature Correlation

Several financial ratios show very high correlations (> 0.9) with each other.

This indicates strong multicollinearity, which can negatively affect models such as Logistic Regression.

Overall, bankruptcy appears to be influenced by multiple interacting financial factors rather than a single dominant variable.

⚙️ Machine Learning Models Used
1️⃣ Logistic Regression (Raw Features)

Accuracy: ~87.4%

ROC-AUC: ~0.881

Recall (Bankrupt): ~0.71

Precision (Bankrupt): Low due to many false positives

The model captured most bankrupt companies but struggled with precision because of the class imbalance and multicollinearity.

2️⃣ Logistic Regression (After PCA)

To reduce multicollinearity and dimensionality, Principal Component Analysis (PCA) was applied before training the model.

Reduced correlated financial ratios into principal components

Helped stabilize the logistic regression model

Maintained competitive predictive performance

PCA improved the model’s ability to handle highly correlated financial features.

3️⃣ Random Forest Classifier

Random Forest performed best due to its ability to:

Handle non-linear relationships

Manage high-dimensional data

Be less sensitive to multicollinearity

It provided the most balanced performance for detecting bankrupt companies while controlling false positives.

📈 Model Evaluation Metrics

The models were evaluated using:

Accuracy

Precision

Recall

F1 Score

ROC-AUC Score

Since the dataset is highly imbalanced, recall and F1 score for the bankrupt class were considered more important than accuracy alone.

🧠 Key Insights

Bankruptcy prediction is a complex, multi-factor problem.

Individual financial ratios alone are weak predictors.

Multicollinearity exists among many financial ratios, requiring dimensionality reduction or robust models.

Random Forest performed best due to its ability to capture complex relationships.

Class imbalance significantly affects precision and requires careful metric interpretation.

🛠 Tools & Technologies

Python

Pandas & NumPy — Data manipulation

Matplotlib & Seaborn — Data visualization

Scikit-learn — Machine learning models and evaluation

PCA — Dimensionality reduction

🚀 Future Improvements

Potential improvements for the project include:

Applying SMOTE or other resampling techniques to address class imbalance

Trying Gradient Boosting models (XGBoost / LightGBM)

Performing feature selection to remove redundant ratios

Using SHAP values for model interpretability

📂 Project Goal

The goal of this project was to simulate a real-world financial risk prediction pipeline, including:

Data exploration

Correlation analysis

Feature engineering

Model building

Model evaluation

This project demonstrates how machine learning can be applied to financial risk analysis and bankruptcy forecasting.

⭐ If you found this project interesting, feel free to explore the code and experiment with additional models or feature engineering techniques.
