# 💳 Credit Card Default Prediction

A Machine Learning project that predicts whether a credit card customer is likely to default on their payment in the next month.

## 📌 Project Overview

Credit card default is an important financial risk for banks and financial institutions. The goal of this project is to use customer demographic, credit limit, payment history, bill amounts, and previous payment information to predict the probability of default.

The project includes:

* Exploratory Data Analysis (EDA)
* Data preprocessing
* Feature analysis
* Handling class imbalance using SMOTE
* Machine Learning model training
* Model evaluation
* Probability threshold tuning
* Model serialization using Joblib
* Streamlit web application

## 🎯 Problem Statement

The objective is to predict:

```text
default payment next month
```

The target variable contains:

```text
0 = No Default
1 = Default
```

## 📊 Dataset

The dataset contains **30,000 customer records** and information related to credit card usage and repayment behavior.

Important features include:

* `LIMIT_BAL` — Amount of given credit
* `SEX` — Gender
* `EDUCATION` — Education level
* `MARRIAGE` — Marital status
* `AGE` — Customer age
* `PAY_0` to `PAY_6` — Previous payment status
* `BILL_AMT1` to `BILL_AMT6` — Previous bill amounts
* `PAY_AMT1` to `PAY_AMT6` — Previous payment amounts

## 🔎 Exploratory Data Analysis

The project analyzes:

* Customer age distribution
* Credit limit distribution
* Default rate
* Default rate by age groups
* Default rate by credit limit groups
* Payment status and default relationship
* Bill amounts
* Payment amounts
* Feature correlations

## ⚙️ Data Preprocessing

The following preprocessing steps were performed:

1. Removed unnecessary columns.
2. Separated features and target.
3. Performed train-test split.
4. Applied preprocessing to numerical and categorical features.
5. Handled class imbalance using SMOTE.
6. Prepared the data for Machine Learning models.

## 🤖 Machine Learning

Different Machine Learning approaches were evaluated during the project.

The final trained model is saved as:

```text
models/credit_default_model.pkl
```

The preprocessing pipeline is saved as:

```text
models/preprocessor.pkl
```

The selected prediction threshold is saved as:

```text
models/threshold.pkl
```

## 📈 Model Evaluation

The model was evaluated using:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix
* Classification Report

Special attention was given to the **Default class (1)** because correctly identifying customers who may default is more important than accuracy alone.

## 🎚️ Threshold Tuning

Instead of relying only on the default classification threshold of `0.50`, different probability thresholds were evaluated.

Example:

| Threshold | Precision | Recall |   F1 |
| --------: | --------: | -----: | ---: |
|      0.30 |      0.34 |   0.76 | 0.47 |
|      0.35 |      0.40 |   0.68 | 0.50 |
|      0.40 |      0.46 |   0.60 | 0.52 |
|      0.45 |      0.51 |   0.53 | 0.52 |
|      0.50 |      0.56 |   0.48 | 0.52 |
|      0.55 |      0.60 |   0.42 | 0.50 |
|      0.60 |      0.64 |   0.38 | 0.47 |

The selected threshold is stored in:

```text
models/threshold.pkl
```

## 🌐 Streamlit Application

A user-friendly Streamlit interface was developed for making predictions.

The application allows users to enter customer information such as:

* Age
* Gender
* Education
* Marital status
* Credit limit
* Recent payment behavior
* Recent bill amount
* Recent payment amount

The application then displays:

```text
Default Probability
```

and a final prediction:

```text
🟢 Lower Risk of Default
```

or

```text
🔴 Higher Risk of Default
```

## 📁 Project Structure

```text
Credit_Card_Default_Prediction/
│
├── app.py
│
├── models/
│   ├── credit_default_model.pkl
│   ├── preprocessor.pkl
│   └── threshold.pkl
│
├── notebooks/
│   └── credit_card_default_prediction.ipynb
│
├── data/
│   └── credit_card_default.csv
│
├── requirements.txt
│
├── README.md
│
└── .gitignore
```

## 🚀 How to Run Locally

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
```

Move into the project directory:

```bash
cd Credit_Card_Default_Prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your browser.

## ☁️ Deployment

The Streamlit application can be deployed using Streamlit Community Cloud.

The main application file is:

```text
app.py
```

The required Python dependencies are provided in:

```text
requirements.txt
```

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* XGBoost
* Imbalanced-learn
* Joblib
* Streamlit
* Google Colab
* GitHub

## 📚 Learning Outcomes

Through this project, the following concepts were practiced:

* Exploratory Data Analysis
* Feature engineering
* Categorical encoding
* Numerical preprocessing
* Class imbalance
* SMOTE
* Machine Learning classification
* Model evaluation
* Confusion matrix
* Precision and recall
* F1-score
* Probability prediction
* Threshold tuning
* Model persistence
* Streamlit deployment

## ⚠️ Disclaimer

This project is developed for educational and demonstration purposes. The predictions should not be used as the sole basis for real-world financial decisions.

## 👨‍💻 Author

**Syed Saif Ali Shah**

BS Software Engineering



```
```
