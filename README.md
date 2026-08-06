# 💳 Credit Card Fraud Detection

## 📌 Project Overview

This project detects fraudulent credit card transactions using Machine Learning. A Random Forest Classifier is trained to classify transactions as either **Fraudulent** or **Legitimate** based on transaction features.

---

## 🎯 Objective

- Detect fraudulent credit card transactions.
- Build a machine learning classification model.
- Evaluate model performance using various metrics.
- Visualize important insights from the dataset.

---

## 📂 Dataset

**Dataset:** Credit Card Fraud Detection Dataset

- Number of Records: 284,807
- Features: 31
- Target Column: `Class`
  - **0** → Legitimate Transaction
  - **1** → Fraudulent Transaction

---

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

---

## 🤖 Machine Learning Model

- Random Forest Classifier

---

## 📊 Visualizations

The project generates the following visualizations:

- Class Distribution
- Correlation Heatmap
- Confusion Matrix
- Feature Importance

---

## 📈 Performance Metrics

- Accuracy Score
- Classification Report
- Confusion Matrix

---

## 📁 Project Structure

```
OASIS-L2_Task3-Fraud-Detection/
│
├── data/
│   └── creditcard.csv
│
├── images/
│   ├── class_distribution.png
│   ├── correlation_heatmap.png
│   ├── confusion_matrix.png
│   └── feature_importance.png
│
├── src/
│   └── fraud_detection.py
│
├── Fraud_Detection_Result.csv
├── README.md
├── requirements.txt
└── .gitignore
```

---

## ▶️ How to Run

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Project

```bash
python src/fraud_detection.py
```

---

## 📌 Output

- Fraud Detection Model
- Accuracy Score
- Classification Report
- Generated Graphs
- Prediction Result CSV

---
