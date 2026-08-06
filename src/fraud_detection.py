import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

# =====================================================
# Create Images Folder
# =====================================================
os.makedirs("images", exist_ok=True)

# =====================================================
# Load Dataset
# =====================================================
print("=" * 60)
print("Credit Card Fraud Detection Project")
print("=" * 60)

print("\nLoading dataset...")

df = pd.read_csv("data/creditcard.csv")

# Use a sample for faster execution
df = df.sample(n=50000, random_state=42)

print("Dataset Loaded Successfully!")

# =====================================================
# Dataset Information
# =====================================================
print("\nFirst 5 Rows:\n")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nClass Distribution:")
print(df["Class"].value_counts())

# =====================================================
# Class Distribution Graph
# =====================================================
plt.figure(figsize=(6,4))
sns.countplot(x="Class", data=df)

plt.title("Fraud vs Non-Fraud Transactions")
plt.xlabel("Class")
plt.ylabel("Count")

plt.tight_layout()
plt.savefig("images/class_distribution.png")
plt.close()

print("\n✓ class_distribution.png saved")

# =====================================================
# Correlation Heatmap
# =====================================================
plt.figure(figsize=(12,8))

sns.heatmap(
    df.corr(),
    cmap="coolwarm",
    cbar=True
)

plt.title("Correlation Heatmap")
plt.tight_layout()

plt.savefig("images/correlation_heatmap.png")
plt.close()

print("✓ correlation_heatmap.png saved")

# =====================================================
# Prepare Data
# =====================================================
print("\nPreparing Data...")

X = df.drop("Class", axis=1)
y = df["Class"]

# =====================================================
# Split Dataset
# =====================================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Data Split Completed")

# =====================================================
# Train Random Forest Model
# =====================================================
print("\nTraining Random Forest Model...")

model = RandomForestClassifier(
    n_estimators=20,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("✓ Model Training Completed")

# =====================================================
# Prediction
# =====================================================
print("\nMaking Predictions...")

y_pred = model.predict(X_test)

print("✓ Prediction Completed")

# =====================================================
# Accuracy
# =====================================================
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:")
print(f"{accuracy*100:.2f}%")

print("\nClassification Report:\n")

print(classification_report(y_test, y_pred))

# =====================================================
# Confusion Matrix
# =====================================================
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Normal","Fraud"],
    yticklabels=["Normal","Fraud"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.tight_layout()

plt.savefig("images/confusion_matrix.png")
plt.close()

print("✓ confusion_matrix.png saved")

# =====================================================
# Feature Importance
# =====================================================
importance = pd.Series(
    model.feature_importances_,
    index=X.columns
)

importance = importance.sort_values(
    ascending=False
)

plt.figure(figsize=(10,6))

importance.head(15).plot(
    kind="bar"
)

plt.title("Top 15 Important Features")
plt.xlabel("Features")
plt.ylabel("Importance")

plt.tight_layout()

plt.savefig("images/feature_importance.png")
plt.close()

print("✓ feature_importance.png saved")

# =====================================================
# Save Prediction Result
# =====================================================
results = X_test.copy()

results["Actual"] = y_test.values
results["Predicted"] = y_pred

results.to_csv(
    "Fraud_Detection_Result.csv",
    index=False
)

print("✓ Fraud_Detection_Result.csv saved")

# =====================================================
# Final Message
# =====================================================
print("\n" + "="*60)
print("PROJECT COMPLETED SUCCESSFULLY")
print("="*60)

print("\nGenerated Files:")

print("✔ images/class_distribution.png")
print("✔ images/correlation_heatmap.png")
print("✔ images/confusion_matrix.png")
print("✔ images/feature_importance.png")
print("✔ Fraud_Detection_Result.csv")