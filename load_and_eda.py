# load_and_eda.py

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1️⃣ Load dataset
df = pd.read_csv("data/creditcard.csv")

# 2️⃣ Basic info
print("\n--- First 5 rows ---")
print(df.head())

print("\n--- Dataset Info ---")
print(df.info())

print("\n--- Summary Statistics ---")
print(df.describe())

# 3️⃣ Check for missing values
print("\n--- Missing Values ---")
print(df.isnull().sum())

# 4️⃣ Class distribution (fraud vs non-fraud)
print("\n--- Class Distribution ---")
print(df['Class'].value_counts())

# 5️⃣ Plot class distribution
plt.figure(figsize=(6,4))
sns.countplot(x='Class', data=df)
plt.title('Fraud vs Non-Fraud Transactions')
plt.xticks([0,1], ['Non-Fraud','Fraud'])
plt.show()

# 6️⃣ Plot correlation heatmap
plt.figure(figsize=(12,10))
sns.heatmap(df.corr(), cmap='coolwarm', linewidths=0.5)
plt.title('Feature Correlation Heatmap')
plt.show()

# 7️⃣ Optional: Plot amount distribution
plt.figure(figsize=(8,4))
sns.histplot(df['Amount'], bins=50, kde=True)
plt.title('Transaction Amount Distribution')
plt.show()