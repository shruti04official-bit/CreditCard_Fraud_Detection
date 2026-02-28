import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.linear_model import LogisticRegression

# ==============================
# 1️⃣ Load Dataset
# ==============================

df = pd.read_csv("data/creditcard.csv")

X = df.drop("Class", axis=1)
y = df["Class"]

# ==============================
# 2️⃣ Train-Test Split
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# ==============================
# 3️⃣ Scale ALL Features
# ==============================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==============================
# 4️⃣ Define Model
# ==============================

model = LogisticRegression(
    class_weight=None,   # You can change to "balanced" if needed
    max_iter=3000,
    solver="lbfgs"
)

# ==============================
# 5️⃣ Train Model
# ==============================

model.fit(X_train_scaled, y_train)

# ==============================
# 6️⃣ Make Predictions
# ==============================

y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

# ==============================
# 7️⃣ Evaluate Model
# ==============================

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

print("ROC-AUC Score:", roc_auc_score(y_test, y_prob))

# ==============================
# 8️⃣ Save Model & Scaler
# ==============================

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("\nModel and Scaler saved successfully!")