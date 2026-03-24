# ============================================================
#   IndiGo Flight Delay Prediction
#   Libraries: Pandas, Numpy, Scikit-learn (basic only)
# ============================================================

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ─────────────────────────────────────────
# STEP 1 - Create Data
# ─────────────────────────────────────────

np.random.seed(42)
n = 500

df = pd.DataFrame({
    "airline"     : np.random.choice(["IndiGo", "SpiceJet", "Air India"], n),
    "origin"      : np.random.choice(["DEL", "BOM", "BLR", "HYD"], n),
    "destination" : np.random.choice(["BOM", "DEL", "BLR", "CCU"], n),
    "dep_hour"    : np.random.randint(0, 24, n),
    "delay_mins"  : np.random.randint(-5, 100, n),
})

print("Step 1: Data Created")
print(df.head())

# ─────────────────────────────────────────
# STEP 2 - Clean Data
# ─────────────────────────────────────────

# Remove rows where origin and destination are same
df = df[df["origin"] != df["destination"]]

# Create target column — 1 means delayed, 0 means on time
df["is_delayed"] = (df["delay_mins"] > 15).astype(int)

# Drop delay_mins (we don't want to feed the answer to the model)
df = df.drop(columns=["delay_mins"])

print("\nStep 2: Data Cleaned")
print(f"Delayed: {df['is_delayed'].sum()}  |  On Time: {(df['is_delayed']==0).sum()}")

# ─────────────────────────────────────────
# STEP 3 - Basic EDA
# ─────────────────────────────────────────

print("\nStep 3: EDA")

print("\nAverage delay rate by airline:")
print(df.groupby("airline")["is_delayed"].mean().round(2))

print("\nMost delayed origin airports:")
print(df.groupby("origin")["is_delayed"].sum().sort_values(ascending=False))

# ─────────────────────────────────────────
# STEP 4 - Prepare Data for ML
# ─────────────────────────────────────────

# Convert text columns to numbers using pandas get_dummies
df_encoded = pd.get_dummies(df, columns=["airline", "origin", "destination"])

X = df_encoded.drop(columns=["is_delayed"])
y = df_encoded["is_delayed"]

# Split into train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\nStep 4: Data Ready for ML")
print(f"Training rows: {len(X_train)}  |  Testing rows: {len(X_test)}")

# ─────────────────────────────────────────
# STEP 5 - Train Model
# ─────────────────────────────────────────

model = LogisticRegression()
model.fit(X_train, y_train)

print("\nStep 5: Model Trained!")

# ─────────────────────────────────────────
# STEP 6 - Check Accuracy
# ─────────────────────────────────────────

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print("\nStep 6: Results")
print(f"Model Accuracy: {round(acc * 100, 2)}%")

# ─────────────────────────────────────────
# STEP 7 - Predict One Flight
# ─────────────────────────────────────────

sample = X_test.iloc[[0]]
result = model.predict(sample)[0]

print("\nStep 7: Sample Prediction")
print(f"Prediction: {'DELAYED' if result == 1 else 'ON TIME'}")

print("\nDone! Project complete.")