"""
train_model.py — Train Nigerian Crop Suitability Prediction Model
Dataset: Nigeria_Crop_Dataset.csv
Run: python train_model.py
"""
import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

print("Loading Nigerian Crop Dataset...")
df = pd.read_csv("Nigeria_Crop_Dataset.csv")
print(f"Dataset shape: {df.shape}")
print(f"\nCrop distribution:\n{df['label'].value_counts()}")

# Use only numeric features for ML
X = df[["N","P","K","temperature","humidity","ph","rainfall"]]
y = df["label"]

# Build soil type lookup (crop -> soil type)
soil_lookup = df.groupby("label")["soil_type"].first().to_dict()
print(f"\nSoil types mapped for {len(soil_lookup)} crops")

le = LabelEncoder()
y_encoded = le.fit_transform(y)
print(f"\nUnique crops ({len(le.classes_)}): {list(le.classes_)}")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train,X_test,y_train,y_test = train_test_split(
    X_scaled,y_encoded,test_size=0.2,random_state=42,stratify=y_encoded)

print("\nTraining Random Forest model...")
model = RandomForestClassifier(n_estimators=200,random_state=42,n_jobs=-1)
model.fit(X_train,y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test,y_pred)
print(f"\n✅ Accuracy: {accuracy*100:.2f}%")
print(classification_report(y_test,y_pred,target_names=le.classes_))

feature_names = ["N","P","K","temperature","humidity","ph","rainfall"]
importances = model.feature_importances_
print("\nFeature Importances:")
for name,imp in sorted(zip(feature_names,importances),key=lambda x:-x[1]):
    print(f"  {name:12s}: {imp:.4f}")

with open("model.pkl","wb") as f:
    pickle.dump({
        "model": model,
        "label_encoder": le,
        "scaler": scaler,
        "feature_names": feature_names,
        "accuracy": accuracy,
        "soil_lookup": soil_lookup
    }, f)

# ── XGBoost Comparison ───────────────────────────────────────────────────────
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score

print("\nTraining XGBoost model for comparison...")
xgb_model = XGBClassifier(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=6,
    random_state=42,
    eval_metric='mlogloss',
    verbosity=0
)
xgb_model.fit(X_train, y_train)
xgb_pred = xgb_model.predict(X_test)
xgb_acc = accuracy_score(y_test, xgb_pred)
print(f"✅ XGBoost Accuracy: {xgb_acc * 100:.2f}%")
print(f"\n📊 Model Comparison:")
print(f"   Random Forest : {accuracy * 100:.2f}%")
print(f"   XGBoost       : {xgb_acc * 100:.2f}%")
print(f"   Best Model    : {'Random Forest' if accuracy > xgb_acc else 'XGBoost'}")

print("\n✅ Model saved to model.pkl — now run: python app.py")
