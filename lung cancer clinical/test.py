import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load and prepare data
df = pd.read_csv("survey lung cancer.csv")
df = df.dropna()
df.columns = df.columns.str.strip()

# Convert data
new_columns = ['SMOKING', 'YELLOW_FINGERS', 'ANXIETY', 'PEER_PRESSURE', 
               'CHRONIC DISEASE', 'FATIGUE', 'ALLERGY', 'WHEEZING', 
               'ALCOHOL CONSUMING', 'COUGHING', 'SHORTNESS OF BREATH', 
               'SWALLOWING DIFFICULTY', 'CHEST PAIN']

for col in new_columns:
    if col in df.columns:
        df[col] = df[col].map({2: 1, 1: 0})

df['LUNG_CANCER'] = df['LUNG_CANCER'].map({'YES': 1, 'NO': 0})

# Feature engineering
df['GENDER'] = df['GENDER'].map({'M': 1, 'F': 0})

# Prepare features and target
X = df[['AGE', 'GENDER'] + new_columns]
y = df['LUNG_CANCER']

# Train model
print("Training model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)
print("Model trained successfully!")

# Take input from user
print("\n=== LUNG CANCER PREDICTION ===")
print("Please enter the following information:")

age = int(input("Age: "))
gender = input("Gender (M/F): ").upper()

print("\nEnter 1 for YES, 0 for NO:")
smoking = int(input("Do you smoke? "))
yellow_fingers = int(input("Yellow fingers? "))
anxiety = int(input("Anxiety? "))
peer_pressure = int(input("Peer pressure? "))
chronic_disease = int(input("Chronic disease? "))
fatigue = int(input("Fatigue? "))
allergy = int(input("Allergy? "))
wheezing = int(input("Wheezing? "))
alcohol = int(input("Alcohol consuming? "))
coughing = int(input("Coughing? "))
shortness_breath = int(input("Shortness of breath? "))
swallowing = int(input("Swallowing difficulty? "))
chest_pain = int(input("Chest pain? "))

# Create input data
input_data = [[age, 1 if gender == 'M' else 0, smoking, yellow_fingers, anxiety, 
               peer_pressure, chronic_disease, fatigue, allergy, wheezing, 
               alcohol, coughing, shortness_breath, swallowing, chest_pain]]

# Make prediction
prediction = model.predict(input_data)[0]
probability = model.predict_proba(input_data)[0]

result = "LUNG CANCER DETECTED" if prediction == 1 else "NO LUNG CANCER DETECTED"
confidence = probability[1] if prediction == 1 else probability[0]

print(f"\n=== RESULT ===")
print(f"Prediction: {result}")
print(f"Confidence: {confidence:.2%}")

if prediction == 1:
    print("\n⚠️  Please consult a doctor for further evaluation!")
else:
    print("\n✅ Low risk detected, but regular checkups are recommended!")