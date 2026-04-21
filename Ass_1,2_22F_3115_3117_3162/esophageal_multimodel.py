from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from ultralytics import YOLO
import pandas as pd
import numpy as np
import cv2
from sklearn.preprocessing import LabelEncoder

choice = input("Select model to predict (clinical/genomic/imaging): ").strip().lower()

if choice == "clinical":
    df = pd.read_csv("../data/esophageal/clinical/clinical.csv")
    categorical_cols = ['gender', 'race_list', 'tissue_source_site', 
                        'person_neoplasm_cancer_status', 'icd_10']
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df[f'{col}_encoded'] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
    feature_columns = ['age', 'stage_event', 'real_survival_time'] + [f'{col}_encoded' for col in categorical_cols]
    X = df[feature_columns]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_scaled, df['vital_status'])
    y_pred = rf_model.predict(X_scaled)
    print("Predictions:", y_pred)

elif choice == "genomic":
    final_df = pd.read_csv("esophageal/genomic_processed_high_accuracy.csv")
    X = final_df.drop(['patient_id', 'vital_status'], axis=1)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    xgb_model = XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.1, random_state=42)
    xgb_model.fit(X_scaled, final_df['vital_status'])
    y_pred = xgb_model.predict(X_scaled)
    print("Predictions:", y_pred)

elif choice == "imaging":
    image_path = input("Enter path to image: ").strip()
    model = YOLO("../data/esophageal/imaging/mlruns/497855241020948413/90d977f1c8f74512a0d64c9ab54daefa/artifacts/weights/best.pt")
    results = model.predict(source=image_path, imgsz=640, conf=0.25)
    img = cv2.imread(image_path)
    for result in results:
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy()
        for box, score, cls_id in zip(boxes, scores, class_ids):
            x1, y1, x2, y2 = map(int, box)
            label = f"Class {int(cls_id)}: {score:.2f}"
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    cv2.imshow("YOLOv8 Inference", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cv2.imwrite("output.jpg", img)
    print("Prediction complete. Output saved as output.jpg")

else:
    print("Invalid choice. Please select clinical, genomic, or imaging.")
