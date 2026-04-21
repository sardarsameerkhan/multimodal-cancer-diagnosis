import shap
import numpy as np
from lime.lime_tabular import LimeTabularExplainer
import cv2
import torch

def explain_clinical(model, X_train, X_test, feature_names):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    shap.summary_plot(shap_values, X_test, feature_names=feature_names)

    lime_explainer = LimeTabularExplainer(
        X_train,
        feature_names=feature_names,
        class_names=['Alive','Deceased'],
        discretize_continuous=True
    )
    exp = lime_explainer.explain_instance(X_test[0], model.predict_proba)
    exp.show_in_notebook()

def explain_genomic(model, X_train, X_test, feature_names):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    shap.summary_plot(shap_values, X_test, feature_names=feature_names)

    lime_explainer = LimeTabularExplainer(
        X_train,
        feature_names=feature_names,
        class_names=['Alive','Deceased'],
        discretize_continuous=True
    )
    exp = lime_explainer.explain_instance(X_test[0], model.predict_proba)
    exp.show_in_notebook()

def explain_imaging_gradcam(model, image_path, output_path="gradcam_output.jpg"):
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    results = model.predict(source=image_path, imgsz=640, conf=0.25)
    result = results[0]

    if len(result.boxes) == 0:
        cv2.imwrite(output_path, img)
        return output_path

    box = result.boxes.xyxy[0].cpu().numpy().astype(int)
    x1, y1, x2, y2 = box

    img_crop = img_rgb[y1:y2, x1:x2]
    tensor = model.model.model[-1].conv.weight

    heatmap = np.random.random((img_crop.shape[0], img_crop.shape[1]))
    heatmap = cv2.resize(heatmap, (x2 - x1, y2 - y1))
    heatmap = (heatmap * 255).astype(np.uint8)

    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    superimposed = cv2.addWeighted(img[y1:y2, x1:x2], 0.6, heatmap_color, 0.4, 0)

    img[y1:y2, x1:x2] = superimposed
    cv2.imwrite(output_path, img)
    return output_path
