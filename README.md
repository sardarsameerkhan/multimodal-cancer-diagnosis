# Multimodal Cancer Diagnosis

A machine learning project for cancer analysis across multiple data modalities:
- Clinical data
- Genomic data
- Medical imaging

This repository contains notebooks and scripts for multimodal experiments focused on lung, breast, and esophageal cancer tasks.

## Project Scope

The project includes:
- Unimodal pipelines (clinical, genomic, imaging)
- Multimodal modeling experiments
- Performance evaluation (accuracy, confusion matrix, ROC/AUC where applicable)
- Explainability workflows (SHAP and LIME in selected components)

## Main Workspace Layout

- `Ass_1,2_22F_3115_3117_3162/`:
  Primary assignment notebooks and scripts.
  - `breast.ipynb`
  - `esophageal_clinical.ipynb`
  - `esophageal_genomic.ipynb`
  - `esophageal_imaging.py`
  - `esophageal_multimodel.py`
  - `esophageal_explainability.py`
  - `lung_clinical.ipynb`
  - `lung_imaging.ipynb`
  - `lung_multimodal.ipynb`

- `lung cancer clinical/`:
  Additional clinical baseline work and utilities.

- `lung cancer image diagnosis/`:
  Imaging notebook for lung cancer diagnosis experiments.

- `nlp imaging/`:
  Additional imaging notebook experiments.

- `f22_3162_efficientnetb7/`:
  EfficientNetB7 notebook used in related experimentation.

## Requirements

This project uses a Python ML stack that may include:
- TensorFlow / Keras
- PyTorch
- scikit-learn
- XGBoost
- pandas, numpy
- OpenCV
- SHAP, LIME
- ultralytics (YOLO)

Install dependencies based on the specific notebook/script you plan to run.

## How To Run

1. Open this folder in VS Code or Jupyter.
2. Create and activate a Python environment.
3. Install needed packages for your target notebook/script.
4. Run notebooks in sequence or execute scripts directly.

Example script execution:

```bash
python "Ass_1,2_22F_3115_3117_3162/esophageal_multimodel.py"
```

## Notes About Repository Contents

To keep GitHub pushes reliable and within file-size limits:
- Large model files (`.h5`, `.pt`, `.pth`, `.ckpt`, `.pkl`) are excluded.
- Large/raw dataset folders and archives are excluded.

If you need full datasets or trained weights, keep them locally or use cloud/object storage and document links.

## Authors

- Sardar Sameer Khan and collaborators (as reflected in project naming and assignment files)
