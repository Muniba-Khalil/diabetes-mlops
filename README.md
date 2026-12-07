# Diabetes Classification Using Scikit-learn, Git and DVC

## 1. Project Overview

This project performs diabetes classification using a synthetic diabetes dataset and Scikit-learn. Git is used for source code version control, while DVC is used to track datasets and trained models.

## 2. Dataset

- Dataset: `synthetic_diabetes.xlsx`
- Target column: `diabetes`
- Task: Binary classification

## 3. Data Preprocessing

The following preprocessing steps were performed:

1. Separated the dataset into feature columns and the target column.
2. Split the dataset into 80% training and 20% testing sets using stratified sampling.
3. Applied Min-Max scaling to the feature columns using Scikit-learn.
4. Applied SMOTE only to the training dataset to balance the classes.
5. Saved the processed datasets:
   - `train_scaled.csv`
   - `test_scaled.csv`
   - `train_smote.csv`
6. Tracked the processed datasets using DVC.

The test dataset was not resampled. The scaler was fitted on the training data and then used to transform the test data.

## 4. Model Training

Three Scikit-learn classification algorithms were trained:

- Logistic Regression
- Random Forest
- Support Vector Machine (SVM)

All models were trained using the SMOTE-balanced training dataset and evaluated on the original, untouched test dataset.

The trained models were saved as `.pkl` files and tracked using DVC.

## 5. Model Evaluation

The models were evaluated using accuracy, precision and recall.

| Model | Accuracy | Precision | Recall |
|---|---:|---:|---:|
| Logistic Regression | 96.00% | 98.56% | 95.20% |
| Random Forest | 100.00% | 100.00% | 100.00% |
| Support Vector Machine | 95.80% | 98.09% | 95.36% |

### Results

Random Forest achieved the highest scores, with 100% accuracy, precision and recall on the test dataset.

## 6. Project Structure

```text
diabetes-mlops/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── src/
│   ├── inspect_data.py
│   ├── preprocessing.py
│   └── train_models.py
│
├── models/
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   └── support_vector_machine.pkl
│
├── reports/
│   └── model_comparison.csv
│
├── notebooks/
├── evidence/
├── .dvc/
├── .gitignore
└── README.md
```

## 7. Tools and Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Imbalanced-learn (SMOTE)
- Git
- DVC

## 8. Version Control

Git was used to maintain the project source code and documentation.

DVC was used to track:
- Original diabetes dataset
- Processed training and testing datasets
- SMOTE-balanced training dataset
- Three trained classification models

## 9. Assignment Report and Evidence

The repository also includes the complete Assignment 1 report in PDF format:

Muniba_Khalil_04162313016_Assignment_1_Report.pdf

The PDF contains screenshots documenting the project implementation, data preprocessing, model training, evaluation results, and other relevant assignment work. It serves as visual evidence of the completed tasks.

## 10. Conclusion

The project demonstrates diabetes classification using three Scikit-learn algorithms, data preprocessing with Min-Max scaling and SMOTE, model evaluation using accuracy, precision and recall, and version control using Git and DVC.
