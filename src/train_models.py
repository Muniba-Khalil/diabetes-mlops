
import pandas as pd
import joblib
import os

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import accuracy_score, precision_score, recall_score

# Load processed datasets
train_data = pd.read_csv("data/processed/train_smote.csv")
test_data = pd.read_csv("data/processed/test_scaled.csv")

X_train = train_data.drop("diabetes", axis=1)
y_train = train_data["diabetes"]

X_test = test_data.drop("diabetes", axis=1)
y_test = test_data["diabetes"]

# Define three classification models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        random_state=42
    ),
    "Support Vector Machine": SVC()
}

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

results = []

# Train, evaluate and save each model
for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall
    })

    filename = name.lower().replace(" ", "_") + ".pkl"
    joblib.dump(model, f"models/{filename}")

    print(f"\n{name}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")

# Create comparison table
results_df = pd.DataFrame(results)
results_df.to_csv("reports/model_comparison.csv", index=False)

print("\nModel Comparison:")
print(results_df.to_string(index=False))

print("\nAll three models trained and saved successfully!")
