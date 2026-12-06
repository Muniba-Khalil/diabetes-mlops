
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE

# 1. Load dataset
df = pd.read_excel("data/raw/synthetic_diabetes.xlsx")

# Separate features and target
X = df.drop("diabetes", axis=1)
y = df["diabetes"]

# 2. Split into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 3. Apply Min-Max scaling
scaler = MinMaxScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert scaled features back to DataFrames
X_train_scaled = pd.DataFrame(
    X_train_scaled, columns=X.columns
)
X_test_scaled = pd.DataFrame(
    X_test_scaled, columns=X.columns
)

# 4. Apply SMOTE to training data only
smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train_scaled, y_train
)

# 5. Save processed dataset versions
train_scaled = X_train_scaled.copy()
train_scaled["diabetes"] = y_train.reset_index(drop=True)

test_scaled = X_test_scaled.copy()
test_scaled["diabetes"] = y_test.reset_index(drop=True)

train_smote = X_train_smote.copy()
train_smote["diabetes"] = y_train_smote

train_scaled.to_csv("data/processed/train_scaled.csv", index=False)
test_scaled.to_csv("data/processed/test_scaled.csv", index=False)
train_smote.to_csv("data/processed/train_smote.csv", index=False)

print("Preprocessing completed successfully!")
print("Training records before SMOTE:", len(train_scaled))
print("Testing records:", len(test_scaled))
print("Training records after SMOTE:", len(train_smote))
print("\nClass distribution after SMOTE:")
print(train_smote["diabetes"].value_counts())
