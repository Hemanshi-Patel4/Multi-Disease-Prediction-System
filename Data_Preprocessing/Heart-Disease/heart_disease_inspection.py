
import pandas as pd

file_path = "datasets/heart_disease/processed.cleveland.data"

columns = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "num"
]

df = pd.read_csv(
    file_path,
    header=None,
    names=columns,
    na_values=["?", "-9.0", "-9"]
)

print("Dataset Shape:", df.shape)

print("\nFirst 5 Records:")
print(df.head())

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nTarget Distribution:")
print(df["num"].value_counts(dropna=False))


# Step 2: Target conversion and feature inspection

# Convert target into binary classification
df["target"] = (df["num"] > 0).astype(int)

print("\nBinary Target Distribution:")
print(df["target"].value_counts())

# Define categorical and numerical features
categorical_cols = [
    "sex", "cp", "fbs", "restecg",
    "exang", "slope", "ca", "thal"
]

numerical_cols = [
    "age", "trestbps", "chol",
    "thalach", "oldpeak"
]

print("\nCategorical Feature Values:")
for col in categorical_cols:
    print(col, ":", sorted(df[col].dropna().unique()))

print("\nNumerical Feature Summary:")
print(df[numerical_cols].describe())


from sklearn.model_selection import train_test_split

# Separate input features and target
X = df.drop(columns=["num", "target"])
y = df["target"]

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

print("\nTraining Target Distribution:")
print(y_train.value_counts())

print("\nTesting Target Distribution:")
print(y_test.value_counts())

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

# Define feature groups
numerical_cols = [
    "age", "trestbps", "chol",
    "thalach", "oldpeak"
]

categorical_cols = [
    "sex", "cp", "fbs", "restecg",
    "exang", "slope", "ca", "thal"
]

# Numerical preprocessing
numerical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

# Categorical preprocessing
categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine both pipelines
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_pipeline, numerical_cols),
        ("cat", categorical_pipeline, categorical_cols)
    ]
)

# Fit only on training data
X_train_transformed = preprocessor.fit_transform(X_train)

# Transform testing data
X_test_transformed = preprocessor.transform(X_test)

print("\nTraining Transformed Shape:",
      X_train_transformed.shape)

print("Testing Transformed Shape:",
      X_test_transformed.shape)


# Step 5: Verify transformed feature names

feature_names = preprocessor.get_feature_names_out()

print("\nTransformed Feature Names:")
print(feature_names.tolist())

print("\nNumber of Transformed Features:",
      len(feature_names))

print("\nTraining Data Shape:",
      X_train_transformed.shape)

print("Testing Data Shape:",
      X_test_transformed.shape)

# Check missing values after preprocessing
import numpy as np

print("\nMissing Values in Training:",
      np.isnan(X_train_transformed).sum())

print("Missing Values in Testing:",
      np.isnan(X_test_transformed).sum())
