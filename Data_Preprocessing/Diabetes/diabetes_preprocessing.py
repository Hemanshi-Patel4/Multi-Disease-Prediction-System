
import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv(r"C:\Users\patel\OneDrive\Desktop\Msc-2\BrainyBeam\Multi-Disease Prediction System\datasets\diabetes\diabetes.csv")

# Dataset information
print("Dataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Categorical columns
categorical_cols = df.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print("\nCategorical Columns:")
print(categorical_cols)

# Numerical columns
numerical_cols = df.select_dtypes(
    include=np.number
).columns.tolist()

print("\nNumerical Columns:")
print(numerical_cols)

# Target distribution
print("\nTarget Distribution:")
print(df["Outcome"].value_counts())



# Step 2: Handle suspicious zero values

# Columns where zero represents missing information
zero_as_missing = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

# Replace zero with NaN
df[zero_as_missing] = df[zero_as_missing].replace(0, np.nan)

print("\nMissing Values After Zero Handling:")
print(df.isnull().sum())

print("\nDataset Shape After Zero Handling:")
print(df.shape)



from sklearn.model_selection import train_test_split

# Separate input features and target
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# Split dataset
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


from sklearn.impute import SimpleImputer

# Step 4: Missing Value Imputation

# Create median imputer
imputer = SimpleImputer(strategy="median")

# Fit only on training data
X_train_imputed = imputer.fit_transform(X_train)

# Transform testing data using training median
X_test_imputed = imputer.transform(X_test)

# Convert arrays back to DataFrames
X_train_imputed = pd.DataFrame(
    X_train_imputed,
    columns=X_train.columns,
    index=X_train.index
)

X_test_imputed = pd.DataFrame(
    X_test_imputed,
    columns=X_test.columns,
    index=X_test.index
)

# Verify missing values
print("\nTraining Missing Values After Imputation:")
print(X_train_imputed.isnull().sum())

print("\nTesting Missing Values After Imputation:")
print(X_test_imputed.isnull().sum())

print("\nFinal Training Shape:", X_train_imputed.shape)
print("Final Testing Shape:", X_test_imputed.shape)


# Step 5: Verify transformed features and dimensions

print("\nTransformed Feature Names:")
print(X_train_imputed.columns.tolist())

print("\nTraining Data Dimensions:")
print(X_train_imputed.shape)

print("\nTesting Data Dimensions:")
print(X_test_imputed.shape)

print("\nTraining Data Sample:")
print(X_train_imputed.head())

# Final missing value check
print("\nTotal Missing Values in Training:",
      X_train_imputed.isnull().sum().sum())

print("Total Missing Values in Testing:",
      X_test_imputed.isnull().sum().sum())
