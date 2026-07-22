# ==========================================
# House Price Prediction Data Preprocessing
# ==========================================

# Import Pandas
import pandas as pd

# ------------------------------------------
# Task 1: Load Dataset
# ------------------------------------------

# Load dataset
df = pd.read_csv("HousePricePrediction.csv")

# Display first 10 rows
print("========== First 10 Rows ==========")
print(df.head(10))


# ------------------------------------------
# Task 2: Data Exploration
# ------------------------------------------

# Display shape
print("\n========== Dataset Shape ==========")
print(df.shape)

# Display data types
print("\n========== Data Types ==========")
print(df.dtypes)

# Summary statistics
print("\n========== Summary Statistics ==========")
print(df.describe())


# ------------------------------------------
# Task 3: Data Cleaning
# ------------------------------------------

# Check missing values
print("\n========== Missing Values ==========")
print(df.isnull().sum())

# Fill missing numerical values with mean
numeric_columns = df.select_dtypes(include=['number']).columns

for col in numeric_columns:
    df[col] = df[col].fillna(df[col].mean())

# Fill missing categorical values with mode
categorical_columns = df.select_dtypes(include=['object']).columns

for col in categorical_columns:
    df[col] = df[col].fillna(df[col].mode()[0])

# Check duplicates
print("\n========== Duplicate Rows ==========")
print(df.duplicated().sum())

# Remove duplicates
df = df.drop_duplicates()

print("Dataset Shape After Removing Duplicates:")
print(df.shape)


# ------------------------------------------
# Task 4: Feature Selection
# ------------------------------------------

# Remove Id column if it exists
if "Id" in df.columns:
    df = df.drop("Id", axis=1)

print("\n========== Columns After Feature Selection ==========")
print(df.columns)


# ------------------------------------------
# Task 5: Data Preprocessing
# ------------------------------------------

# Convert categorical columns into numerical form
df = pd.get_dummies(df)

# Display final dataset preview
print("\n========== Final Processed Dataset ==========")
print(df.head())

print("\nDataset is ready for Machine Learning.")