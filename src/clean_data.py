
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

input_path = BASE_DIR / "data" / "raw" / "Carbon Emission.csv"
output_path = BASE_DIR / "data" / "processed" / "cleaned_data.csv"

# Load dataset
df = pd.read_csv(input_path)

print("Original dataset shape:", df.shape)

# Standardize column names
df.columns = (
    df.columns.str.strip()
    .str.lower()
    .str.replace(" ", "_")
    .str.replace("carbonemission", "carbon_emission")
)

# Handle missing vehicle types
non_private = df["transport"].ne("private")

df.loc[non_private, "vehicle_type"] = (
    df.loc[non_private, "vehicle_type"]
    .fillna("not_applicable")
)

df["vehicle_type"] = df["vehicle_type"].fillna("unknown")

# Standardize categorical values
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip().str.lower()

# Remove duplicate records
df = df.drop_duplicates()

# Remove rows with missing target values
df = df.dropna(subset=["carbon_emission"])

# Remove invalid negative numerical values
numeric_cols = df.select_dtypes(include="number").columns
df = df[(df[numeric_cols] >= 0).all(axis=1)]

# Create processed folder if necessary
output_path.parent.mkdir(parents=True, exist_ok=True)

# Save cleaned dataset
df.to_csv(output_path, index=False)

print("\nCleaned dataset shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:", df.duplicated().sum())

print("\nFinal Column Names:")
print(df.columns.tolist())

print("\nData cleaning completed successfully!")
print("Saved to:", output_path)

