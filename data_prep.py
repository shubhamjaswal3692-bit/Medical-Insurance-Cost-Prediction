import os
import pandas as pd

DATA_FOLDER = "Data" if os.path.exists("Data") else "data"
CLEAN_FOLDER = "cleaned_data"


def get_bmi_category(bmi):
    if bmi < 18.5:
        return "Underweight"
    elif bmi < 25:
        return "Normal"
    elif bmi < 30:
        return "Overweight"
    else:
        return "Obese"


def get_age_group(age):
    if age <= 25:
        return "18-25"
    elif age <= 35:
        return "26-35"
    elif age <= 45:
        return "36-45"
    elif age <= 55:
        return "46-55"
    else:
        return "56+"


def find_dataset():
    expected = os.path.join(DATA_FOLDER, "medical_insurance.csv")
    if os.path.exists(expected):
        return expected
    if os.path.exists(DATA_FOLDER):
        csv_files = [f for f in os.listdir(DATA_FOLDER) if f.endswith(".csv")]
        if csv_files:
            return os.path.join(DATA_FOLDER, csv_files[0])
    return None


def main():
    filepath = find_dataset()
    if not filepath:
        print(f"Error: No CSV file found in '{DATA_FOLDER}' folder!")
        return

    print(f"1. Loading dataset: {filepath}")
    df = pd.read_csv(filepath)
    raw_rows = len(df)
    print(f"   Raw Shape: {df.shape}")

    # Standardize column names
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    # Clean categorical text values
    for col in ["sex", "smoker", "region"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.lower()

    # Convert numeric columns safely
    for col in ["age", "bmi", "children", "charges"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Handle missing values & remove duplicates
    missing_before = int(df.isna().sum().sum())
    df = df.dropna()
    duplicates_count = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    print(f"2. Cleaning Summary:")
    print(f"   Missing values removed: {missing_before}")
    print(f"   Duplicate rows removed: {duplicates_count}")
    print(f"   Cleaned Shape: {df.shape} (from {raw_rows} raw rows)")

    # Feature Engineering
    print("3. Performing Feature Engineering...")
    df["bmi_category"] = df["bmi"].apply(get_bmi_category)
    df["age_group"] = df["age"].apply(get_age_group)
    df["is_obese"] = (df["bmi"] >= 30).astype(int)
    df["smoker_flag"] = (df["smoker"] == "yes").astype(int)
    df["obese_smoker"] = df["is_obese"] * df["smoker_flag"]
    df["bmi_smoker"] = df["bmi"] * df["smoker_flag"]
    df["age_smoker"] = df["age"] * df["smoker_flag"]

    # Create encoded version for ML models & deliverables
    df_encoded = pd.get_dummies(
        df.drop(columns=["age_group"]),
        columns=["sex", "smoker", "region", "bmi_category"],
        drop_first=True,
        dtype=int,
    )

    os.makedirs(CLEAN_FOLDER, exist_ok=True)
    clean_path = os.path.join(CLEAN_FOLDER, "medical_insurance_clean.csv")
    encoded_path = os.path.join(CLEAN_FOLDER, "medical_insurance_encoded.csv")

    df.to_csv(clean_path, index=False)
    df_encoded.to_csv(encoded_path, index=False)

    print(f"\nDone! Saved:")
    print(f" - {clean_path} ({df.shape[0]} rows, {df.shape[1]} cols)")
    print(f" - {encoded_path} ({df_encoded.shape[0]} rows, {df_encoded.shape[1]} cols)")
    print(f"Columns: {list(df.columns)}")


if __name__ == "__main__":
    main()