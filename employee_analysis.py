import pandas as pd
import numpy as np

df = pd.read_csv("data/employee_data.csv")

print("\n========== ORIGINAL DATASET ==========")

print(df.head())

print("\n========== DATASET INFORMATION ==========")

print("Rows and Columns:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nDataset Information:")
df.info()

original_rows = len(df)

original_missing = df.isnull().sum().sum()

original_duplicates = df.duplicated().sum()

print("\n========== ORIGINAL DATA SUMMARY ==========")

print("Total Rows:", original_rows)

print("Missing Values:", original_missing)

print("Duplicate Records:", original_duplicates)

df = df.replace(r"^\s*$", np.nan, regex=True)


print("\n========== DUPLICATE RECORDS ==========")

print("Duplicates Found:", df.duplicated().sum())

df = df.drop_duplicates()

print("After Removing Duplicates:", df.shape)


print("\n========== MISSING VALUES ==========")

print(df.isnull().sum())


numeric_columns = df.select_dtypes(
    include=np.number
).columns

for column in numeric_columns:

    median_value = df[column].median()

    df[column] = df[column].fillna(median_value)


text_columns = df.select_dtypes(
    include=["object", "category"]
).columns

for column in text_columns:

    mode_values = df[column].mode()

    if not mode_values.empty:

        df[column] = df[column].fillna(mode_values[0])


print("\nMissing Values After Filling:")

print(df.isnull().sum())


print("\n========== DATA TYPES ==========")

print(df.dtypes)

date_columns = []

for column in date_columns:

    df[column] = pd.to_datetime(
        df[column],
        errors="coerce"
    )

print("\nUpdated Data Types:")

print(df.dtypes)


print("\n========== OUTLIER DETECTION ==========")

numeric_columns = df.select_dtypes(
    include=np.number
).columns

for column in numeric_columns:

    Q1 = df[column].quantile(0.25)

    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - (1.5 * IQR)

    upper_limit = Q3 + (1.5 * IQR)

    outliers = df[
        (df[column] < lower_limit) |
        (df[column] > upper_limit)
    ]

    print("\nColumn:", column)

    print("Lower Limit:", lower_limit)

    print("Upper Limit:", upper_limit)

    print("Outliers Found:", len(outliers))


print("\n========== TEXT STANDARDISATION ==========")

text_columns = df.select_dtypes(
    include="object"
).columns

for column in text_columns:

    df[column] = df[column].str.strip()

    # Convert text to lowercase
    df[column] = df[column].str.lower()


print("\nStandardised Data:")

print(df.head())


print("\n========== OUTLIER HANDLING ==========")

print("Outlier inspection completed.")

print("Potential outliers are retained for verification.")

cleaned_rows = len(df)

cleaned_missing = df.isnull().sum().sum()

cleaned_duplicates = df.duplicated().sum()


summary = pd.DataFrame({

    "Metric": [

        "Total Rows",

        "Missing Values",

        "Duplicate Records"

    ],

    "Before Cleaning": [

        original_rows,

        original_missing,

        original_duplicates

    ],

    "After Cleaning": [

        cleaned_rows,

        cleaned_missing,

        cleaned_duplicates

    ]

})

print("\n========== BEFORE AND AFTER SUMMARY ==========")

print(summary)


df.to_csv(
    "data/clean_data.csv",
    index=False
)

print("\n========== PROJECT COMPLETED ==========")

print("Cleaned Dataset Saved Successfully!")

print("File Name: clean_data.csv")

print("\nFinal Dataset Shape:", df.shape)