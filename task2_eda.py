import pandas as pd

# LOAD DATA
df = pd.read_csv("data/clean_data.csv")

print("\n========== EMPLOYEE DATA ==========")
print(df.head())
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())

num = df.select_dtypes(include="number")
cat = df.select_dtypes(include="object").columns

print("\n========== SUMMARY STATISTICS ==========")
print(num.agg(["mean", "median", "min", "max", "std"]).round(2))


print("\n========== GROUPBY ANALYSIS ==========")
for col in cat:
    if df[col].nunique() <= 20:
        print("\nGroup:", col)
        print(df.groupby(col)[num.columns].agg(["mean", "count"]).round(2))


print("\n========== CORRELATION ==========")
corr = num.corr()
print(corr.round(2))

top3 = corr.where(
    ~pd.DataFrame(
        [[i >= j for j in range(len(corr))] for i in range(len(corr))],
        index=corr.index, columns=corr.columns
    )
).stack().abs().sort_values(ascending=False).head(3)

print("\nTop 3 Relationships:")
for (a, b), value in top3.items():
    print(a, "and", b, ":", round(corr.loc[a, b], 2))

print("\n========== BUSINESS QUESTIONS ==========")
print("Q1: Total Employees:", len(df))

dept = next((c for c in df.columns if c.lower() in ["department", "dept"]), None)
salary = next((c for c in df.columns if c.lower() in ["salary", "income"]), None)
age = next((c for c in df.columns if c.lower() == "age"), None)
city = next((c for c in df.columns if c.lower() == "city"), None)

if dept and salary:
    result = df.groupby(dept)[salary].mean().sort_values(ascending=False)
    print("\nQ2: Average Salary by Department")
    print(result.round(2))
    print("Highest Department:", result.idxmax())

if age:
    print("\nQ3: Average Employee Age:", round(df[age].mean(), 2))

if city:
    print("\nQ4: Employees by City")
    print(df[city].value_counts())

print("\n========== MERGE ANALYSIS ==========")
if dept:
    budget = pd.DataFrame({
        dept: df[dept].dropna().unique(),
        "budget": [500000 + i * 100000
                   for i in range(df[dept].nunique())]
    })
    merged = pd.merge(df, budget, on=dept, how="left")
    print(merged.head())
    print("Merged Shape:", merged.shape)

print("\n========== PIVOT TABLE ==========")
groups = [c for c in cat if 1 < df[c].nunique() <= 20]

if len(groups) >= 2 and len(num.columns) > 0:
    pivot = pd.pivot_table(
        df, index=groups[0], columns=groups[1],
        values=num.columns[0], aggfunc="mean"
    )
    print(pivot.round(2))
else:
    print("Not enough categorical columns for pivot table.")
