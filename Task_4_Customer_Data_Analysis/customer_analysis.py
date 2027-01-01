import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# CODSOFT TASK 4: CUSTOMER DATA ANALYSIS
# ==========================================

# 1. Set project paths

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
DATA_FILE = DATA_DIR / "customers.csv"

CHART_DIR = BASE_DIR / "charts"
REPORT_DIR = BASE_DIR / "reports"

# Create folders if they do not exist
DATA_DIR.mkdir(exist_ok=True)
CHART_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

# ==========================================
# 2. LOAD CUSTOMER DATA
# ==========================================

print("\n===== CUSTOMER DATA ANALYSIS =====")

if not DATA_FILE.exists():
    print("\nERROR: customers.csv file not found!")
    print("Please place customers.csv inside the data folder.")
    raise SystemExit(1)

try:
    df = pd.read_csv(DATA_FILE)
except Exception as e:
    print("Error reading CSV file:", e)
    raise SystemExit(1)

print("\nDataset loaded successfully!")

# ==========================================
# 3. UNDERSTAND THE DATASET
# ==========================================

print("\nFirst five customer records:")
print(df.head())

print("\nDataset information:")
df.info()

print("\nDataset shape:")
print(df.shape)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())

# ==========================================
# 4. DATA CLEANING
# ==========================================

required_columns = [
    "CustomerID",
    "Age",
    "City",
    "Category",
    "Amount"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    print("\nERROR: Missing columns:", missing_columns)
    raise SystemExit(1)

# Remove duplicate customer records
df = df.drop_duplicates().copy()

# Convert numeric columns
df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")

# Remove missing values
df = df.dropna(subset=required_columns).copy()

# Remove invalid ages and spending values
df = df[
    (df["Age"] >= 18) &
    (df["Age"] <= 100) &
    (df["Amount"] >= 0)
].copy()

if df.empty:
    print("\nERROR: No valid customer records available.")
    raise SystemExit(1)

print("\nData cleaning completed successfully!")

# ==========================================
# 5. CREATE AGE GROUPS
# ==========================================

df["AgeGroup"] = pd.cut(
    df["Age"],
    bins=[17, 25, 35, 100],
    labels=["18-25", "26-35", "36+"]
)

print("\nCustomer age groups:")
print(df[["CustomerID", "Age", "AgeGroup"]].head())

# ==========================================
# 6. CUSTOMER ANALYSIS BY AGE
# ==========================================

age_analysis = df.groupby(
    "AgeGroup",
    observed=False
).agg(
    Customers=("CustomerID", "nunique"),
    Total_Spending=("Amount", "sum")
)

print("\n===== AGE GROUP ANALYSIS =====")
print(age_analysis)

# ==========================================
# 7. CUSTOMER ANALYSIS BY CITY
# ==========================================

city_analysis = df.groupby("City").agg(
    Customers=("CustomerID", "nunique"),
    Total_Spending=("Amount", "sum")
)

print("\n===== CITY ANALYSIS =====")
print(city_analysis)

# ==========================================
# 8. PRODUCT CATEGORY ANALYSIS
# ==========================================

category_analysis = df.groupby("Category").agg(
    Customers=("CustomerID", "nunique"),
    Total_Spending=("Amount", "sum")
)

print("\n===== CATEGORY ANALYSIS =====")
print(category_analysis)

# ==========================================
# 9. IDENTIFY VALUABLE CUSTOMERS
# ==========================================

customer_spending = df.groupby(
    "CustomerID", as_index=False
).agg(
    Total_Spending=("Amount", "sum")
)

valuable_customers = customer_spending.sort_values(
    by="Total_Spending",
    ascending=False
)

print("\n===== TOP 5 VALUABLE CUSTOMERS =====")
print(valuable_customers.head(5))

# ==========================================
# 10. SAVE ANALYSIS REPORTS
# ==========================================

age_analysis.to_csv(
    REPORT_DIR / "age_analysis.csv"
)

city_analysis.to_csv(
    REPORT_DIR / "city_analysis.csv"
)

category_analysis.to_csv(
    REPORT_DIR / "category_analysis.csv"
)

valuable_customers.to_csv(
    REPORT_DIR / "valuable_customers.csv",
    index=False
)

df.to_csv(
    REPORT_DIR / "cleaned_customers.csv",
    index=False
)

print("\nAnalysis reports saved successfully!")

# ==========================================
# 11. AGE GROUP SPENDING CHART
# ==========================================

plt.figure(figsize=(8, 5))

age_analysis["Total_Spending"].plot(
    kind="bar",
    color="skyblue"
)

plt.title("Customer Spending by Age Group")
plt.xlabel("Age Group")
plt.ylabel("Total Spending")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    CHART_DIR / "age_group_spending.png"
)

plt.close()

# ==========================================
# 12. CITY SPENDING CHART
# ==========================================

plt.figure(figsize=(8, 5))

city_analysis["Total_Spending"].plot(
    kind="bar",
    color="lightgreen"
)

plt.title("Customer Spending by City")
plt.xlabel("City")
plt.ylabel("Total Spending")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    CHART_DIR / "city_spending.png"
)

plt.close()

# ==========================================
# 13. CATEGORY SPENDING CHART
# ==========================================

plt.figure(figsize=(8, 5))

category_analysis["Total_Spending"].plot(
    kind="bar",
    color="orange"
)

plt.title("Spending by Product Category")
plt.xlabel("Product Category")
plt.ylabel("Total Spending")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    CHART_DIR / "category_spending.png"
)

plt.close()

print("\nCharts generated successfully!")

# ==========================================
# 14. BUSINESS INSIGHTS
# ==========================================

print("\n===== BUSINESS INSIGHTS =====")

print(
    "Total Unique Customers:",
    df["CustomerID"].nunique()
)

print(
    "Total Spending:",
    df["Amount"].sum()
)

print(
    "Average Spending:",
    round(df["Amount"].mean(), 2)
)

print(
    "Highest Spending City:",
    city_analysis["Total_Spending"].idxmax()
)

print(
    "Most Valuable Age Group:",
    age_analysis["Total_Spending"].idxmax()
)

print(
    "Highest Spending Category:",
    category_analysis["Total_Spending"].idxmax()
)

print("\n=================================")
print("CUSTOMER DATA ANALYSIS COMPLETED!")
print("=================================")

print("\nReports saved in:", REPORT_DIR)
print("Charts saved in:", CHART_DIR)