"""The churn data, the pipeline and the simulated drift, shared by all the scripts of this lab.

The split and the pipeline are the same as in labs 01 to 03, so the champion trained here is
exactly the champion of lab 03 (same data, same settings, same seed).
"""

# Path builds folder and file paths
from pathlib import Path

# NumPy works with arrays of numbers and random choices
import numpy as np

# pandas works with tables
import pandas as pd

# tools that prepare the columns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

# cuts the data into parts
from sklearn.model_selection import train_test_split

# joins all the steps into one object
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# the folder of this file
LAB = Path(__file__).resolve().parent
# the raw table, and where to download it from
DATA_FILE = LAB / "data" / "telco_churn.csv"
DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
)
# one fixed seed, so every run gives the same result
SEED = 42

# columns with real numbers
NUMBERS = ["tenure", "MonthlyCharges", "TotalCharges"]
# columns with categories
CATEGORIES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

# the settings of the champion, found by the search in lab 01 and logged in lab 03
CHAMPION_SETTINGS = {
    "n_estimators": 300,
    "max_depth": 2,
    "learning_rate": 0.03,
    "subsample": 0.6,
    "colsample_bytree": 0.6,
    "min_child_weight": 5,
    "random_state": SEED,
    "n_jobs": 1,
}

# the simulated change in the world: prices go up 30%, and 60% of two-year contracts
# become month-to-month (the company stopped renewing two-year contracts)
PRICE_RISE = 1.30
SHARE_MOVED_TO_MONTHLY = 0.60


def split_three():
    """The raw rows in three parts, as in labs 01 to 03: 60% training, 20% new, 20% test."""
    # read the table
    raw = pd.read_csv(DATA_FILE)
    # put the 20% test part aside, keeping the share of leavers the same in each part
    rest, test = train_test_split(raw, test_size=0.20, stratify=raw["Churn"], random_state=SEED)
    # split the rest into training (75% of it = 60% of all) and new customers (25% = 20%)
    train, new = train_test_split(rest, test_size=0.25, stratify=rest["Churn"], random_state=SEED)
    # give back the three parts, with the Churn column still in them
    return train, new, test


def answers(table):
    """The Churn column as numbers: 1 = left, 0 = stayed."""
    return (table["Churn"] == "Yes").astype(int)


def customers(table):
    """Everything except the Churn column: what the API receives."""
    return table.drop(columns="Churn")


def apply_drift(table, seed=SEED):
    """Change the customers the way the simulated world changed. The answers stay the same."""
    # work on a copy, so the original table never changes
    table = table.copy()
    # the same random choices every time for the same seed
    rng = np.random.default_rng(seed)
    # every bill goes up 30%
    table["MonthlyCharges"] = (table["MonthlyCharges"] * PRICE_RISE).round(2)
    # so does everything paid so far; the column is text in the raw file, with blanks for new customers
    total = pd.to_numeric(table["TotalCharges"], errors="coerce") * PRICE_RISE
    table["TotalCharges"] = total.round(2).astype(str).replace("nan", " ")
    # the two-year customers, and a random 60% of them
    two_year = table.index[table["Contract"] == "Two year"]
    moved = rng.choice(two_year, size=int(SHARE_MOVED_TO_MONTHLY * len(two_year)), replace=False)
    # they now have month-to-month contracts
    table.loc[moved, "Contract"] = "Month-to-month"
    # give back the changed table
    return table


def clean(table):
    """Fix the column that holds numbers as text."""
    # work on a copy, so the raw table never changes
    table = table.copy()
    # text to numbers, a blank becomes a missing value
    table["TotalCharges"] = pd.to_numeric(table["TotalCharges"], errors="coerce")
    # a customer in month 0 has paid nothing yet
    table.loc[table["tenure"] == 0, "TotalCharges"] = 0
    # give back the fixed table
    return table


def make_pipeline(model):
    """Raw rows in, predictions out: clean, prepare the columns, then the model."""
    # numbers: fill gaps, then scale
    number_steps = Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    # categories: fill gaps, then 0/1 columns
    category_steps = Pipeline(
        [
            ("fill", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    # each group of columns gets its own steps
    prepare = ColumnTransformer(
        [("numbers", number_steps, NUMBERS), ("categories", category_steps, CATEGORIES)]
    )
    # cleaning, the preparation, then the model
    return Pipeline([("clean", FunctionTransformer(clean)), ("prepare", prepare), ("model", model)])
