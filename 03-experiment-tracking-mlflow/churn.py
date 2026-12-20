"""The churn data and pipeline from labs 01 and 02, shared by the notebook and the script."""

# Path builds folder and file paths
from pathlib import Path

# NumPy works with arrays of numbers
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
# the raw table
DATA_FILE = LAB / "data" / "telco_churn.csv"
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
# the six extra services a customer can add to the internet
EXTRAS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def load_split():
    """Raw rows split as in the other labs: 60% training, 20% new customers. The 20% test part stays closed."""
    # read the table
    raw = pd.read_csv(DATA_FILE)
    # 1 = left, 0 = stayed
    y = (raw["Churn"] == "Yes").astype(int)
    # everything except the answer
    X = raw.drop(columns="Churn")
    # put the test part aside
    X_rest, _, y_rest, _ = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
    # split the rest into training and new customers
    X_train, X_new, y_train, y_new = train_test_split(
        X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=SEED
    )
    # give back the four parts
    return X_train, X_new, y_train, y_new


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


def add_features(table):
    """Add the three new columns from lab 02."""
    # work on a copy
    table = table.copy()
    # months as a customer, in groups
    table["tenure_group"] = pd.cut(
        table["tenure"], [-1, 6, 12, 24, 48, np.inf], labels=["0-6", "7-12", "13-24", "25-48", "49+"]
    ).astype(str)
    # number of extra services
    table["extra_services"] = (table[EXTRAS] == "Yes").sum(axis=1)
    # average paid per month so far
    table["average_charge"] = table["TotalCharges"] / table["tenure"].clip(lower=1)
    # give back the bigger table
    return table


def make_pipeline(model, new_features=False, extra_numbers=()):
    """Raw rows in, predictions out."""
    # start with the original columns
    numbers, categories = NUMBERS + list(extra_numbers), list(CATEGORIES)
    # cleaning always comes first
    steps = [("clean", FunctionTransformer(clean))]
    # add the new columns if asked
    if new_features:
        # the step that makes them
        steps.append(("features", FunctionTransformer(add_features)))
        # the new number columns
        numbers += ["extra_services", "average_charge"]
        # the new category column
        categories += ["tenure_group"]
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
        [("numbers", number_steps, numbers), ("categories", category_steps, categories)]
    )
    # the preparation, then the model
    return Pipeline([*steps, ("prepare", prepare), ("model", model)])


def add_leaky_column(X_train, y_train, X_new):
    """The mistake from lab 02: a column made from the answers."""

    # all the categories of a customer as one text
    def profile(table):
        """Join the categories of each row."""
        return table[CATEGORIES].astype(str).agg("|".join, axis=1)

    # the share of leavers per profile, worked out with each customer's own answer
    rate = y_train.groupby(profile(X_train)).mean()
    # the training table with the leaky column
    train_table = X_train.assign(profile_rate=profile(X_train).map(rate))
    # the same column for new customers, the overall share if the profile is unknown
    new_table = X_new.assign(profile_rate=profile(X_new).map(rate).fillna(y_train.mean()))
    # give back both tables
    return train_table, new_table
