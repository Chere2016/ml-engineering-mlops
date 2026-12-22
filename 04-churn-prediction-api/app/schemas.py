"""The shape of the data that goes in and out of the API. Pydantic checks every field.

WHAT THIS FILE DOES
-------------------
This file is the order form and the answer form of the API:

    Customer     the order: what a caller must send to /predict
    Prediction   the answer from /predict
    Health       the answer from /health
    ModelInfo    which model answered (used inside Prediction and Health)

WHY WE NEED IT
--------------
The model only understands customers that look like the training data.
If someone sends "tenure": "abc", or forgets the Contract field, the model could
crash or, worse, give a wrong number without any warning.
So we check every order BEFORE it reaches the model. A bad order is refused with
error code 422 and a message that says which field is wrong. The model is never asked.

WHAT JSON IS
------------
JSON is plain text that programs use to send data to each other:

    {"tenure": 2, "Contract": "Month-to-month"}

A name in quotes, a colon, then the value. Text goes in quotes, numbers don't.
This is what you saw in the black box on the /docs page.

WHAT PYDANTIC IS
----------------
Pydantic is the library that does the checking. You write a class, list the fields
with their types, and Pydantic checks each incoming JSON against it.
FastAPI uses Pydantic for us: in main.py, writing `customer: Customer` is enough.

HOW TO READ A FIELD
-------------------
    tenure: int = Field(ge=0, le=120)
    name    type  extra rules

  int means a whole number. ge = "greater or equal", le = "less or equal".
  So tenure must be a whole number from 0 to 120 (up to 10 years).
  gt = "greater than": MonthlyCharges must be above 0.

    Contract: Literal["Month-to-month", "One year", "Two year"]

  Literal means: only these exact values. "two year" with a small t is refused.

    customerID: str | None = Field(default=None, max_length=50)

  str | None means "text, or nothing". default=None makes the field optional.
  A field without a default is required.

YesNo and InternetExtra are short names for lists that many fields share,
so we don't write the same list eight times.

THE model_config PART
---------------------
extra="forbid" refuses fields we don't know, for example a typo such as "tenur".
The caller gets a clear error instead of the field being quietly ignored.

json_schema_extra holds the example customer that the /docs page shows and fills in.
It is a real customer from the data (3668-QPYBK), who did leave.

WHERE YOU SEE THIS FILE ON THE /docs PAGE
-----------------------------------------
The "Schemas" list at the bottom of /docs is built from these classes.
The short line under each class name ("One customer, ...") appears there too.

COMMON MISTAKES
---------------
- Field names that differ from the training columns ("Tenure" instead of "tenure"):
  main.py turns the customer into a table, and the pipeline looks for the exact names.
- Rules that are too strict: le=100 on MonthlyCharges would refuse real customers.
- Thinking the check makes the data true: Pydantic checks the type and the range, not
  whether the numbers make sense together (for example TotalCharges and tenure).
"""

# Literal lists the only values a field may have
from typing import Literal

# BaseModel describes a JSON object, Field adds rules to one field
from pydantic import BaseModel, ConfigDict, Field

# the answers used by many yes/no columns
YesNo = Literal["Yes", "No"]
# columns about extra internet services also allow "No internet service"
InternetExtra = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    """One customer, with the same columns as the raw data file."""

    # refuse fields that are not listed here, for example a typo such as "tenur"
    model_config = ConfigDict(
        extra="forbid",
        # an example that the /docs page shows and fills in
        json_schema_extra={
            "examples": [
                {
                    "customerID": "3668-QPYBK",
                    "gender": "Male",
                    "SeniorCitizen": 0,
                    "Partner": "No",
                    "Dependents": "No",
                    "tenure": 2,
                    "PhoneService": "Yes",
                    "MultipleLines": "No",
                    "InternetService": "DSL",
                    "OnlineSecurity": "Yes",
                    "OnlineBackup": "Yes",
                    "DeviceProtection": "No",
                    "TechSupport": "No",
                    "StreamingTV": "No",
                    "StreamingMovies": "No",
                    "Contract": "Month-to-month",
                    "PaperlessBilling": "Yes",
                    "PaymentMethod": "Mailed check",
                    "MonthlyCharges": 53.85,
                    "TotalCharges": 108.15,
                }
            ]
        },
    )

    # an ID is optional, it is only sent back so the caller can match the answer
    customerID: str | None = Field(default=None, max_length=50)
    # the person
    gender: Literal["Female", "Male"]
    # 1 = senior citizen, 0 = not
    SeniorCitizen: Literal[0, 1]
    # has a partner
    Partner: YesNo
    # has people who depend on them
    Dependents: YesNo
    # months as a customer, from 0 to 10 years
    tenure: int = Field(ge=0, le=120)
    # has a phone line
    PhoneService: YesNo
    # has more than one phone line
    MultipleLines: Literal["Yes", "No", "No phone service"]
    # type of internet
    InternetService: Literal["DSL", "Fiber optic", "No"]
    # the six extra internet services
    OnlineSecurity: InternetExtra
    OnlineBackup: InternetExtra
    DeviceProtection: InternetExtra
    TechSupport: InternetExtra
    StreamingTV: InternetExtra
    StreamingMovies: InternetExtra
    # kind of contract
    Contract: Literal["Month-to-month", "One year", "Two year"]
    # gets bills by email instead of paper
    PaperlessBilling: YesNo
    # how the customer pays
    PaymentMethod: Literal[
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ]
    # the bill each month, more than 0
    MonthlyCharges: float = Field(gt=0, le=1000)
    # everything paid so far, 0 for a brand-new customer
    TotalCharges: float = Field(ge=0, le=100_000)


class ModelInfo(BaseModel):
    """Which model gave the answer."""

    # the name in the MLflow registry
    name: str
    # the version number in the registry
    version: str
    # the MLflow run that trained it
    run_id: str


class Prediction(BaseModel):
    """The answer for one customer."""

    # the ID that was sent in, if any
    customerID: str | None
    # the chance of leaving, from 0 to 1
    churn_probability: float
    # True when the chance reaches the threshold
    send_offer: bool
    # the chance from which an offer is sent
    threshold: float
    # the model that made the prediction
    model: ModelInfo


class Health(BaseModel):
    """The answer of the health check."""

    # "ok" when the API can make predictions
    status: str
    # the model in use, empty if none is loaded
    model: ModelInfo | None
