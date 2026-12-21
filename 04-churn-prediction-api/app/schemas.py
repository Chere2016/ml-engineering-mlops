"""The shape of the data that goes in and out of the API. Pydantic checks every field."""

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
