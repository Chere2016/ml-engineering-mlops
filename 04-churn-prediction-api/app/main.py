"""The web API: /health and /predict."""

# logging writes messages to the terminal
import logging

# makes a function that runs code when the app starts and stops
from contextlib import asynccontextmanager

# pandas makes a one-row table, the input the pipeline expects
import pandas as pd

# FastAPI builds the API, HTTPException sends an error answer, Request gives access to the app
from fastapi import FastAPI, HTTPException, Request

# the settings and the function that loads the model
from app.model import THRESHOLD, load_champion

# the shapes of the data in and out
from app.schemas import Customer, Health, ModelInfo, Prediction

# a logger with the name of this file
log = logging.getLogger(__name__)


def create_app(loader=load_champion):
    """Build the API. Tests pass their own loader, so they don't need the real model."""

    # this runs once when the server starts, and the part after yield when it stops
    @asynccontextmanager
    async def lifespan(app):
        """Load the model once at start-up, not for every request."""
        # try to load the model
        try:
            app.state.loaded = loader()
            # say which version is in use
            log.info("loaded %s version %s", app.state.loaded.name, app.state.loaded.version)
        # if it fails, the API still starts, and /health reports the problem
        except Exception:
            app.state.loaded = None
            # write the full error to the terminal
            log.exception("could not load the model")
        # the server runs here
        yield

    # the app, with a title and a description for the /docs page
    app = FastAPI(
        title="Churn prediction API",
        description="Sends back the chance that a customer leaves, and whether to send them an offer.",
        version="1.0.0",
        lifespan=lifespan,
    )

    # function that turns the loaded model into the facts the answers show
    def model_info(loaded):
        """Name, version and run of the model."""
        return ModelInfo(name=loaded.name, version=loaded.version, run_id=loaded.run_id)

    # GET /health: is the API ready?
    @app.get("/health", response_model=Health)
    def health(request: Request):
        """Report whether a model is loaded, and which one."""
        # the model loaded at start-up
        loaded = request.app.state.loaded
        # no model: answer with error code 503, "service unavailable"
        if loaded is None:
            raise HTTPException(status_code=503, detail="no model is loaded")
        # a model is loaded: all is well
        return Health(status="ok", model=model_info(loaded))

    # POST /predict: one customer in, one prediction out
    @app.post("/predict", response_model=Prediction)
    def predict(customer: Customer, request: Request):
        """Chance of leaving for one customer. FastAPI has already checked every field."""
        # the model loaded at start-up
        loaded = request.app.state.loaded
        # without a model there is no answer
        if loaded is None:
            raise HTTPException(status_code=503, detail="no model is loaded")
        # the customer as a one-row table, with the same column names as the raw data
        row = pd.DataFrame([customer.model_dump()])
        # the pipeline cleans, prepares and predicts, column 1 is "leaves"
        probability = float(loaded.model.predict_proba(row)[0, 1])
        # the answer, with the model version so every prediction can be traced
        return Prediction(
            customerID=customer.customerID,
            churn_probability=round(probability, 4),
            send_offer=probability >= THRESHOLD,
            threshold=THRESHOLD,
            model=model_info(loaded),
        )

    # give back the finished app
    return app


# the app that uvicorn runs
app = create_app()
