"""The web API: /health and /predict. New in lab 06: every prediction is written to a log.

WHAT THIS FILE DOES
-------------------
This is the API itself, the "waiter". It does three things:

    1. loads the model once, when the server starts (model.py reads the folder model/)
    2. answers GET /health    "are you ready?"
    3. answers POST /predict  "here is a customer, will they leave?"

HOW IT IS STARTED
-----------------
    uv run uvicorn app.main:app --port 8000

uvicorn is the server program. It waits for messages at port 8000.
"app.main:app" means: the folder app, the file main.py, the variable called app
(the last line of this file).

The two libraries share the work:
    uvicorn   the network part: receives the messages and sends the answers back
    FastAPI   our part: which function answers which address, and checking the data

THE TIMELINE
------------
    server starts      -> lifespan() runs -> load_model() -> model kept in app.state.loaded
    order at /predict  -> FastAPI checks it with Customer -> predict() runs -> answer sent
    Ctrl+C             -> server stops, the model is gone from memory

KEY WORDS IN THIS FILE
----------------------
@app.get("/health") and @app.post("/predict")
    A line starting with @ is a decorator. Here it connects a web address to the
    function below it. GET means "I only ask". POST means "I'm sending you data".
    FastAPI also adds a row for each one to the /docs page.

response_model=Prediction
    The answer must have the shape of Prediction from schemas.py.

customer: Customer
    FastAPI reads the JSON the caller sent, checks it with Customer and hands us a ready
    Customer object. If the JSON is wrong, predict() never runs: the caller gets error 422.

request: Request
    The incoming message. We only use it to reach request.app.state.loaded,
    the model we stored at start-up.

app.state
    A place on the app to keep things between requests. We keep the model there.

HTTPException(status_code=503, ...)
    Sends an error answer. Status codes are numbers that say how it went:
    200 = OK, 422 = your data is wrong, 503 = I can't answer right now (no model).

lifespan, @asynccontextmanager and yield
    Code before yield runs when the server starts. The server runs during yield.
    Code after yield would run when the server stops. FastAPI asks for this shape;
    async is a Python keyword for functions that can wait. You can use it as a pattern.

WHY create_app() IS A FUNCTION
------------------------------
The tests (tests/conftest.py) build the app with a fake model:

    create_app(loader=fake_loader)

so they run in about a second, without the real model. The real server uses
the default loader, load_model. Passing in the part you need, instead of fixing it
inside, is called dependency injection.

THE STEPS INSIDE predict()
--------------------------
    customer.model_dump()        Customer object -> plain dict {"tenure": 2, ...}
    pd.DataFrame([...])          dict -> table with one row, the same columns as the CSV
    predict_proba(row)           -> [[0.7166, 0.2834]]  (chance of staying, chance of leaving)
    [0, 1]                       row 0, column 1 -> 0.2834
    float(...)                   numpy number -> normal Python number that JSON can send
    round(..., 4)                keep 4 decimals
    probability >= THRESHOLD     0.2834 >= 0.19 -> True -> send an offer

WHY THE TEXT UNDER health() AND predict() IS SHORT
--------------------------------------------------
FastAPI shows that text on the /docs page ("Chance of leaving for one customer...").
It is written for the people who call the API. The explanation for you lives here.

COMMON MISTAKES
---------------
- Loading the model inside predict(): it would load again for every customer.
- Forgetting [0, 1]: predict_proba gives a table, not one number.
- Using predict() instead of predict_proba(): predict() uses 0.5, not our 0.19.
- Sending a numpy number back: we convert it with float() first.
- If loading fails, the server still starts and /health answers 503. That is on purpose:
  you can see the problem, instead of a server that refuses to start.
"""

# logging writes messages to the terminal
import logging

# makes a function that runs code when the app starts and stops
from contextlib import asynccontextmanager

# pandas makes a one-row table, the input the pipeline expects
import pandas as pd

# FastAPI builds the API, HTTPException sends an error answer, Request gives access to the app
from fastapi import FastAPI, HTTPException, Request

# the settings and the function that loads the model
# writes every prediction to the log file (new in lab 06)
from app.logbook import log_prediction
from app.model import THRESHOLD, load_model

# the shapes of the data in and out
from app.schemas import Customer, Health, ModelInfo, Prediction

# writes messages to the terminal, named after this file
logger = logging.getLogger(__name__)


def create_app(loader=load_model, log=log_prediction):
    """Build the API. Tests pass their own loader and log, so they need no real model or log file."""

    # this runs once when the server starts, and the part after yield when it stops
    @asynccontextmanager
    async def lifespan(app):
        """Load the model once at start-up, not for every request."""
        # try to load the model
        try:
            app.state.loaded = loader()
            # say which version is in use
            logger.info("loaded %s version %s", app.state.loaded.name, app.state.loaded.version)
        # if it fails, the API still starts, and /health reports the problem
        except Exception:
            app.state.loaded = None
            # write the full error to the terminal
            logger.exception("could not load the model")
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
        # the decision, made with the exact chance
        send_offer = probability >= THRESHOLD
        # write the customer and the answer to the log; if that fails, warn but still answer
        try:
            log(customer.model_dump(), probability, send_offer, loaded.version)
        except Exception:
            logger.exception("could not log the prediction")
        # the answer, with the model version so every prediction can be traced
        return Prediction(
            customerID=customer.customerID,
            churn_probability=round(probability, 4),
            send_offer=send_offer,
            threshold=THRESHOLD,
            model=model_info(loaded),
        )

    # give back the finished app
    return app


# the app that uvicorn runs
app = create_app()
