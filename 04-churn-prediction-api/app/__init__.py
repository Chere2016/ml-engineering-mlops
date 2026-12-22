"""A web API that predicts which customers will leave.

This file makes the folder "app" a Python package. That is why other code can write
"from app.model import load_champion", and uvicorn can find "app.main:app".
It needs no code inside.

The three files in this folder:
    model.py     finds and loads the champion model from lab 03 (the kitchen door)
    schemas.py   the order form and the answer form, checked by Pydantic
    main.py      the API itself: /health and /predict (the waiter)
"""
