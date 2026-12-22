# The recipe for the churn API image.
#
# It has three stages. A stage is one part of the recipe that starts from a base image.
#   1. builder   installs the packages into a folder .venv (has uv, which the final image doesn't need)
#   2. test      builder + test tools + tests: runs ruff and pytest (used by CI)
#   3. runtime   a clean small image with only Python, .venv, the app and the model
# Only the last stage is what you run and deploy. The others are thrown away.
#
# Build and run:
#   docker build -t churn-api .
#   docker run -p 8000:8000 churn-api

# ---------- stage 1: builder ----------
# start from the official slim Python 3.12 image (Debian Linux with Python, no extras)
FROM python:3.12-slim AS builder
# copy the uv program from its official image, at a fixed version
COPY --from=ghcr.io/astral-sh/uv:0.11.28 /uv /bin/uv
# compile .py files to bytecode now, so the server starts faster; copy files instead of linking
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
# all following commands run in /app
WORKDIR /app
# copy only the package lists first: Docker reuses this layer until they change
COPY pyproject.toml uv.lock ./
# install the runtime packages exactly as locked, without the dev and export groups,
# then delete the test folders that pandas, SciPy and others ship (about 100 MB the API never uses)
RUN uv sync --locked --no-dev --no-install-project \
    && find .venv -type d -name tests -prune -exec rm -rf {} +

# ---------- stage 2: test ----------
# start from everything the builder made
FROM builder AS test
# add the dev group (pytest, ruff, httpx2) on top
RUN uv sync --locked --no-install-project
# the code, the tests and the example customer
COPY app ./app
COPY tests ./tests
COPY examples ./examples
# when this image runs: check the code style, then run the tests
CMD ["sh", "-c", "uv run --no-sync ruff check . && uv run --no-sync pytest -q"]

# ---------- stage 3: runtime ----------
# a fresh slim Python image: nothing from the builder comes along unless we copy it
FROM python:3.12-slim AS runtime
# create a normal user "app" with no password; the server should not run as root (the admin user)
RUN useradd --create-home --uid 1000 app
# all following commands run in /app
WORKDIR /app
# take only the installed packages from the builder, owned by the app user
COPY --from=builder --chown=app:app /app/.venv /app/.venv
# the API code and the exported champion model
COPY --chown=app:app app ./app
COPY --chown=app:app model ./model
# use the packages in .venv; print logs at once; the port can be changed when the image runs
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 PORT=8000
# from here on, run as the normal user
USER app
# tells readers (and tools) which port the server uses
EXPOSE 8000
# every 30 seconds Docker asks /health; three failures in a row mark the container unhealthy
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health')"]
# start the server; 0.0.0.0 means "accept requests from outside the container", not only from inside
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
