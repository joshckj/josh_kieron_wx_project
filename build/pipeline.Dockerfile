# Pipeline (deployment) container: runs the whole pipeline with "python -m src.main".
# Build and run it from the project root with "make deploy" (see the Makefile).

# Use an official lightweight Python image (same version as the development container)
FROM python:3.11-slim

# Set environment variables:
# - PYTHONDONTWRITEBYTECODE: prevents Python from writing .pyc files
# - PYTHONUNBUFFERED: ensures log output shows up straight away in the terminal
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Set the working directory inside the container
WORKDIR /app

# Upgrade pip
RUN pip install --no-cache-dir --upgrade pip

# Layer caching: install the packages first so a code change does not reinstall them
# Only requirements.txt is used here. Jupyter and the plotting packages are in requirements-dev.txt
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy only what the pipeline needs (experiments is for make compare-models, it is not run by default)
COPY src ./src
COPY config ./config
COPY data ./data
COPY experiments ./experiments

# Run the pipeline. The trained model is saved to /app/saved_models
CMD ["python", "-m", "src.main"]
