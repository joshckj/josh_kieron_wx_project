# Development container: runs JupyterLab so eda.ipynb can be opened and run in the browser.
# Build and run from the project root (see the README for the full commands).

# Use an official lightweight Python image
# Python 3.11 offers solid compatibility with common data science & ML packages
FROM python:3.11-slim

# Set environment variables:
# - PYTHONDONTWRITEBYTECODE: prevents Python from writing .pyc files
# - PYTHONUNBUFFERED: ensures stdout/stderr are flushed immediately for Docker logs
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Set the working directory inside the container
WORKDIR /app

# Install essential system packages (clean up apt cache afterwards to keep image small)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip
RUN pip install --no-cache-dir --upgrade pip

# Layer caching: copy requirements first so rebuilds with code changes don't reinstall dependencies
# requirements-dev.txt includes requirements.txt (the pipeline packages) plus Jupyter and the plotting packages
COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements-dev.txt

# Copy the rest of the project files
COPY . .

# AI assistant settings (default model and API key), see the comments in the file
COPY src/utils/jupyter_server_config.py /root/.jupyter/jupyter_server_config.py

# JupyterLab is served on port 8888
EXPOSE 8888

# Start JupyterLab in the project folder.
# --ip=0.0.0.0 lets the browser on your computer reach it, and --allow-root is needed because the container runs as root.
# Open the link printed in the container logs (it contains the access token).
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root", "--notebook-dir=/app"]
