# Makefile for the development container (JupyterLab, to open and run eda.ipynb).
# Run the commands from the project root, for example: make dev
# Docker Desktop must be running.

IMAGE_NAME = egt309_dev

.PHONY: help dev build-dev run-dev

help:
	@echo make full-dev        - build the development image and start JupyterLab
	@echo make build-dev  - only build the development image
	@echo make run-dev    - only start JupyterLab, the image must already be built

# Build the image, then start JupyterLab in it
full-dev: build-dev run-dev

build-dev:
	docker build -f build/dev.Dockerfile -t $(IMAGE_NAME) .

# The project folder is mounted at /app, so eda.ipynb opens in the browser
# and the changes and outputs you save are written to your project folder.
# Open the http://127.0.0.1:8888 link with the token that is printed below. Press Ctrl+C to stop.
run-dev:
	docker run --rm -p 8888:8888 -v "$(CURDIR):/app" $(IMAGE_NAME)
