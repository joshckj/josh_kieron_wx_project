"""JupyterLab server settings for the AI assistant (Jupyter AI).

The Dockerfile copies this file into the container. ``c`` is the settings object that
Jupyter provides when it loads the file, so it is not imported here.
"""
# JupyterLab settings for the AI assistant (Jupyter AI). The Dockerfile copies this file into the container.
import os

# Jupyter AI's own model list is out of date, so the model is set here.
c.AiExtension.default_language_model = "anthropic-chat:claude-sonnet-5-5"

# Jupyter AI needs the key in its own config. It is read from the container's environment (.env), never stored in the project.
c.AiExtension.default_api_keys = {"ANTHROPIC_API_KEY": os.environ.get("ANTHROPIC_API_KEY", "")}
