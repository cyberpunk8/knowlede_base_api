# Use an official Python runtime as a parent image
FROM python:3.10-slim

# Set the working directory in the container
WORKDIR /code

# Copy the dependencies file to the container
COPY ./requirements.txt /code/requirements.txt

# Install the dependencies
RUN pip install --no-cache-dir --upgrade --timeout=600 -r /code/requirements.txt

# Install system dependencies for Selenium/WebDriver
RUN apt-get update && apt-get install -y \
    chromium \
    chromium-driver \
    --no-install-recommends

# Copy the rest of the application code to the container
COPY ./app /code/app

# Tell Docker that the container listens on port 8000
EXPOSE 8000

# Command to run the API server when the container starts
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
