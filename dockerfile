# Use a lightweight Python base image
FROM python:3.11-slim-buster

# Set the working directory in the container
WORKDIR /app

# Install Python dependencies
# Copy requirements.txt first to leverage Docker cache
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of your application code to the container
COPY . .

# Ensure environment variable for Gemini API Key is expected (will be set in Cloud Run)
# This line tells Docker that the container will listen on this port.
ENV PORT 8080
EXPOSE 8080

# Command to run the application using Uvicorn
# 0.0.0.0 makes the app accessible from outside the container
# api:app refers to the 'app' object in api.py
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8080"]