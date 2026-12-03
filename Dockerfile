FROM python:3.12-slim

WORKDIR /app

# Install the pinned dependencies first (better layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the project (notebook, app, data)
COPY . .

# Streamlit app on port 8501
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
