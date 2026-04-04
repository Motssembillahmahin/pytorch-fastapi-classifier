FROM python:3.13-slim

WORKDIR /app

# Install uv
RUN pip install uv --no-cache-dir

# Copy dependency manifest and install
COPY pyproject.toml .
RUN uv pip install --system -r pyproject.toml

# Copy application code
COPY app/ ./app/

# Create runtime directories
RUN mkdir -p models data

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
