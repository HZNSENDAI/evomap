FROM python:3.11-slim

WORKDIR /app

# System deps for PyMuPDF + spaCy
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast dependency resolution
RUN pip install uv

# Copy dependency spec first (cache layer)
COPY pyproject.toml .
RUN uv pip install --system -e ".[mcp]"

# Download spaCy model
RUN python -m spacy download en_core_web_sm

# Copy source
COPY . .

EXPOSE 8080

CMD ["uvicorn", "evomap.api.main:app", "--host", "0.0.0.0", "--port", "8080"]
