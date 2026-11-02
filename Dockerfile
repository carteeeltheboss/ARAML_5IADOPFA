# ==============================================================================
# Personal Assistant MARL — Application Container
# Debian-slim base with Tesseract OCR pre-installed
# ==============================================================================

FROM python:3.11-slim-bookworm

# --- System dependencies: Tesseract OCR, build tools, curl ---
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-fra \
    tesseract-ocr-ara \
    libgl1 \
    libglib2.0-0 \
    curl \
    build-essential \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# --- Python dependencies (cached layer) ---
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# --- Application code ---
COPY . .

# --- Create the authorized docs folder for the Watchdog RAG pipeline ---
RUN mkdir -p /app/data/authorized_docs

EXPOSE 8501

CMD ["streamlit", "run", "app/main.py", "--server.port=8501", "--server.address=0.0.0.0"]
