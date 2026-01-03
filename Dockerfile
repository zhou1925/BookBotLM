# ===== Base Image =====
FROM python:3.11-slim

# Prevent Python from creating .pyc files and buffering stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# ===== Install OS dependencies =====
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# ===== Set working directory =====
WORKDIR /app

# ===== Copy & install Python dependencies =====
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ===== Copy project files =====
COPY . .

# ===== Expose FastAPI port =====
EXPOSE 8000

# ===== Command to run FastAPI =====
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
