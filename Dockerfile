FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pyproject.toml .
COPY src/ src/
RUN pip install --no-deps -e .

# Download the data and train the models at build time so the image runs offline.
RUN python -m promo_uplift.train

COPY app/ app/
COPY api/ api/

EXPOSE 8501 8000

# Default: the Streamlit planner. For the API:
#   docker run -p 8000:8000 <image> uvicorn api.main:app --host 0.0.0.0 --port 8000
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
