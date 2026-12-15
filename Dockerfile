# Backend FastAPI cho bản triển khai (docker-compose.prod.yml). Chạy một tiến trình uvicorn:
# trạng thái nạp dữ liệu, phiên trò chuyện và job điều tra nằm trong bộ nhớ của tiến trình.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
# jupyter, ipykernel, pytest chỉ dùng khi phát triển
RUN grep -vE '^(jupyter|ipykernel|pytest)==' requirements.txt > requirements.server.txt \
    && pip install -r requirements.server.txt

COPY app app
COPY src src
COPY scripts scripts
COPY config config
COPY models models
COPY data/raw data/raw
COPY data/reference data/reference
COPY data/policies data/policies
COPY data/mcc_groups.csv data/mcc_groups.csv
RUN mkdir -p data/processed data/receipts

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
