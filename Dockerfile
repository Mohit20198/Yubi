FROM python:3.9.20-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip==24.2 && \
    pip install --no-cache-dir -r /app/requirements.txt

COPY . /app

CMD ["make", "run"]
