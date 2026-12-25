FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 ANONYMIZED_TELEMETRY=False
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home relay && mkdir /data && chown relay /data
COPY app app
COPY tests tests
COPY fixtures fixtures
COPY scripts scripts
COPY evaluate.py learn.py transfer.py ./
COPY results/router.json results/mixed.json results/full-bank.json.gz results/joint.npy ./results/
USER relay
CMD ["uvicorn","app.api:app","--host","0.0.0.0","--port","8080"]
