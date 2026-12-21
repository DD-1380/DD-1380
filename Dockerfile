FROM python:3.12-slim


ARG EXTRAS=""

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir ".${EXTRAS:+[$EXTRAS]}"

COPY api/tccc_queue ./api/tccc_queue
COPY forms ./forms

ENV PYTHONPATH=/app/api \
    PYTHONUNBUFFERED=1
RUN useradd --system --no-create-home app
USER app

EXPOSE 8443
ENTRYPOINT ["python", "-m", "tccc_queue", "--form", "/app/forms/dd1380.json"]

CMD ["--insecure"]
