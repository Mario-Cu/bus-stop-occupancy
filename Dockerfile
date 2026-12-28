# Tracking, counting and evaluation from the cached detections. CPU only, no PyTorch.
#   docker build -t busstop .
#   docker run --rm busstop evaluate --against config/coursework.toml
FROM python:3.12-slim

RUN useradd --create-home app
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY config ./config
COPY data ./data
USER app

ENTRYPOINT ["busstop"]
CMD ["evaluate", "--against", "config/coursework.toml"]
