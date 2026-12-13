# Arabic subtitle draft pipeline: web UI on port 7860.
#   docker build -t subpipe .
#   docker run --rm -p 7860:7860 --env-file .env -v subpipe-models:/home/app/.cache subpipe
# Build with --build-arg WITH_ALIGN=1 to add WhisperX alignment (pulls PyTorch, several GB).
FROM python:3.11-slim

ARG WITH_ALIGN=0
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    GRADIO_ANALYTICS_ENABLED=False

# ffmpeg for audio and the burned-in preview; Noto fonts so Arabic renders
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg fonts-noto-core \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home app
WORKDIR /home/app/src
COPY pyproject.toml README.md ./
COPY src ./src
RUN EXTRAS="all,ui,eval" \
    && if [ "$WITH_ALIGN" = "1" ]; then EXTRAS="$EXTRAS,align"; fi \
    && pip install ".[$EXTRAS]"

COPY glossary.example.csv ./
USER app
# Whisper and alignment models are downloaded here on first use; mount a volume to keep them
VOLUME ["/home/app/.cache"]
EXPOSE 7860
CMD ["subpipe", "ui", "--host", "0.0.0.0", "--port", "7860"]
