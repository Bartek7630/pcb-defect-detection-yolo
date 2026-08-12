FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

COPY requirements.txt .
RUN uv pip install --system --no-cache torch==2.8.0 torchvision==0.23.0 --extra-index-url https://download.pytorch.org/whl/cpu
RUN uv pip install --system --no-cache -r requirements.txt

COPY app.py .

ARG WEIGHTS_URL=https://huggingface.co/spaces/Bartek7630/pcb_detection/resolve/main/best.pt
RUN curl -fL -o best.pt "$WEIGHTS_URL" \
    && test -s best.pt || (echo "ERROR: downloaded best.pt is empty or missing - check WEIGHTS_URL" && exit 1)

ENV GRADIO_SERVER_NAME=0.0.0.0
ENV GRADIO_SERVER_PORT=7860
EXPOSE 7860

CMD ["python", "app.py"]
