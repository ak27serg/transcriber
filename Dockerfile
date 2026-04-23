FROM python:3.12-slim AS builder

RUN apt-get update && apt-get install -y \
    git cmake build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
RUN git clone --depth 1 https://github.com/ggerganov/whisper.cpp .
RUN cmake -B build \
    -DWHISPER_BUILD_TESTS=OFF \
    -DBUILD_SHARED_LIBS=OFF
RUN cmake --build build --target whisper-cli -j$(nproc)

FROM python:3.12-slim

RUN apt-get update && apt-get install -y \
    ffmpeg curl libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /build/build/bin/whisper-cli /usr/local/bin/whisper-cli

RUN mkdir -p /app/models && \
    curl -L -o /app/models/ggml-base.en.bin \
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin"

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/

ENV MODELS_DIR=/app/models

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
