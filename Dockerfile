FROM ros:humble-ros-core-jammy AS demo-base

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3-venv ros-humble-cv-bridge \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/nn-bot
COPY requirements.txt ./
RUN python3 -m venv --system-site-packages /opt/nn-bot-venv

ENV PATH="/opt/nn-bot-venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    ROS_LOCALHOST_ONLY=1

STOPSIGNAL SIGINT

FROM demo-base AS cuda
COPY requirements-gpu.txt ./
RUN sed '/^onnxruntime>=/d' requirements.txt > requirements-cuda.txt \
    && python -m pip install --no-cache-dir -r requirements-cuda.txt -r requirements-gpu.txt

COPY ab/__init__.py ./ab/
COPY ab/bot ./ab/bot/
CMD ["python", "-m", "ab.bot.demo", "--model", "/models/AirNet.onnx", "--results-dir", "/results", "--onnx-provider", "cuda"]

FROM demo-base AS cpu
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY ab/__init__.py ./ab/
COPY ab/bot ./ab/bot/
CMD ["python", "-m", "ab.bot.demo", "--model", "/models/AirNet.onnx", "--results-dir", "/results"]
