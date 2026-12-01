FROM ros:humble-ros-core-jammy

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3-venv ros-humble-cv-bridge \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/nn-bot
COPY requirements.txt ./
RUN python3 -m venv --system-site-packages /opt/nn-bot-venv \
    && /opt/nn-bot-venv/bin/python -m pip install --no-cache-dir -r requirements.txt

ENV PATH="/opt/nn-bot-venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    ROS_LOCALHOST_ONLY=1

COPY ab/__init__.py ./ab/
COPY ab/bot ./ab/bot/

STOPSIGNAL SIGINT
CMD ["python", "-m", "ab.bot.demo", "--model", "/models/AirNet.onnx", "--results-dir", "/results"]
