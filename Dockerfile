FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    fonts-dejavu \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /app/requirements.txt \
    && pip uninstall -y opencv-python || true \
    && pip install --no-cache-dir --force-reinstall opencv-python-headless

COPY --chown=user:user prototype/ /app/prototype/

RUN mkdir -p \
    /app/prototype/test_videos \
    /app/prototype/evidence_crops \
    /app/prototype/incident_snapshots \
    /app/prototype/memory_refs \
    /app/prototype/weights \
    /tmp/ultralytics \
    /tmp/matplotlib \
    && chown -R user:user /app /tmp/ultralytics /tmp/matplotlib

USER user

ENV HOME=/home/user \
    PYTHONUNBUFFERED=1 \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    ULTRALYTICS_CONFIG_DIR=/tmp/ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib \
    HOST=0.0.0.0 \
    PORT=7860

EXPOSE 7860

CMD ["python", "prototype/app.py"]
