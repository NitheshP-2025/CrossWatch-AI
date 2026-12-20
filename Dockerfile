FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-dev.txt
# Real video: docker build --build-arg YOLO=1 .
ARG YOLO=0
COPY requirements-yolo.txt ./
RUN if [ "$YOLO" = "1" ]; then pip install --no-cache-dir -r requirements-yolo.txt; fi
COPY . .
EXPOSE 8000
# Default: replay the simulated clip into the marshal page (open http://<host>:8000/ and /dash)
CMD ["python", "-m", "src.cli", "serve", "--replay", "data/sample_clip.tracks.json", "--loop"]
