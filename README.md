# AI-Powered Cafe Customer Satisfaction Analysis MVP

This is a complete MVP prototype for estimating cafe customer satisfaction from live CCTV, webcam, or uploaded video. It uses YOLOv8 for person detection and ByteTrack tracking, OpenCV for face crops, DeepFace for emotion recognition, SQLite/CSV for analytics storage, Streamlit for a dashboard, and Flask for a small REST API.

Important: facial emotion is only a weak proxy for satisfaction. Food satisfaction depends on service context, wait time, order accuracy, ambience, social interactions, and many private factors that cannot be inferred reliably from a face alone.

## Project Structure

```text
cafe_satisfaction_mvp/
├── app.py
├── api.py
├── config.py
├── detector/
├── tracker/
├── emotion/
├── analytics/
├── database/
├── dashboard/
├── utils/
├── models/
├── outputs/
├── Dockerfile
└── requirements.txt
```

## Setup

Use Python 3.10 or 3.11.

```bash
cd cafe_satisfaction_mvp
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The first run downloads `yolov8n.pt` automatically through Ultralytics. DeepFace may also download emotion model weights on first use.

## Run On Webcam

```bash
python app.py --source 0
```

Press `q` to close the video window.

## Run On CCTV

```bash
python app.py --source rtsp://username:password@camera-ip:554/stream1 --async-capture
```

## Run On Uploaded Video

```bash
python app.py --source path\to\cafe_video.mp4 --save-video --heatmap
```

Outputs are written to:

```text
outputs/cafe_analytics.db
outputs/analytics_events.csv
outputs/annotated_output.mp4
outputs/heatmap.npy
```

## Dashboard

Run analytics first, then:

```bash
streamlit run dashboard/streamlit_app.py
```

The dashboard shows total customers, active customers, satisfaction percentage, live emotion distribution, alerts, recent analytics rows, trend chart, and a CSV download button.

## REST API

```bash
python api.py
```

Endpoints:

```text
GET /health
GET /analytics/latest
```

## Pipeline Flow

1. Open source from webcam, CCTV URL, or video file.
2. YOLOv8 detects people and Ultralytics ByteTrack assigns stable customer IDs.
3. The largest face is cropped inside each person bounding box using OpenCV Haar cascade.
4. DeepFace analyzes the face crop and returns the dominant emotion.
5. Emotions are mapped to MVP labels: happy, neutral, angry, sad, frustrated, surprised.
6. Satisfaction score is updated per customer:
   - Happy/Surprised: `+1`
   - Neutral: `0`
   - Sad: `-1`
   - Angry/Frustrated: `-2`
7. Active customer scores are averaged and mapped to a 0-100 satisfaction percentage.
8. Analytics snapshots are saved every second to SQLite and CSV.
9. Alerts are generated for negative mood clusters, overcrowding, and long wait-zone occupancy.

## Module Guide

- `detector/person_detector.py`: YOLOv8 person detection with ByteTrack IDs.
- `detector/face_detector.py`: OpenCV face detection on each tracked person crop.
- `emotion/deepface_emotion.py`: DeepFace emotion analysis and label normalization.
- `analytics/satisfaction.py`: emotion-to-score logic and percent conversion.
- `analytics/metrics.py`: customer state, duplicate avoidance, active counts, dwell time, trends.
- `analytics/heatmap.py`: customer center-point heatmap accumulation and overlay.
- `database/sqlite_store.py`: SQLite tables and CSV export.
- `utils/visualization.py`: bounding boxes, IDs, emotion labels, FPS, HUD, alerts.
- `utils/zones.py`: wait-zone utilities.
- `utils/async_video.py`: threaded capture for live streams.
- `dashboard/streamlit_app.py`: Streamlit analytics dashboard.
- `api.py`: REST endpoint for latest analytics.

## Performance Notes

CPU mode works, but DeepFace is the primary bottleneck. The MVP handles this by:

- Running YOLOv8 nano by default.
- Skipping frames with `CONFIG.frame_skip`.
- Reusing the last emotion for a track between DeepFace calls.
- Running DeepFace only every `CONFIG.emotion_interval_frames`.
- Supporting `--device cuda` for YOLO acceleration.
- Supporting `--async-capture` for live camera streams.

For more FPS, increase `frame_skip`, increase `emotion_interval_frames`, use a smaller input resolution, or run on GPU.

## Limitations

- Facial emotion alone cannot perfectly determine food or service satisfaction.
- Crowded cafes cause occlusion, missed faces, ID switches, and duplicate IDs.
- Masks, hats, low camera angles, motion blur, and bad lighting reduce accuracy.
- Emotion models can be biased across demographics and camera conditions.
- CCTV may not capture frontal faces, so many customers may fall back to neutral.
- Wait-zone monitoring uses a configurable rectangular zone, not a semantic queue detector.
- Privacy compliance is essential. Prefer edge processing, clear signage, retention limits, access controls, and anonymized aggregate analytics.

## Accuracy Improvements

- Replace Haar faces with RetinaFace, YOLO-face, or MediaPipe face detection.
- Fine-tune emotion recognition on cafe-like camera footage with consented data.
- Fuse non-face signals: dwell time, queue time, service wait time, return visits, staff interaction events, POS feedback, and survey data.
- Add camera calibration and zone polygons for tables, counter, entrance, and queue.
- Use ReID tracking for better identity continuity across occlusions.
- Smooth emotion predictions over time per customer instead of using raw frame labels.

## Production Deployment Strategy

- Run inference on an edge GPU box near cameras to avoid streaming raw video to cloud.
- Store aggregate analytics, not raw faces, unless there is explicit legal approval.
- Put the Flask API behind Nginx with TLS and authentication.
- Use systemd or Docker Compose for process supervision.
- Export metrics to Prometheus/Grafana for uptime, FPS, and alert monitoring.
- Use separate worker processes for video ingestion, inference, analytics, and dashboard.
- On AWS, deploy the dashboard/API on ECS or EC2, store aggregates in RDS/PostgreSQL, and use S3 only for approved retention-limited artifacts.

## Docker

```bash
docker build -t cafe-satisfaction-mvp .
docker run --rm -p 8501:8501 -p 8000:8000 cafe-satisfaction-mvp
```

For webcam access in Docker, extra host-specific camera flags are required.
