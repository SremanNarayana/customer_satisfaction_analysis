import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2

from analytics.heatmap import HeatmapGenerator
from analytics.metrics import AnalyticsManager
from analytics.satisfaction import SatisfactionScorer
from config import CONFIG
from database.sqlite_store import AnalyticsStore
from detector.face_detector import FaceDetector
from detector.person_detector import PersonDetector
from emotion.deepface_emotion import EmotionRecognizer, face_matches_person
from utils.async_video import AsyncVideoCapture
from utils.video_source import open_video_source
from utils.visualization import draw_hud, draw_track
from utils.zones import bbox_center_inside_zone, normalized_zone_to_pixels


def build_alerts(analytics: AnalyticsManager, snapshot: dict, now: datetime) -> list[str]:
    alerts = []
    negative_count = analytics.active_negative_count()
    if negative_count >= CONFIG.angry_frustrated_count_threshold:
        alerts.append(f"{negative_count} angry/frustrated customers")
    if analytics.active_negative_ratio() >= CONFIG.negative_customer_ratio_threshold and snapshot["active_customers"] >= 3:
        alerts.append("High negative mood ratio")
    if snapshot["active_customers"] >= CONFIG.overcrowding_threshold:
        alerts.append("Overcrowding risk")
    waiting_ids = analytics.wait_zone_long_occupancy(now, CONFIG.long_wait_seconds)
    if waiting_ids:
        alerts.append(f"Long wait-zone occupancy: IDs {waiting_ids[:5]}")
    return alerts


def parse_args():
    parser = argparse.ArgumentParser(description="AI Cafe Customer Satisfaction Analysis MVP")
    parser.add_argument("--source", default="0", help="Webcam index, CCTV RTSP/HTTP URL, or video file path.")
    parser.add_argument("--device", default=CONFIG.device, help="cpu, cuda, cuda:0, or mps if supported.")
    parser.add_argument("--model", default=CONFIG.yolo_model, help="YOLOv8 model path/name, e.g. yolov8n.pt.")
    parser.add_argument("--no-display", action="store_true", help="Run headless without OpenCV window.")
    parser.add_argument("--windowed", action="store_true", help="Show video in a normal window instead of fullscreen.")
    parser.add_argument("--save-video", action="store_true", help="Save annotated video to outputs/annotated_output.mp4.")
    parser.add_argument("--heatmap", action="store_true", help="Overlay and save heatmap data.")
    parser.add_argument("--async-capture", action="store_true", help="Use threaded capture for live streams.")
    parser.add_argument("--frame-skip", type=int, default=CONFIG.frame_skip, help="Run YOLO every N frames.")
    parser.add_argument(
        "--emotion-interval",
        type=int,
        default=CONFIG.emotion_interval_frames,
        help="Run DeepFace every N frames. Higher is faster and less jumpy.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    CONFIG.output_dir.mkdir(parents=True, exist_ok=True)

    detector = PersonDetector(args.model, device=args.device, tracker_config=CONFIG.tracker_config)
    face_detector = FaceDetector()
    emotion_recognizer = EmotionRecognizer(
        detector_backend=CONFIG.emotion_backend,
        min_face_confidence=CONFIG.min_face_confidence,
        resize_width=CONFIG.emotion_resize_width,
    )
    scorer = SatisfactionScorer(CONFIG.satisfaction_weights)
    analytics = AnalyticsManager(scorer, CONFIG.max_track_lost_seconds)
    store = AnalyticsStore(CONFIG.sqlite_path, CONFIG.csv_path)

    cap = open_video_source(args.source, CONFIG.camera_width, CONFIG.camera_height)
    capture = AsyncVideoCapture(cap).start() if args.async_capture else cap

    ok, frame = capture.read()
    if not ok or frame is None:
        raise RuntimeError("Could not read the first frame.")

    height, width = frame.shape[:2]
    wait_zone = normalized_zone_to_pixels(CONFIG.wait_zone, width, height)
    heatmap = HeatmapGenerator((height, width))
    writer = None
    if args.save_video:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        out_path = str(CONFIG.output_dir / "annotated_output.mp4")
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    last_emotions: dict[int, tuple[str, float]] = {}
    last_tracks: dict[int, dict] = {}
    last_customer_save_frame: dict[int, int] = {}
    frame_idx = 0
    last_snapshot_save = 0.0
    fps = 0.0
    prev_time = time.perf_counter()

    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break

            frame_idx += 1
            now = datetime.now()
            tracks = list(last_tracks.values())

            should_process = frame_idx % max(1, args.frame_skip) == 0
            if should_process:
                tracks = detector.track(frame, conf=CONFIG.confidence_threshold, iou=CONFIG.iou_threshold)
                last_tracks = {track["track_id"]: track for track in tracks}
                frame_emotions = []
                if frame_idx % max(1, args.emotion_interval) == 0:
                    frame_emotions = emotion_recognizer.analyze_frame(frame)

                for track in tracks:
                    track_id = track["track_id"]
                    emotion, confidence = last_emotions.get(track_id, ("neutral", 0.0))

                    matched_face = next(
                        (
                            face
                            for face in frame_emotions
                            if face_matches_person(face["face_box"], track["bbox"])
                        ),
                        None,
                    )
                    if matched_face is not None:
                        emotion = str(matched_face["emotion"])
                        confidence = float(matched_face["confidence"])
                        last_emotions[track_id] = (emotion, confidence)
                    elif track_id not in last_emotions:
                        face = face_detector.crop_face_from_person(frame, track["bbox"])
                        if face is not None:
                            emotion_result = emotion_recognizer.analyze_face_crop(face)
                            emotion = str(emotion_result["emotion"])
                            confidence = float(emotion_result["confidence"])
                            last_emotions[track_id] = (emotion, confidence)

                    analytics.update_track(track_id, track["bbox"], emotion, confidence, now)
                    analytics.update_wait_zone(track_id, bbox_center_inside_zone(track["bbox"], wait_zone), now)
                    heatmap.update(track["bbox"])

                    customer_state = analytics.customers.get(track_id)
                    if customer_state and frame_idx - last_customer_save_frame.get(track_id, -9999) >= 30:
                        store.save_customer_event(
                            now.isoformat(timespec="seconds"),
                            track_id,
                            emotion,
                            confidence,
                            customer_state.average_score,
                            customer_state.dwell_seconds,
                        )
                        last_customer_save_frame[track_id] = frame_idx

            analytics.prune_inactive(now)
            snapshot = analytics.snapshot(now)
            alerts = build_alerts(analytics, snapshot, now)

            current_time = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(current_time - prev_time, 1e-6)) if fps else 1.0 / max(current_time - prev_time, 1e-6)
            prev_time = current_time

            if args.heatmap:
                frame = heatmap.overlay(frame)

            for track in tracks:
                state = analytics.customers.get(track["track_id"])
                if state:
                    draw_track(frame, track, state.emotion, state.emotion_confidence, state.average_score)

            draw_hud(frame, fps, snapshot, alerts, wait_zone)

            if time.time() - last_snapshot_save >= 1.0:
                store.save_snapshot(snapshot, alerts)
                last_snapshot_save = time.time()

            if writer:
                writer.write(frame)

            if not args.no_display:
                window_name = "Cafe Customer Satisfaction MVP"
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                if not args.windowed:
                    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                cv2.imshow(window_name, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        if args.heatmap:
            heatmap.save(CONFIG.heatmap_path)
        if writer:
            writer.release()
        capture.release()
        store.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
