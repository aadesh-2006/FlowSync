"""Demonstration and benchmark script for the FlowSync YOLO Perception Pipeline.

Runs real YOLO inference and ByteTrack object tracking on local image or video inputs,
measuring actual CPU inference latency, effective FPS, identity persistence, and
confidence metrics.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
from backend.perception.pipeline import TrafficPerceptionPipeline
from backend.perception.sampler import FrameSampler


def _ensure_sample_asset(video_path: Path) -> Path:
    """Ensure a real sample video exists for demonstration."""
    video_path.parent.mkdir(parents=True, exist_ok=True)
    if video_path.exists():
        return video_path

    # Check for sample image to generate panning video
    sample_img_path = video_path.parent / "sample_bus.jpg"
    if not sample_img_path.exists():
        import urllib.request

        print("Downloading reference traffic sample image...")
        urllib.request.urlretrieve("https://ultralytics.com/images/bus.jpg", str(sample_img_path))

    base_img = cv2.imread(str(sample_img_path))
    if base_img is None:
        raise RuntimeError("Failed to load sample image.")

    target_w, target_h = 640, 480
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(video_path), fourcc, 15.0, (target_w, target_h))

    # Generate 25 frames with continuous motion to test ByteTrack identity persistence
    for i in range(25):
        offset_x = int(i * 4)
        crop = base_img[100 : 100 + target_h, offset_x : offset_x + target_w]
        if crop.shape[0] != target_h or crop.shape[1] != target_w:
            crop = cv2.resize(crop, (target_w, target_h))
        out.write(crop)

    out.release()
    print(f"Generated sample video asset: {video_path} (25 frames)")
    return video_path


def run_perception_demo(
    source_path: Path,
    target_fps: float = 5.0,
    conf_threshold: float = 0.25,
    max_frames: int | None = None,
) -> None:
    """Execute perception pipeline and output structured traffic telemetry."""
    print("=" * 75)
    print(" FlowSync - Real YOLO Vehicle Perception Pipeline (Milestone 3)")
    print("=" * 75)
    print(f"Input source:       {source_path}")
    print(f"Model architecture: YOLOv8n (Pretrained COCO, Lightweight CPU)")
    print(f"Target sample FPS:  {target_fps} FPS")
    print(f"Confidence cutoff:  {conf_threshold}")
    print("-" * 75)

    sampler = FrameSampler(source_fps=15.0, target_fps=target_fps)
    pipeline = TrafficPerceptionPipeline(
        model_name="yolov8n.pt",
        confidence_threshold=conf_threshold,
        sampler=sampler,
    )

    print("\n[Processing Stream...]")
    observations = []
    latencies = []

    # Check if input is a single image or video
    suffix = source_path.suffix.lower()
    if suffix in {".jpg", ".jpeg", ".png", ".bmp"}:
        obs = pipeline.process_image(source_path)
        observations.append(obs)
        latencies.append(obs.quality_metrics.inference_time_ms)
        print(f"\nImage processed:")
        print(f"  Total vehicles detected: {obs.total_vehicles}")
        print(f"  Category counts:         {obs.vehicle_counts}")
        for det in obs.detections:
            print(
                f"    - {det.class_name.upper()}: conf={det.confidence:.2f}, "
                f"bbox=[{det.bbox.x1:.1f}, {det.bbox.y1:.1f}, {det.bbox.x2:.1f}, {det.bbox.y2:.1f}], "
                f"plate_status='{det.plate.status if det.plate else 'none'}'"
            )
    else:
        for obs in pipeline.process_video(source_path, max_frames=max_frames):
            observations.append(obs)
            latencies.append(obs.quality_metrics.inference_time_ms)

            tracks_str = ", ".join(
                f"{d.class_name}(ID:{d.track_id}, conf:{d.confidence:.2f})"
                for d in obs.detections
            ) or "None"

            print(
                f"  Frame {obs.frame_id:02d} | "
                f"Vehicles: {obs.total_vehicles} {obs.vehicle_counts} | "
                f"Tracked: [{tracks_str}] | "
                f"Latency: {obs.quality_metrics.inference_time_ms:5.1f} ms"
            )

    if not observations:
        print("No observations produced.")
        return

    # Aggregate performance benchmark
    warm_latencies = latencies[1:] if len(latencies) > 1 else latencies
    avg_latency = sum(warm_latencies) / len(warm_latencies)
    measured_fps = round(1000.0 / avg_latency, 1) if avg_latency > 0 else 0.0
    last_obs = observations[-1]

    print("\n" + "=" * 75)
    print(" PERCEPTION PERFORMANCE & TELEMETRY SUMMARY")
    print("=" * 75)
    print(f"  Total Input Frames:               {last_obs.quality_metrics.input_frame_count}")
    print(f"  Sampled & Processed Frames:       {last_obs.quality_metrics.processed_frame_count}")
    print(f"  Sampling Ratio:                   1 out of every {sampler.sample_interval} frames")
    print(f"  Cumulative Unique Vehicles:       {last_obs.unique_tracked_count}")
    print(f"  Warm Average Inference Latency:   {avg_latency:.1f} ms/frame")
    print(f"  Actual CPU Processing Throughput: {measured_fps} FPS (Intel CPU without GPU)")
    print(f"  Confidence Statistics:            min={last_obs.quality_metrics.min_confidence:.2f}, "
          f"mean={last_obs.quality_metrics.mean_confidence:.2f}, "
          f"max={last_obs.quality_metrics.max_confidence:.2f}")
    print(f"  Plate Recognition Interface:      Integrated (Stub active, no synthetic numbers)")
    print("=" * 75)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FlowSync Real YOLO Perception Demo")
    parser.add_argument("--source", type=str, default=None, help="Path to input video or image")
    parser.add_argument("--fps", type=float, default=5.0, help="Target sampling FPS (default 5.0)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default 0.25)")
    parser.add_argument("--max-frames", type=int, default=None, help="Max source frames to process")
    args = parser.parse_args()

    default_video = PROJECT_ROOT / "data" / "videos" / "sample_traffic.mp4"
    if args.source:
        src = Path(args.source)
    else:
        src = _ensure_sample_asset(default_video)

    run_perception_demo(
        source_path=src,
        target_fps=args.fps,
        conf_threshold=args.conf,
        max_frames=args.max_frames,
    )
