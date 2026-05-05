import argparse

from padel_vision.config import PipelineConfig
from padel_vision.pipeline import PadelVisionPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Padel Vision AI pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="Run match analysis")
    run_parser.add_argument("--video", required=True, help="Path to input video")
    run_parser.add_argument("--output", required=True, help="Path to output JSON")
    run_parser.add_argument("--yolo-model", default="yolov8n.pt", help="YOLOv8 model path")
    run_parser.add_argument("--yolo-device", default="cpu", help="YOLO device, e.g. cpu/cuda:0")
    run_parser.add_argument(
        "--real-yolo",
        action="store_true",
        help="Use real YOLO inference (requires ultralytics + model weights)",
    )

    args = parser.parse_args()

    if args.command == "run":
        cfg = PipelineConfig(
            yolo_model_path=args.yolo_model,
            yolo_device=args.yolo_device,
            use_synthetic_detections=not args.real_yolo,
        )
        pipeline = PadelVisionPipeline(cfg)
        result = pipeline.run(args.video, args.output)
        print(
            f"Analysis complete. events={result['summary']['total_events']} "
            f"yolo_loaded={result['summary']['yolo_model_loaded']} output={args.output}"
        )


if __name__ == "__main__":
    main()
