import argparse

from padel_vision.pipeline import PadelVisionPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Padel Vision AI pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="Run match analysis")
    run_parser.add_argument("--video", required=True, help="Path to input video")
    run_parser.add_argument("--output", required=True, help="Path to output JSON")

    args = parser.parse_args()

    if args.command == "run":
        pipeline = PadelVisionPipeline()
        result = pipeline.run(args.video, args.output)
        print(
            f"Analysis complete. events={result['summary']['total_events']} "
            f"output={args.output}"
        )


if __name__ == "__main__":
    main()
