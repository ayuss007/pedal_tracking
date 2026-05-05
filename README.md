# Padel Vision AI

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![CI](https://img.shields.io/badge/CI-GitHub%20Actions-informational)
A portfolio-ready **computer vision + sports analytics** project for automated padel match understanding.

## What this project does

Padel Vision AI processes match video and produces structured events and analytics:

- **Ball tracking** (TrackNet-style interface)
- **Player pose estimation** (RTMO-style interface)
- **Player identity consistency** (ID association over time)
- **Hit and bounce detection**
- **Handedness estimation**
- **Shot labeling** (forehand/backhand/volley/smash placeholder taxonomy)

> This repository is built as a clean, extensible baseline for GitHub and CV/resume showcase. It includes architecture, interfaces, data contracts, and a runnable demo CLI.

## Why this is resume-friendly

- Demonstrates end-to-end CV system design (data flow, tracking, event detection, analytics)
- Clear modular architecture for production-like ML engineering
- Reproducible outputs (JSON) suitable for dashboards and downstream analysis
- Ready for extension with real models and training code

## Repository structure

```
.
├── README.md
├── pyproject.toml
└── src/padel_vision
    ├── __init__.py
    ├── cli.py
    ├── config.py
    ├── types.py
    ├── pipeline.py
    └── modules
        ├── __init__.py
        ├── ball_tracker.py
        ├── pose_estimator.py
        ├── player_identifier.py
        ├── hit_bounce_detector.py
        ├── handedness.py
        └── shot_detector.py
```

## Quickstart

### 1) Create environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

### 2) Run demo pipeline

```bash
padel-vision run --video sample_match.mp4 --output outputs/match_analysis.json
```

If `sample_match.mp4` is not present, the pipeline still runs in synthetic mode to generate a demonstrative output.

## Output schema

The pipeline writes a JSON payload containing:

- match metadata
- frame-level ball and player states
- event list (hit, bounce, shot)
- summary analytics (shot counts, handedness, rallies)

## Suggested next steps

1. Connect real detectors (YOLOv8 racket/person, TrackNetV3 ball model, RTMO pose model)
2. Add temporal smoothing and confidence calibration
3. Train hit/bounce event classifier on labeled clips
4. Build a Streamlit dashboard for match insights
5. Add benchmark scripts and evaluation metrics (MOTA, event F1, tracking precision)

## CV/Resume bullet suggestions

- Built a modular computer vision pipeline for padel analytics, integrating ball tracking, pose estimation, and event detection.
- Designed player identity and handedness inference modules to improve shot labeling and tactical insights.
- Developed exportable JSON analytics for rally-level and player-level performance reporting.
- Engineered a production-style Python package and CLI for reproducible match processing workflows.

## Acknowledgment template

If collaborating, add your teammate acknowledgment in the project description and README:

> Built in collaboration with **<Teammate Name>**.

---

If you want, I can next add:
- real YOLO inference integration,
- a Streamlit visual dashboard,
- and a polished one-page project report for job applications.


## Development checks

```bash
PYTHONPATH=src pytest -q
PYTHONPATH=src python -m padel_vision.cli run --video sample.mp4 --output outputs/match_analysis.json
```


## Publish to GitHub (recommended)

1. Create a new GitHub repository.
2. Push this branch:

```bash
git remote add origin <your-repo-url>
git push -u origin work
```

3. Open a Pull Request from `work` to `main`.
4. Confirm CI passes in **Actions**.
5. Merge and add this project link to your resume.

## Day 1–2 Integration: YOLOv8 player + racket detection

Implemented a YOLOv8 detection module with two modes:

- **Synthetic mode (default):** deterministic person/racket detections for reproducible local runs
- **Real mode:** uses Ultralytics YOLO when available (`--real-yolo`)

Run examples:

```bash
PYTHONPATH=src python -m padel_vision.cli run --video sample.mp4 --output outputs/day1_day2.json
PYTHONPATH=src python -m padel_vision.cli run --video sample.mp4 --output outputs/day1_day2_real.json --real-yolo --yolo-model yolov8n.pt
```

The output `summary` now includes `yolo_model_loaded` and `yolo_load_error`.
