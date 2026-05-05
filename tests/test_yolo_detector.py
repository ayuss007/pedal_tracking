from padel_vision.modules.yolo_detector import YoloDetector


def test_synthetic_yolo_detector_returns_person_and_racket() -> None:
    detector = YoloDetector(use_synthetic=True)
    detections = detector.infer(frame_bgr=None, frame_idx=5)

    names = {d.class_name for d in detections}
    assert "person" in names
    assert "tennis racket" in names
