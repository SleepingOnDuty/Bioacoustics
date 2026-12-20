# bird_detection.py
# Wrapper for the pretrained BirdNET model using birdnetlib.
# Kept separate from our custom scikit-learn soundscape models.

import json
from pathlib import Path

import pandas as pd

DETECTION_COLUMNS = [
    "common_name",
    "scientific_name",
    "start_sec",
    "end_sec",
    "confidence",
    "label",
]


def is_birdnet_available():
    # Quick check so the app doesn't crash if TensorFlow/birdnetlib isn't installed yet
    try:
        import birdnetlib  # noqa: F401
        from birdnetlib.analyzer import Analyzer  # noqa: F401
        return True, "birdnetlib is installed and ready."
    except Exception as err:
        return False, f"birdnetlib unavailable: {err}"


def detect_birds(audio_path, min_conf=0.25, lat=None, lon=None, date=None, week_48=None):
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")
    if not (0.0 <= min_conf <= 1.0):
        raise ValueError("min_conf should be between 0.0 and 1.0.")

    ok, msg = is_birdnet_available()
    if not ok:
        raise RuntimeError(
            f"BirdNET isn't available right now ({msg}). "
            "Install birdnetlib and tensorflow CPU on Python 3.10/3.11."
        )

    from birdnetlib import Recording
    from birdnetlib.analyzer import Analyzer

    analyzer = Analyzer()
    kwargs = {"min_conf": float(min_conf)}
    if lat is not None and lon is not None:
        kwargs["lat"] = float(lat)
        kwargs["lon"] = float(lon)
    if date is not None:
        kwargs["date"] = date
    elif week_48 is not None:
        kwargs["week_48"] = int(week_48)

    recording = Recording(analyzer, str(path), **kwargs)
    recording.analyze()

    rows = []
    for det in recording.detections or []:
        rows.append({
            "common_name": det.get("common_name", "Unknown"),
            "scientific_name": det.get("scientific_name", ""),
            "start_sec": round(float(det.get("start_time", 0.0)), 2),
            "end_sec": round(float(det.get("end_time", 0.0)), 2),
            "confidence": round(float(det.get("confidence", 0.0)), 4),
            "label": det.get("label", ""),
        })

    if not rows:
        return pd.DataFrame(columns=DETECTION_COLUMNS)

    df = pd.DataFrame(rows, columns=DETECTION_COLUMNS)
    return df.sort_values(by=["start_sec", "confidence"], ascending=[True, False]).reset_index(drop=True)


def export_detections_csv(df, output_path=None):
    csv_text = df.to_csv(index=False)
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(csv_text, encoding="utf-8")
    return csv_text


def export_detections_json(df, output_path=None):
    json_text = json.dumps(df.to_dict(orient="records"), indent=2)
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json_text, encoding="utf-8")
    return json_text
