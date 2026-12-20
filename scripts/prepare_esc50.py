# Downloads ESC-50 and groups its 50 sound classes into 3 broader labels:
# biological, natural_environmental, and human_generated.
# Run: python scripts/prepare_esc50.py --extract-features

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ESC50_URL = "https://github.com/karoldvl/ESC-50/archive/master.zip"

CATEGORY_MAP = {
    # Biological
    "dog": "biological", "rooster": "biological", "pig": "biological",
    "cow": "biological", "frog": "biological", "cat": "biological",
    "hen": "biological", "insects": "biological", "sheep": "biological",
    "crow": "biological", "chirping_birds": "biological", "crickets": "biological",
    # Natural environmental
    "rain": "natural_environmental", "sea_waves": "natural_environmental",
    "crackling_fire": "natural_environmental", "wind": "natural_environmental",
    "pouring_water": "natural_environmental", "thunderstorm": "natural_environmental",
    "water_drops": "natural_environmental",
    # Human-generated
    "crying_baby": "human_generated", "sneezing": "human_generated", "clapping": "human_generated",
    "breathing": "human_generated", "coughing": "human_generated", "footsteps": "human_generated",
    "laughing": "human_generated", "brushing_teeth": "human_generated", "snoring": "human_generated",
    "drinking_sipping": "human_generated", "door_wood_knock": "human_generated",
    "mouse_click": "human_generated", "keyboard_typing": "human_generated",
    "door_wood_creaks": "human_generated", "can_opening": "human_generated",
    "washing_machine": "human_generated", "vacuum_cleaner": "human_generated",
    "clock_alarm": "human_generated", "clock_tick": "human_generated",
    "glass_breaking": "human_generated", "helicopter": "human_generated",
    "chainsaw": "human_generated", "siren": "human_generated", "car_horn": "human_generated",
    "engine": "human_generated", "train": "human_generated", "church_bells": "human_generated",
    "airplane": "human_generated", "fireworks": "human_generated", "hand_saw": "human_generated",
    "toilet_flush": "human_generated",
}


def download_esc50(raw_dir):
    folder = raw_dir / "ESC-50-master"
    if (folder / "meta" / "esc50.csv").exists():
        print(f"ESC-50 is already downloaded at {folder}")
        return folder

    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "esc50.zip"
    if not zip_path.exists():
        print("Downloading ESC-50...")
        urllib.request.urlretrieve(ESC50_URL, str(zip_path))

    print("Unzipping ESC-50...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(raw_dir)
    return folder


def build_feature_csv(esc50_dir, output_csv, max_per_class=None, target_sr=22050):
    from src.audio_processing import load_audio
    from src.feature_extraction import extract_features

    meta = pd.read_csv(esc50_dir / "meta" / "esc50.csv")
    audio_dir = esc50_dir / "audio"

    meta["label"] = meta["category"].map(CATEGORY_MAP)
    meta = meta.dropna(subset=["label"])

    if max_per_class is not None:
        meta = meta.groupby("label", group_keys=False).head(max_per_class).reset_index(drop=True)

    rows = []
    for i, row in meta.iterrows():
        wav_path = audio_dir / row["filename"]
        if not wav_path.exists():
            continue
        audio = load_audio(wav_path, target_sr=target_sr, mono=True, normalize=False)
        feats = extract_features(audio["signal"], audio["sample_rate"])
        feats["label"] = row["label"]
        feats["category"] = row["category"]
        feats["filename"] = row["filename"]
        feats["group"] = f"fold_{row['fold']}"  # keep folds separate so train/test don't leak
        rows.append(feats)
        if (i + 1) % 100 == 0 or (i + 1) == len(meta):
            print(f"Done {i + 1}/{len(meta)} clips")

    df = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Saved {len(df)} rows to {output_csv}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--output-csv", type=Path, default=ROOT / "data" / "processed" / "esc50_features.csv")
    parser.add_argument("--extract-features", action="store_true")
    parser.add_argument("--max-per-class", type=int, default=None)
    args = parser.parse_args()

    esc50_dir = download_esc50(args.raw_dir)
    if args.extract_features:
        build_feature_csv(esc50_dir, args.output_csv, max_per_class=args.max_per_class)
    else:
        print("Download done. Run again with --extract-features to build the CSV.")


if __name__ == "__main__":
    main()
