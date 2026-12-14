"""(Optional) Turn the BdSL47 dataset CSV files into our feature format.

Example:  python prepare_bdsl47.py --download     # first time: get the CSVs (22 MB) and convert
          python prepare_bdsl47.py --src data/bdsl47

BdSL47 CSV format (checked against the real files):
  "Single Image Frame" (or an unnamed index column), x00, y00, z00, ..., x20, y20, z20, Label
  - x, y are MediaPipe's normalized 0..1 values of 640x480 images, z is MediaPipe depth
  - letters use labels 0-36, digits 37-46 (older copies used 0-9 for digits: fixed below)
  - one folder per signer: ".../Sign Alphabet Dataset CSV Files/Subject 01 - Female, 24/"
"""
import argparse
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import hand_utils as hu

COORD_COLS = [f"{axis}{i:02d}" for i in range(21) for axis in "xyz"]  # x00, y00, z00, x01 ...
OUT_CSV = hu.ROOT / "data" / "bdsl47_features.csv"
# The authors' own CSV copy on Kaggle (the Mendeley page blocks scripts). CC BY 4.0.
KAGGLE_ZIP = "https://www.kaggle.com/api/v1/datasets/download/rayeed045/bangla-sign-language-dataset-csv-files"
ZIP_FILE = hu.ROOT / "data" / "bdsl47_csv_files.zip"


def download(dest):
    """Download the BdSL47 CSV zip and unpack only its .csv files into `dest`."""
    ZIP_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not ZIP_FILE.exists():
        print("Downloading BdSL47 CSV files (22 MB)...")
        req = urllib.request.Request(KAGGLE_ZIP, headers={"User-Agent": "bdsl-sign-detector"})
        with urllib.request.urlopen(req, timeout=120) as r, open(ZIP_FILE, "wb") as f:
            f.write(r.read())
    with zipfile.ZipFile(ZIP_FILE) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if any(n.startswith(("/", "\\")) or ".." in n or ":" in n for n in names):
            raise SystemExit("Unsafe file names in the zip, not unpacking.")
        for n in names:
            z.extract(n, dest)
    print(f"Unpacked {len(names)} CSV files -> {dest}")


def session_name(csv_path):
    """One session per signer, e.g. 'bdsl47_alpha_s01' or 'bdsl47_digit_s07'."""
    part = "digit" if "digit" in str(csv_path).lower() else "alpha"
    m = re.search(r"subject\s*(\d+)", csv_path.parent.name, re.IGNORECASE)
    who = f"s{int(m.group(1)):02d}" if m else csv_path.parent.name.replace(" ", "_")
    return f"bdsl47_{part}_{who}"


def convert_file(csv_path, width, height):
    df = pd.read_csv(csv_path)
    cols = {c.strip().lower(): c for c in df.columns}
    if not all(c in cols for c in COORD_COLS + ["label"]):
        return None  # not a BdSL47 landmark file
    df = df.dropna(subset=[cols[c] for c in COORD_COLS + ["label"]])
    if df.empty:
        return None
    labels = df[cols["label"]].astype(int).to_numpy()
    if "digit" in str(csv_path).lower() and labels.max() <= 9:
        labels = labels + 37  # BdSL47 uses 37-46 for the digits ০-৯
    points = df[[cols[c] for c in COORD_COLS]].to_numpy(np.float32).reshape(-1, 21, 3)
    feats = np.stack([hu.to_features(p, width, height) for p in points])
    out = pd.DataFrame(feats.round(5), columns=[f"f{i}" for i in range(hu.NUM_FEATURES)])
    out.insert(0, "session", session_name(csv_path))
    out.insert(0, "label", labels)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="data/bdsl47", help="folder where you unzipped BdSL47")
    parser.add_argument("--width", type=int, default=640)   # BdSL47 image size
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--out", default=str(OUT_CSV))
    parser.add_argument("--download", action="store_true", help="download the BdSL47 CSV files first")
    args = parser.parse_args(argv)
    if args.download:
        download(Path(args.src))

    parts, skipped = [], 0
    for path in sorted(Path(args.src).rglob("*.csv")):
        part = convert_file(path, args.width, args.height)
        if part is None:
            skipped += 1
        else:
            parts.append(part)
    if not parts:
        raise SystemExit(f"No BdSL47 CSV files found under {args.src}")

    data = pd.concat(parts, ignore_index=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(out, index=False)
    print(f"Saved {len(data)} samples from {len(parts)} files -> {out}"
          + (f"  (skipped {skipped} other CSV files)" if skipped else ""))
    print("Samples per label:", data["label"].value_counts().sort_index().to_dict())
    print("Signers (sessions):", data["session"].nunique())
    return data


if __name__ == "__main__":
    main()
