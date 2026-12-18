"""CICIDS2017 CSV discovery and memory-conscious loading."""
from pathlib import Path
import logging
import numpy as np
import pandas as pd

LOG = logging.getLogger(__name__)
LABEL_CANDIDATES = ("Label", "label", " Label", " Label ")


def discover_csvs(directory):
    root = Path(directory)
    return sorted(p for p in root.rglob("*.csv") if p.is_file()) if root.exists() else []


def normalize_columns(frame):
    frame = frame.copy()
    frame.columns = [str(c).replace("\ufeff", "").strip() for c in frame.columns]
    return frame


def load_csv_files(files, chunksize=None, limit_per_file=None, **kwargs):
    """Load one or more official/user-supplied CSVs; no data is fetched or fabricated."""
    files = [Path(f) for f in files if str(f).lower().endswith(".csv")]
    if not files:
        raise FileNotFoundError("No CSV files selected. Upload CICIDS2017 CSVs or place them in the configured Drive raw directory.")
    frames = []
    for path in files:
        if not path.exists():
            LOG.warning("Skipping missing CSV: %s", path)
            continue
        LOG.info("Reading %s (%.1f MiB)", path.name, path.stat().st_size / 2**20)
        if chunksize:
            pieces = []
            rows = 0
            for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=True, **kwargs):
                chunk = normalize_columns(chunk)
                if limit_per_file is not None:
                    remaining = limit_per_file - rows
                    if remaining <= 0:
                        break
                    chunk = chunk.iloc[:remaining]
                    rows += len(chunk)
                pieces.append(chunk)
            if pieces:
                frames.append(pd.concat(pieces, ignore_index=True, copy=False))
        else:
            frame = normalize_columns(pd.read_csv(path, low_memory=True, **kwargs))
            if limit_per_file:
                frame = frame.iloc[:limit_per_file]
            frames.append(frame)
    if not frames:
        raise FileNotFoundError("The selected CSV files could not be read.")
    combined = pd.concat(frames, ignore_index=True, copy=False)
    combined = normalize_columns(combined)
    label = next((name for name in LABEL_CANDIDATES if name in combined.columns), None)
    if label and label != "Label":
        combined = combined.rename(columns={label: "Label"})
    return combined


def clean_features(frame, target="Label"):
    """Normalize numeric features and labels; reject malformed rows safely."""
    frame = normalize_columns(frame)
    if target not in frame:
        raise ValueError(f"Required target column '{target}' was not found. Columns include: {list(frame.columns[:12])}")
    y = frame[target].astype("string").str.strip()
    X = frame.drop(columns=[target]).copy()
    # IDs and endpoints can directly reveal labels or undermine generalization.
    excluded = [c for c in X.columns if c.strip().lower() in {
        "flow id", "source ip", "destination ip", "src ip", "dst ip", "timestamp"
    }]
    X = X.drop(columns=excluded, errors="ignore")
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([float("inf"), float("-inf")], np.nan)
    valid = y.notna() & y.ne("") & X.notna().any(axis=1)
    X, y = X.loc[valid].reset_index(drop=True), y.loc[valid].reset_index(drop=True)
    X = X.dropna(axis=1, how="all")
    if X.empty or len(X.columns) == 0:
        raise ValueError("No usable numeric feature columns remain after cleaning.")
    return X, y


def sample_frame(frame, max_rows=100_000, random_state=42):
    if max_rows and len(frame) > max_rows:
        return frame.sample(n=max_rows, random_state=random_state).reset_index(drop=True)
    return frame.reset_index(drop=True)


def validate_feature_schema(frame, expected_features, target_columns=("Label", "Flow Duration")):
    """Return a compatibility report without silently dropping required model inputs."""
    incoming = {str(c).strip() for c in frame.columns}
    expected = {str(c).strip() for c in expected_features}
    missing = sorted(expected - incoming)
    available = sorted(expected & incoming)
    extra = sorted(incoming - expected - set(target_columns))
    return {"compatible": not missing, "missing": missing, "available": available, "extra": extra,
            "expected_count": len(expected), "available_count": len(available)}
