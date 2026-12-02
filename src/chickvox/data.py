"""Load and harmonise the 2025 + 2026 label sheets and match them to audio files (read-only)."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import soundfile as sf

DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[3] / "dataset-2526"

# One entry per trial: label sheet, audio folder, and how to pick the trial's rows in the sheet.
TRIALS = {
    "2025-AIA": ("Audio polli 2025/PolliMIOPATIE.xlsx", "Audio polli 2025/Audio polli AIA 42 giorni", 42),
    "2025-PRID": ("Audio polli 2025/PolliMIOPATIE.xlsx", "Audio polli 2025/Audio polli PRID 35 giorni (4-11-2025)", 35),
    "2026": ("Audio polli 2026/Copia di PolliMIOPATIE.xlsx", "Audio polli 2026/Audio polli", 42),
}

COLUMNS = {  # raw header (after strip) -> common name; covers both years' schemas
    "Recinto": "pen", "Stanza": "room", "Sesso": "sex", "Dieta": "diet",
    "Età": "age_days", "Giorni": "age_days", "Matricola": "matricola",
    "Peso vivo carico, g": "live_weight_g",
    "Grado WS": "ws", "WS": "ws", "Presenza WB": "wb", "WB": "wb", "Spaghetti meat": "sm", "SM": "sm",
}

# Likely typos between file names and sheet IDs, e.g. {"2026": {(2, 17): (2, 16)}}.
# Candidates seen: 2026 r02-17 -> R02/16; 2025-PRID R35-06 -> R35/07, R39-21 -> R39/12.
# Left empty on purpose: apply only after the data collector confirms them.
ID_FIXES: dict[str, dict[tuple[int, int], tuple[int, int]]] = {}

_ID = re.compile(r"(?i)^\s*re?(\d{1,2})[-/](\d{1,2})\s*$")


def parse_id(text: str) -> tuple[int, int] | None:
    """'R21/16', 'r1-25', 're37-18', 'R01-04 ' -> (pen, bird); anything else -> None."""
    m = _ID.match(str(text))
    return (int(m[1]), int(m[2])) if m else None


def bird_uid(trial: str, pen: int, bird: int) -> str:
    # R<pen>/<bird> is a pen position reused every cycle, so the trial is part of the key.
    return f"{trial}_R{pen:02d}-{bird:02d}"


def harmonise(raw: pd.DataFrame, trial: str, age_days: int) -> pd.DataFrame:
    df = raw.rename(columns=lambda c: COLUMNS.get(str(c).strip(), None))
    df = df.loc[:, df.columns.notna()]
    df = df[df["age_days"] == age_days].copy()
    for c in df.select_dtypes(include=["object", "string"]):
        df[c] = df[c].str.strip()
    ids = df.pop("matricola").map(parse_id)
    if ids.isna().any():
        raise ValueError(f"{trial}: unparseable Matricola {list(raw.loc[ids[ids.isna()].index, 'Matricola'])}")
    df["bird"] = [b for _, b in ids]
    if (ids.map(lambda x: x[0]) != df["pen"]).any():
        raise ValueError(f"{trial}: Matricola pen differs from Recinto")
    df.insert(0, "trial", trial)
    return df[["trial", "pen", "bird", "room", "sex", "diet", "age_days", "live_weight_g", "ws", "wb", "sm"]]


def load_labels(root: Path = DEFAULT_DATA_ROOT) -> pd.DataFrame:
    frames = [harmonise(pd.read_excel(root / sheet), trial, age) for trial, (sheet, _, age) in TRIALS.items()]
    df = pd.concat(frames, ignore_index=True)
    worst = df[["ws", "wb", "sm"]].max(axis=1)
    df["myopathy"] = (worst >= 1).astype(int)       # primary target (decided with the user)
    df["myopathy_any"] = (worst > 0).astype(int)    # sensitivity target
    return df


def list_audio(root: Path = DEFAULT_DATA_ROOT) -> pd.DataFrame:
    rows = []
    for trial, (_, folder, _) in TRIALS.items():
        for path in sorted((root / folder).iterdir()):
            if path.suffix.lower() != ".wav":
                continue
            pid = parse_id(path.stem)
            pid = ID_FIXES.get(trial, {}).get(pid, pid)
            try:
                info = sf.info(path)
                duration = info.frames / info.samplerate
            except RuntimeError:  # e.g. the all-zero r29-07.WAV has no RIFF header
                duration = None
            rows.append({"trial": trial, "pen": pid and pid[0], "bird": pid and pid[1],
                         "file": path.name, "path": str(path), "duration_s": duration})
    return pd.DataFrame(rows)


def build_dataset(root: Path = DEFAULT_DATA_ROOT) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """One row per bird with readable audio and labels, plus the rows that were dropped (for QC)."""
    labels, audio = load_labels(root), list_audio(root)
    key = ["trial", "pen", "bird"]
    merged = audio.merge(labels, on=key, how="outer", indicator=True)
    dropped = {
        "unparsed_filename": merged[merged["pen"].isna()],
        "audio_without_label": merged[(merged["_merge"] == "left_only") & merged["pen"].notna()],
        "label_without_audio": merged[merged["_merge"] == "right_only"],
        "unreadable_audio": merged[(merged["_merge"] == "both") & merged["duration_s"].isna()],
    }
    df = merged[(merged["_merge"] == "both") & merged["duration_s"].notna()].drop(columns="_merge")
    df[["pen", "bird"]] = df[["pen", "bird"]].astype(int)
    df.insert(0, "bird_uid", [bird_uid(t, p, b) for t, p, b in zip(df["trial"], df["pen"], df["bird"])])
    df.insert(1, "pen_uid", df["trial"] + "_R" + df["pen"].map("{:02d}".format))
    if df["bird_uid"].duplicated().any():
        raise ValueError("duplicate bird_uid after merge")
    return df.reset_index(drop=True), dropped
