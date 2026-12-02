"""Run: python tests/test_data.py  (the real-data check is skipped if ../dataset-2526 is absent)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chickvox.data import DEFAULT_DATA_ROOT, build_dataset, harmonise, parse_id  # noqa: E402


def test_parse_id():
    assert parse_id("R21/16") == (21, 16)
    assert parse_id("r1-25") == (1, 25)
    assert parse_id("re37-18") == (37, 18)
    assert parse_id("R01-04 ") == (1, 4)
    assert parse_id("R4-23") == (4, 23)
    assert parse_id("notes") is None


def test_harmonise_both_schemas():
    y25 = pd.DataFrame({"Recinto": [21, 5], "Stanza": ["Nord", "Sud"], "Sesso": ["M", "M"], "Età": [42, 35],
                        "Dieta ": ["Controllo ", "a_SOIA"], "Matricola": ["R21/16", "R05/01"],
                        "Peso vivo carico, g": [3600, 2500], "Grado WS": [0.5, 0.0],
                        "Presenza WB": [0.0, 0.0], "Spaghetti meat": [1, 0], "MIOPATIE": [None, None]})
    y26 = pd.DataFrame({"Recinto": [2], "Stanza": ["Sud"], "Sesso": ["F"], "Dieta": ["Controllo"], "Giorni": [42],
                        "Matricola": ["R02/16"], "Peso vivo carico, g": [3400], "WS": [0.0], "WB": [0.0], "SM": [2.0]})
    a = harmonise(y25, "2025-AIA", 42)
    b = harmonise(y26, "2026", 42)
    assert list(a.columns) == list(b.columns)
    assert len(a) == 1 and a.iloc[0]["diet"] == "Controllo" and a.iloc[0]["bird"] == 16
    assert b.iloc[0]["sm"] == 2.0


def test_real_dataset():
    if not DEFAULT_DATA_ROOT.exists():
        print("skip: no dataset")
        return
    df, dropped = build_dataset()
    assert df["bird_uid"].is_unique
    assert df.groupby("trial").size().to_dict() == {"2025-AIA": 90, "2025-PRID": 142, "2026": 143}
    assert len(dropped["unreadable_audio"]) == 1
    assert len(dropped["unparsed_filename"]) == 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
