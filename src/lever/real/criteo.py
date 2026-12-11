"""Criteo Uplift Prediction dataset (Diemert et al., 2021): 13.9M rows from randomized ad tests.

Columns: f0..f11 (anonymised features), treatment, conversion, visit, exposure.
Treatment is randomized, so there is no confounding, but ``exposure`` is
post-treatment (a bad control the agent must exclude) and conversions are rare
(~0.3%), so uplift is hard to measure. No ground-truth CATE exists here: score
with Qini / uplift@k on a held-out split.

On Kaggle, attach a dataset that contains the Criteo uplift CSV (for example
"arashnic/uplift-modeling"); :func:`find_criteo_csv` searches ``/kaggle/input``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DICTIONARY = {
    **{f"f{i}": f"Anonymised pre-treatment user feature {i} (dense float)." for i in range(12)},
    "treatment": "1 if the user was in the ad-exposed group of the randomized test, else 0.",
    "exposure": "1 if the user was actually shown an ad after assignment (measured after "
                "treatment).",
    "visit": "1 if the user visited the advertiser site after the test started.",
    "conversion": "1 if the user converted after the test started (the outcome).",
}
QUESTION = ("Criteo ran a randomized advertising test. What is the effect of being in the ad group "
            "on conversion, which users respond best, and who should be targeted?")


def find_criteo_csv(root: str | Path = "/kaggle/input") -> Path:
    for p in Path(root).rglob("*.csv*"):
        if "criteo" in p.name.lower() or "uplift" in p.name.lower():
            return p
    raise FileNotFoundError(f"no Criteo uplift CSV under {root}")


def load_criteo(path: str | Path | None = None, sample: int | None = 1_000_000,
                outcome: str = "conversion", seed: int = 0) -> pd.DataFrame:
    path = Path(path) if path else find_criteo_csv()
    df = pd.read_csv(path)
    if sample and len(df) > sample:
        df = df.sample(sample, random_state=seed).reset_index(drop=True)
    keep = [f"f{i}" for i in range(12)] + ["treatment", "exposure", "visit", outcome]
    return df[[c for c in dict.fromkeys(keep) if c in df.columns]]
