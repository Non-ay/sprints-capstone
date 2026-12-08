"""Sprint 1 - data loading, cleaning and imputation (no DB or model code here)."""
from __future__ import annotations
import numpy as np
import pandas as pd

QUIZ_COLS = [f"week_{i}_quiz" for i in range(1, 6)]
SCORE_COLS = QUIZ_COLS + ["project_score"]


def _read_rows(csv_path: str) -> pd.DataFrame:
    """Parse with the csv module so quoted text is safe. Two source rows (LRN-1008, LRN-1023)
    carry one extra empty field. We anchor on the two columns we can trust (text and label are the
    last two) and only accept the repair if every surplus field is empty - otherwise we fail loudly."""
    import csv
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        n_scores = len(header) - 4          # id, city, <scores...>, text, label
        rows, repaired = [], []
        for row in reader:
            if len(row) > len(header):
                scores = row[2:-2]
                surplus = scores[n_scores:]
                if any(x.strip() for x in surplus):
                    raise ValueError(f"unrepairable row {row[0]}: surplus fields are not empty")
                row = row[:2] + scores[:n_scores] + row[-2:]
                repaired.append(row[0])
            rows.append(row)
    df = pd.DataFrame(rows, columns=header)
    df.attrs["repaired_rows"] = repaired
    return df


def load_raw(csv_path: str) -> pd.DataFrame:
    df = _read_rows(csv_path)
    repaired = df.attrs["repaired_rows"]
    for c in SCORE_COLS:
        df[c] = pd.to_numeric(df[c].replace("", np.nan), errors="raise")
    df["cohort_city"] = df["cohort_city"].str.strip().str.title()
    df["dropped_out"] = df["dropped_out"].astype(str).str.strip().str.lower().map(
        {"true": True, "false": False})
    if df["dropped_out"].isna().any():
        raise ValueError("dropped_out has values other than True/False")
    df["forum_feedback_text"] = df["forum_feedback_text"].fillna("").str.strip()
    df.attrs["repaired_rows"] = repaired
    return df


def add_missing_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the *fact* that a score was missing: for dropouts it is a signal, not noise."""
    out = df.copy()
    for c in SCORE_COLS:
        out[f"{c}_missing"] = out[c].isna().astype(int)
    out["n_missing_scores"] = out[[f"{c}_missing" for c in SCORE_COLS]].sum(axis=1)
    return out


def fit_medians(df: pd.DataFrame) -> dict:
    """Column medians. For modelling, fit these on the TRAIN split only and pass them to impute_scores."""
    return {c: float(df[c].median()) for c in QUIZ_COLS}


def impute_scores(df: pd.DataFrame, medians: dict | None = None) -> pd.DataFrame:
    """Impute missing quiz/project scores WITHOUT looking at the label (no leakage).

    Rules (documented in the report):
      1. Quiz gap BETWEEN two observed weeks -> linear interpolation (the learner's own trend).
      2. Trailing quiz gap (the learner stopped submitting) -> last observation carried forward.
         A median here would invent fake 'rebounds' (e.g. 15 -> 35 after the learner left).
      3. Leading quiz gap (missed week 1) -> column median (train-fitted when modelling).
      4. Missing project score -> the learner's own mean quiz score.
    The *_missing flag columns keep the original missingness, which is itself a dropout signal.
    """
    out = df.copy()
    medians = medians or fit_medians(out)
    out[QUIZ_COLS] = out[QUIZ_COLS].interpolate(axis=1, limit_area="inside")   # 1
    out[QUIZ_COLS] = out[QUIZ_COLS].ffill(axis=1)                              # 2
    for c in QUIZ_COLS:                                                        # 3
        out[c] = out[c].fillna(medians[c])
    out["project_score"] = out["project_score"].fillna(out[QUIZ_COLS].mean(axis=1))  # 4
    out[SCORE_COLS] = out[SCORE_COLS].round(2)
    return out


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derived features, computed AFTER imputation so every learner uses all 5 weeks."""
    out = df.copy()
    out["avg_quiz_score"] = out[QUIZ_COLS].mean(axis=1).round(2)
    out["overall_avg_score"] = out[SCORE_COLS].mean(axis=1).round(2)
    out["quiz_trend"] = (out["week_5_quiz"] - out["week_1_quiz"]).round(2)  # >0 improving
    out["quiz_std"] = out[QUIZ_COLS].std(axis=1).round(2)
    return out


def build_clean_dataset(csv_path: str, medians: dict | None = None) -> pd.DataFrame:
    df = load_raw(csv_path)
    df = add_missing_flags(df)      # flags first, before values are filled
    df = impute_scores(df, medians)
    return add_features(df)


if __name__ == "__main__":
    d = build_clean_dataset("data/sprints_learner_data.csv")
    d.to_csv("data/sprints_learner_data_clean.csv", index=False)
    print(d.shape, "| remaining NaN in scores:", int(d[SCORE_COLS].isna().sum().sum()))
