"""At-risk learner profiles - the 'proactive flagging' the client asked for.
build_profiles() is pure pandas (testable without torch); score_all() needs torch.
A SILENT risk = the behavioural model flags the learner but the learner has NOT complained
(neutral/positive or empty forum text), i.e. exactly the cases a text-only support bot would miss."""
from __future__ import annotations
import numpy as np
import pandas as pd
from nlp_pipeline import escalation_reasons

DRIVER_TEXT = {
    "week_1_quiz": "low week-1 quiz", "week_2_quiz": "low week-2 quiz", "week_3_quiz": "low week-3 quiz",
    "week_4_quiz": "low week-4 quiz", "week_5_quiz": "low week-5 quiz", "n_missing_quiz": "missed quizzes",
    "quiz_trend": "declining scores", "quiz_std": "volatile scores", "avg_quiz_score": "low quiz average"}
NEG_POLARITY = -0.1


def build_profiles(df: pd.DataFrame, probs, threshold: float, attributions=None, features=None,
                   polarity=None, split=None, seq_probs=None, seq_threshold=None) -> pd.DataFrame:
    p = pd.DataFrame({"learner_id": df["learner_id"].values, "governorate": df["cohort_city"].values,
                      "risk_probability": np.round(np.asarray(probs, dtype=float), 4)})
    p["risk_flag"] = (p.risk_probability >= threshold).astype(int)
    # sequential model (LSTM): catches trajectories that look fine on static averages
    if seq_probs is not None:
        p["seq_risk_probability"] = np.round(np.asarray(seq_probs, dtype=float), 4)
        p["seq_flag"] = (p.seq_risk_probability >= seq_threshold).astype(int)
    else:
        p["seq_risk_probability"], p["seq_flag"] = np.nan, 0
    p["any_flag"] = ((p.risk_flag == 1) | (p.seq_flag == 1)).astype(int)
    p["subtle_disengagement"] = ((p.seq_flag == 1) & (p.risk_flag == 0)).astype(int)   # only the LSTM saw it
    if attributions is not None:
        top = []
        for row in np.asarray(attributions):
            idx = [i for i in np.argsort(-row)[:2] if row[i] > 0]
            top.append("; ".join(DRIVER_TEXT.get(features[i], features[i]) for i in idx) or "no dominant driver")
        p["top_drivers"] = top
    else:
        p["top_drivers"] = ""
    p["avg_quiz_score"] = df["avg_quiz_score"].values
    p["quiz_trend"] = df["quiz_trend"].values
    p["missing_quizzes"] = df[[c for c in df.columns if c.startswith("week_") and c.endswith("_quiz_missing")]].sum(axis=1).values
    p["feedback"] = df["forum_feedback_text"].values
    p["sentiment"] = np.nan if polarity is None else np.round(np.asarray(polarity, dtype=float), 3)
    # same rule as the live agent (distress phrase, or negative polarity per nlp_pipeline.escalation_reasons)
    complaint = pd.Series([len(escalation_reasons(t, 0.0 if pd.isna(pol) else float(pol))) > 0
                           for t, pol in zip(p.feedback, p.sentiment)], index=p.index)
    no_complaint = ~complaint
    p["silent_risk"] = ((p.any_flag == 1) & no_complaint).astype(int)

    def action(r):
        if r.any_flag == 0: return "monitor"
        if r.silent_risk: return "proactive outreach: learner has not asked for help"
        return "human operator follow-up: learner is flagged and unhappy"
    p["recommended_action"] = p.apply(action, axis=1)
    if split is not None: p["split"] = split
    return p.sort_values("risk_probability", ascending=False).reset_index(drop=True)


def score_all(model, Xn):
    """Probabilities and gradient*input attributions for every learner (needs torch)."""
    import torch
    x = torch.tensor(Xn, dtype=torch.float32, requires_grad=True)
    model.eval(); logit = model(x); logit.sum().backward()
    return torch.sigmoid(logit).detach().numpy(), (x.grad * x).detach().numpy()


def sentiment_polarity(texts):
    try:
        from textblob import TextBlob
    except ImportError:
        return None
    return [TextBlob(t).sentiment.polarity if t else 0.0 for t in texts]
