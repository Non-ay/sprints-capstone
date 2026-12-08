"""Sprints 2 + 3: train the risk classifier and the LSTM, evaluate, run the latent-space analysis,
and write models/*.pth + outputs/metrics.json + outputs/agent_params.json.
Run:  python3 scripts/train_pytorch.py --data data/sprints_learner_data_synthetic_2000.csv"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import (f1_score, precision_score, recall_score, confusion_matrix,
                             mean_absolute_error, r2_score, silhouette_score)
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
sys.path.insert(0, str(Path(__file__).parent))
from data_prep import build_clean_dataset, fit_medians, load_raw, QUIZ_COLS
from models import RiskClassifier, QuizLSTM
import risk_profiles

ROOT = Path(__file__).resolve().parents[1]
FEATURES = QUIZ_COLS + ["n_missing_quiz", "quiz_trend", "quiz_std", "avg_quiz_score"]


def prepare(csv_path, seed):
    raw = load_raw(csv_path)
    idx_tr, idx_tmp = train_test_split(np.arange(len(raw)), test_size=0.30, stratify=raw.dropped_out, random_state=seed)
    idx_va, idx_te = train_test_split(idx_tmp, test_size=0.50, stratify=raw.dropped_out.iloc[idx_tmp], random_state=seed)
    medians = fit_medians(raw.iloc[idx_tr])                         # fit on TRAIN only -> no leakage
    df = build_clean_dataset(csv_path, medians)
    df["n_missing_quiz"] = df[[c + "_missing" for c in QUIZ_COLS]].sum(axis=1)
    return df, idx_tr, idx_va, idx_te, medians


def best_threshold(y, p, min_recall=0.85):
    """Pick the threshold with best F1 among those that keep recall >= min_recall (false negatives are costly)."""
    best, best_f1 = 0.5, -1
    for t in np.linspace(0.05, 0.95, 91):
        pred = (p >= t).astype(int)
        if recall_score(y, pred, zero_division=0) >= min_recall:
            f = f1_score(y, pred, zero_division=0)
            if f > best_f1: best, best_f1 = float(t), f
    return best


def train_classifier(df, tr, va, te, epochs, seed):
    X = df[FEATURES].values.astype("float32"); y = df.dropped_out.astype("float32").values
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Xn = (X - mu) / sd
    t = lambda a: torch.tensor(a)
    model = RiskClassifier(len(FEATURES))
    pos_w = torch.tensor(float((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1)), dtype=torch.float32)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)               # penalise false negatives
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state, wait = 1e9, None, 0
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(tr))
        for i in range(0, len(tr), 64):
            b = tr[perm[i:i + 64].numpy()]
            opt.zero_grad(); lossf(model(t(Xn[b])), t(y[b])).backward(); opt.step()
        model.eval()
        with torch.no_grad(): vl = lossf(model(t(Xn[va])), t(y[va])).item()
        if vl < best - 1e-4: best, wait, best_state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 20: break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        pv = torch.sigmoid(model(t(Xn[va]))).numpy(); pt = torch.sigmoid(model(t(Xn[te]))).numpy()
    thr = best_threshold(y[va], pv)
    pred = (pt >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y[te], pred, labels=[0, 1]).ravel()
    res = dict(threshold=thr, f1=float(f1_score(y[te], pred)), precision=float(precision_score(y[te], pred, zero_division=0)),
               recall=float(recall_score(y[te], pred)), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
               epochs_run=ep + 1, n_test=int(len(te)), meets_f1_0_82=bool(f1_score(y[te], pred) >= 0.82))
    from sklearn.linear_model import LogisticRegression          # simple baseline: is the neural net worth it?
    lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xn[tr], y[tr])
    thr_lr = best_threshold(y[va], lr.predict_proba(Xn[va])[:, 1])
    pred_lr = (lr.predict_proba(Xn[te])[:, 1] >= thr_lr).astype(int)
    res["baseline_logreg"] = dict(f1=float(f1_score(y[te], pred_lr)), recall=float(recall_score(y[te], pred_lr)))
    torch.save(dict(state_dict=model.state_dict(), mean=mu.tolist(), std=sd.tolist(), features=FEATURES, threshold=thr),
               ROOT / "models" / "risk_classifier.pth")
    return model, Xn, y, res


def latent_analysis(model, Xn, y, idx, seed, out_png):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    with torch.no_grad(): Z = model.embed(torch.tensor(Xn[idx])).numpy()
    Z2 = PCA(n_components=2, random_state=seed).fit_transform(Z)
    km = KMeans(n_clusters=3, n_init=10, random_state=seed).fit(Z)
    rates = {int(c): float(y[idx][km.labels_ == c].mean()) for c in range(3)}
    sil = float(silhouette_score(Z, km.labels_))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].scatter(Z2[:, 0], Z2[:, 1], c=y[idx], cmap="coolwarm", s=10); ax[0].set_title("Latent space - true outcome (red = dropped)")
    ax[1].scatter(Z2[:, 0], Z2[:, 1], c=km.labels_, cmap="viridis", s=10); ax[1].set_title("Latent space - behavioural clusters")
    for a in ax: a.set_xlabel("PC1"); a.set_ylabel("PC2")
    plt.tight_layout(); fig.savefig(out_png, dpi=150); plt.close()
    return dict(silhouette=sil, dropout_rate_per_cluster=rates)


def make_sequences(df):
    q = df[QUIZ_COLS].values / 100.0
    m = df[[c + "_missing" for c in QUIZ_COLS]].values
    return np.stack([q, m], axis=-1).astype("float32")


def train_lstm(df, tr, va, te, epochs, seed):
    """Multi-task LSTM: (a) final project score (MSE, only where the score was really observed) and
    (b) drop-out risk from the weekly trajectory (weighted BCE). Task (b) is the 'sequential tracking'
    that should catch subtle disengagement which static averages hide."""
    S = make_sequences(df)
    y_proj = (df.project_score.values / 100.0).astype("float32")
    obs = (df.project_score_missing.values == 0).astype("float32")
    y_drop = df.dropped_out.astype("float32").values
    t = lambda a: torch.tensor(a)
    model = QuizLSTM(); opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    pos_w = torch.tensor(float((y_drop[tr] == 0).sum() / max((y_drop[tr] == 1).sum(), 1)), dtype=torch.float32)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    def loss_fn(idx):
        score, logit = model.forward_multi(t(S[idx]))
        m = t(obs[idx])
        mse = (((score - t(y_proj[idx])) ** 2) * m).sum() / m.sum().clamp(min=1.0)
        return mse + bce(logit, t(y_drop[idx]))

    best, best_state, wait = 1e9, None, 0
    for ep in range(epochs):
        model.train(); perm = np.random.permutation(len(tr))
        for i in range(0, len(tr), 32):
            b = tr[perm[i:i + 32]]
            opt.zero_grad(); loss_fn(b).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.no_grad(): vl = loss_fn(va).item()
        if vl < best - 1e-5: best, wait, best_state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 20: break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        score_te, logit_te = model.forward_multi(t(S[te])); _, logit_va = model.forward_multi(t(S[va]))
        _, logit_all = model.forward_multi(t(S))
    pv, pt = torch.sigmoid(logit_va).numpy(), torch.sigmoid(logit_te).numpy()
    thr = best_threshold(y_drop[va], pv)
    pred = (pt >= thr).astype(int)
    mask = obs[te] == 1
    yt = (y_proj[te] * 100)[mask]; p = (score_te.numpy() * 100)[mask]
    last_quiz = df.week_5_quiz.values[te][mask]; mean_base = np.full_like(yt, (y_proj[tr][obs[tr] == 1] * 100).mean())
    tn, fp, fn, tp = confusion_matrix(y_drop[te], pred, labels=[0, 1]).ravel()
    res = dict(mae=float(mean_absolute_error(yt, p)), r2=float(r2_score(yt, p)),
               baseline_last_quiz_mae=float(mean_absolute_error(yt, last_quiz)),
               baseline_mean_mae=float(mean_absolute_error(yt, mean_base)), n_test_project=int(mask.sum()),
               risk_threshold=thr, risk_f1=float(f1_score(y_drop[te], pred)), risk_recall=float(recall_score(y_drop[te], pred)),
               risk_precision=float(precision_score(y_drop[te], pred, zero_division=0)),
               risk_tn=int(tn), risk_fp=int(fp), risk_fn=int(fn), risk_tp=int(tp), epochs_run=ep + 1)
    torch.save(dict(state_dict=model.state_dict(), risk_threshold=thr), ROOT / "models" / "sequence_predictor.pth")
    return res, torch.sigmoid(logit_all).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "sprints_learner_data_synthetic_2000.csv"))
    ap.add_argument("--epochs", type=int, default=200); ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    (ROOT / "models").mkdir(exist_ok=True); (ROOT / "outputs").mkdir(exist_ok=True)
    df, tr, va, te, medians = prepare(a.data, a.seed)
    model, Xn, y, clf = train_classifier(df, tr, va, te, a.epochs, a.seed)
    lat = latent_analysis(model, Xn, y, te, a.seed, ROOT / "outputs" / "latent_space.png")
    seq, seq_probs = train_lstm(df, tr, va, te, a.epochs, a.seed)
    probs, attr = risk_profiles.score_all(model, Xn)
    split = np.array(["train"] * len(df), dtype=object); split[va] = "val"; split[te] = "test"
    prof = risk_profiles.build_profiles(df, probs, clf["threshold"], attr, FEATURES,
                                        risk_profiles.sentiment_polarity(df.forum_feedback_text.tolist()), split,
                                        seq_probs=seq_probs, seq_threshold=seq["risk_threshold"])
    prof.to_csv(ROOT / "outputs" / "at_risk_profiles.csv", index=False)
    clf["flagged_learners"] = int(prof.risk_flag.sum()); clf["silent_risk_learners"] = int(prof.silent_risk.sum())
    clf["subtle_disengagement_learners"] = int(prof.subtle_disengagement.sum())
    metrics = dict(data=Path(a.data).name, n_rows=int(len(df)), classifier=clf, latent_space=lat, lstm=seq)
    (ROOT / "outputs" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (ROOT / "outputs" / "agent_params.json").write_text(json.dumps(dict(
        risk_threshold=clf["threshold"], high_risk_if_prob_at_least=clf["threshold"],
        sequence_risk_threshold=seq["risk_threshold"], sentiment_strong_negative=-0.3, sentiment_mild_negative_statement=-0.1, latency_budget_seconds=3.5, features=FEATURES), indent=2))
    print(json.dumps(metrics, indent=2))
    print("\nF1 target 0.82 met:", clf["meets_f1_0_82"])


if __name__ == "__main__":
    main()
