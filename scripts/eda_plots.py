"""Sprint 1 visualisations (Matplotlib) driven by the SQL queries."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
from data_prep import build_clean_dataset
import db_connection as db

OUT = Path(__file__).resolve().parents[1] / "outputs"


def main():
    OUT.mkdir(exist_ok=True)
    clean = build_clean_dataset("data/sprints_learner_data.csv")
    clean.to_csv("data/sprints_learner_data_clean.csv", index=False)
    conn = db.get_connection(); db.create_schema(conn); db.load_data(conn, clean)

    for q in db.list_queries():
        if q not in ("ticket_routing_summary", "silent_risk_watchlist", "subtle_disengagement_watchlist"):   # these need tickets / predictions
            db.run_query(conn, q).to_csv(OUT / f"sql_{q}.csv", index=False)

    g = db.run_query(conn, "dropout_by_governorate")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(g["governorate"], g["dropout_pct"], color="#c0392b")
    for i, (p, n) in enumerate(zip(g["dropout_pct"], g["learners"])):
        ax.text(i, p + 1, f"n={n}", ha="center", fontsize=8)
    ax.set_ylabel("Dropout rate (%)"); ax.set_title("Dropout rate by governorate")
    plt.xticks(rotation=40, ha="right"); plt.tight_layout(); fig.savefig(OUT / "dropout_by_governorate.png", dpi=150); plt.close()

    w = db.run_query(conn, "weekly_avg_by_outcome")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for outcome, col in [("retained", "#27ae60"), ("dropped", "#c0392b")]:
        s = w[w.outcome == outcome]
        ax.plot(s["module_name"], s["avg_score"], marker="o", label=outcome, color=col)
    ax.set_ylabel("Average score"); ax.set_title("Score trajectory over the 5-week timeline: retained vs dropped")
    ax.legend(); plt.xticks(rotation=30, ha="right"); plt.tight_layout(); fig.savefig(OUT / "score_trajectory_by_outcome.png", dpi=150); plt.close()

    a = db.run_query(conn, "missing_data_audit")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(a["module_name"], a["imputed_pct"], color="#2980b9")
    ax.set_ylabel("% of scores missing (imputed)"); ax.set_title("Missing-data audit")
    plt.xticks(rotation=30, ha="right"); plt.tight_layout(); fig.savefig(OUT / "missing_data_audit.png", dpi=150); plt.close()
    print("done:", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
