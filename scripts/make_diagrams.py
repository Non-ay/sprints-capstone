"""Draw the architecture diagram and the ER diagram as PNGs (Matplotlib only)."""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "docs"


def box(ax, x, y, w, h, text, color="#e8f0fe", fs=9, ec="#1a3d7c"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=color, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.3, color="#444"))


def architecture():
    fig, ax = plt.subplots(figsize=(12, 6)); ax.set_xlim(0, 12); ax.set_ylim(0, 6); ax.axis("off")
    ax.text(0.2, 5.7, "Batch layer: learner success (Sprints 1-3)", fontsize=11, weight="bold")
    box(ax, 0.2, 4.4, 2.0, 1.0, "LMS export\nsprints_learner_data.csv", "#fff4e0")
    box(ax, 2.7, 4.4, 2.0, 1.0, "pandas cleaning\n+ imputation\n(Sprint 1)")
    box(ax, 5.2, 4.4, 2.0, 1.0, "SQL database\nlearners, grades,\ntickets (Sprint 1)")
    box(ax, 7.7, 4.4, 2.0, 1.0, "PyTorch classifier\n(Sprint 2)\nHigh / Low risk", "#e6f4ea")
    box(ax, 7.7, 3.0, 2.0, 1.0, "LSTM sequence model\n(Sprint 3)\nfinal project score", "#e6f4ea")
    box(ax, 10.0, 3.7, 1.8, 1.0, "At-risk profiles\n(silent-risk flag)\nlatent clusters", "#f3e8fd")
    for a in [(2.2, 4.9, 2.7, 4.9), (4.7, 4.9, 5.2, 4.9), (7.2, 4.9, 7.7, 4.9), (7.2, 4.6, 7.7, 3.7), (9.7, 4.9, 10.0, 4.4), (9.7, 3.5, 10.0, 4.0)]: arrow(ax, *a)
    ax.text(0.2, 2.5, "Real-time layer: support agent (Sprint 4)", fontsize=11, weight="bold")
    box(ax, 0.2, 1.1, 1.8, 1.0, "Learner query\nHTTP POST", "#fff4e0")
    box(ax, 2.4, 1.1, 1.9, 1.0, "n8n Webhook\nnode", "#fdecea")
    box(ax, 4.7, 1.1, 2.1, 1.0, "TextBlob sentiment\n+ spaCy NER\n(Python service)", "#fdecea")
    box(ax, 7.2, 1.1, 1.8, 1.0, "Deliberative\nrouter\n(IF node)", "#fdecea")
    box(ax, 9.4, 1.9, 2.4, 0.8, "Negative / distress ->\nHuman operator", "#fff0f0")
    box(ax, 9.4, 0.5, 2.4, 0.9, "Neutral / positive ->\nRAG: Word2Vec retrieval\n-> answer", "#e6f4ea")
    for a in [(2.0, 1.6, 2.4, 1.6), (4.3, 1.6, 4.7, 1.6), (6.8, 1.6, 7.2, 1.6), (9.0, 1.8, 9.4, 2.3), (9.0, 1.4, 9.4, 1.0)]: arrow(ax, *a)
    ax.text(0.2, 0.25, "Target: < 3.5 s end to end (HTTP request -> sentiment -> routing -> response).", fontsize=9, style="italic")
    fig.savefig(OUT / "architecture_diagram.png", dpi=160, bbox_inches="tight"); plt.close()


def erd():
    ents = {"risk_predictions": (4.8, 5.6, ["prediction_id PK", "learner_id FK", "risk_probability", "seq_risk_probability", "silent_risk"]),
            "cohorts": (0.3, 3.0, ["cohort_id PK", "governorate"]),
            "learners": (4.8, 3.0, ["learner_id PK", "cohort_id FK", "dropped_out"]),
            "support_tickets": (9.2, 3.0, ["ticket_id PK", "learner_id FK", "sentiment", "routed_to", "latency_ms"]),
            "forum_feedback": (0.3, 0.3, ["feedback_id PK", "learner_id FK", "feedback_text", "sentiment"]),
            "grades": (4.8, 0.3, ["grade_id PK", "learner_id FK", "module_id FK", "score", "is_imputed"]),
            "course_modules": (9.2, 0.3, ["module_id PK", "week_no", "module_name", "module_type"])}
    W = 2.6
    fig, ax = plt.subplots(figsize=(12.5, 8.6)); ax.set_xlim(0, 12.5); ax.set_ylim(0, 8.6); ax.axis("off")
    box_ = {}
    for n, (x, y, cols) in ents.items():
        h = 0.35 * (len(cols) + 1) + 0.15
        ax.add_patch(FancyBboxPatch((x, y), W, h, boxstyle="round,pad=0.01", fc="#f7f9fc", ec="#1a3d7c", lw=1.3))
        ax.add_patch(plt.Rectangle((x, y + h - 0.4), W, 0.4, fc="#1a3d7c"))
        ax.text(x + W / 2, y + h - 0.2, n, color="white", ha="center", va="center", weight="bold", fontsize=10)
        for i, c in enumerate(cols): ax.text(x + 0.12, y + h - 0.7 - 0.35 * i, c, fontsize=9, va="center")
        box_[n] = (x, y, W, h)

    def pt(n, side):
        x, y, w, h = box_[n]
        return {"r": (x + w, y + h / 2), "l": (x, y + h / 2), "t": (x + w / 2, y + h), "b": (x + w / 2, y), "bl": (x, y + 0.3), "tr": (x + w, y + h - 0.3)}[side]

    for a_, sa, b_, sb in [("cohorts", "r", "learners", "l"), ("learners", "r", "support_tickets", "l"), ("learners", "b", "grades", "t"),
                           ("learners", "bl", "forum_feedback", "tr"), ("course_modules", "l", "grades", "r"), ("learners", "t", "risk_predictions", "b")]:
        arrow(ax, *pt(a_, sa), *pt(b_, sb))
    ax.text(0.3, 8.3, "Entity-Relationship Diagram  (arrows = one-to-many, parent -> child)", fontsize=11, weight="bold")
    fig.savefig(OUT / "erd.png", dpi=160, bbox_inches="tight"); plt.close()


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True); architecture(); erd(); print("diagrams written")
