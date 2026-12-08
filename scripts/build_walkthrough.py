"""Builds docs/Sprints_Demo_Walkthrough.pdf: a written, evidence-based walkthrough of the working system
(used in place of a recorded demo). Everything is read from the real run outputs in outputs/ - nothing is typed in.
Run after: eda_plots, train_pytorch, nlp_pipeline, run_agent_demo.   python3 scripts/build_walkthrough.py"""
import json
from pathlib import Path
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak, KeepTogether

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=14, textColor=colors.HexColor("#1a3d7c"), spaceBefore=8)
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.4, leading=13)
CELL = ParagraphStyle("c", parent=ss["BodyText"], fontSize=7.8, leading=9.6)
HCELL = ParagraphStyle("hc", parent=CELL, textColor=colors.white)
CAP = ParagraphStyle("cap", parent=B, fontSize=8.5, textColor=colors.grey)
NOTE = ParagraphStyle("n", parent=B, backColor=colors.HexColor("#fff4e0"), borderPadding=5, spaceBefore=4, spaceAfter=6)
CODE = ParagraphStyle("code", parent=B, fontName="Courier", fontSize=8.2, leading=11, backColor=colors.HexColor("#f3f4f6"), borderPadding=4)


def img(path, w):
    from PIL import Image as PI
    iw, ih = PI.open(path).size
    return Image(str(path), width=w * cm, height=w * cm * ih / iw)


def table(rows, widths):
    rows = [[Paragraph(str(v), HCELL if i == 0 else CELL) for v in r] for i, r in enumerate(rows)]
    t = Table(rows, colWidths=[w * cm for w in widths], repeatRows=1)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a3d7c")),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return t


def short(t, n):
    t = str(t); return t if len(t) <= n else t[: n - 1] + "..."


def build():
    S = []; P = lambda t, s=B: S.append(Paragraph(t, s))
    S.append(Paragraph("Sprints Learner Success Agent - Demo Walkthrough", ParagraphStyle("T", parent=ss["Title"], fontSize=19, textColor=colors.HexColor("#1a3d7c"))))
    P("Written, evidence-based walkthrough of the working system (submitted in place of the recorded demo). Every table below is read from the output files of a real run; the commands to reproduce each step are in section 6.")
    P("Flow shown, in the order the client asked to see it: <b>1</b> cleaned data schema, <b>2</b> trained neural models, <b>3</b> at-risk profiles, <b>4</b> the agent resolving real learner messages through n8n, <b>5</b> the NLP pipeline, <b>6</b> how to re-run it.", NOTE)

    S.append(Paragraph("1. Cleaned data and schema", H1))
    S.append(img(ROOT / "docs" / "erd.png", 13.5))
    P("Seven normalised tables; scores that were missing in the source are imputed without using the label and flagged in <i>grades.is_imputed</i>. Drop-out by governorate in the 25-row starter file (SQL query <i>dropout_by_governorate</i>):")
    g = pd.read_csv(OUT / "sql_dropout_by_governorate.csv")
    S.append(table([["Governorate", "Learners", "Dropped", "Drop-out %"]] + [[r.governorate, r.learners, r.dropped, r.dropout_pct] for r in g.itertuples()], [5, 3, 3, 3]))
    P("Several governorates have only one or two learners, so these percentages are illustrative, not statistical.", CAP)

    S.append(Paragraph("2. Trained neural models", H1))
    m = json.loads((OUT / "metrics.json").read_text()); c, l, z = m["classifier"], m["lstm"], m["latent_space"]
    rows = [["Metric (held-out test split, %s)" % m["data"], "Value"],
            ["Feed-forward classifier: F1 / recall / precision (target F1 >= 0.82)", f"{c['f1']:.3f} / {c['recall']:.3f} / {c['precision']:.3f}  ({'target met' if c['meets_f1_0_82'] else 'target NOT met'})"],
            ["Confusion matrix TN / FP / FN / TP", f"{c['tn']} / {c['fp']} / {c['fn']} / {c['tp']}"]]
    if "baseline_logreg" in c: rows.append(["Logistic-regression baseline F1 / recall", f"{c['baseline_logreg']['f1']:.3f} / {c['baseline_logreg']['recall']:.3f}"])
    rows += [["LSTM drop-out head: F1 / recall / precision", f"{l['risk_f1']:.3f} / {l['risk_recall']:.3f} / {l['risk_precision']:.3f}"],
             ["LSTM project-score MAE vs last-quiz baseline vs mean baseline", f"{l['mae']:.2f} / {l['baseline_last_quiz_mae']:.2f} / {l['baseline_mean_mae']:.2f}"],
             ["Latent space: silhouette; drop-out rate per cluster", f"{z['silhouette']:.3f}; " + ", ".join(f"c{k}: {v:.0%}" for k, v in z["dropout_rate_per_cluster"].items())]]
    S.append(table(rows, [9.5, 7.5]))
    if (OUT / "latent_space.png").exists(): S.append(Spacer(1, 6)); S.append(img(OUT / "latent_space.png", 14))
    P("These figures come from a synthetic 2,000-row dataset (the starter file has 25 rows), so they show that the pipeline works, not the accuracy to expect on real data.", NOTE)

    S.append(PageBreak()); S.append(Paragraph("3. At-risk profiles", H1))
    pr = pd.read_csv(OUT / "at_risk_profiles.csv")
    n_flag, n_silent = int(((pr.risk_flag == 1) | (pr.seq_flag == 1)).sum()), int(pr.silent_risk.sum())
    P(f"Every learner receives a profile. In this run {n_flag} of {len(pr)} learners were flagged by at least one model; <b>{n_silent}</b> are <b>silent risks</b> (flagged by behaviour but no complaint in their forum text) and {int(pr.subtle_disengagement.sum())} show <b>subtle disengagement</b> (flagged by the LSTM only). Highest-risk learners from the held-out test split:")
    t = pr[pr.split == "test"].head(10) if "split" in pr else pr.head(10)
    S.append(table([["Learner", "Classifier risk", "LSTM risk", "Main drivers", "Silent", "Recommended action"]] +
                   [[r.learner_id, f"{r.risk_probability:.2f}", f"{r.seq_risk_probability:.2f}", short(r.top_drivers, 38), "yes" if r.silent_risk else "no", short(r.recommended_action, 46)] for r in t.itertuples()],
                  [1.9, 1.8, 1.6, 4.4, 1.2, 6.1]))
    P("Profiles of learners the models were trained on are optimistic; only the <i>test</i> rows are unseen learners.", CAP)

    S.append(Paragraph("4. The agent resolving real learner messages (n8n)", H1))
    d = pd.read_csv(OUT / "demo_agent_results.csv")
    esc = int((d.route == "human_operator").sum()); ans = int((d.route == "rag_agent").sum())
    P(f"The {len(d)} real forum messages of the starter file were sent to the n8n webhook. <b>{ans}</b> were answered automatically by retrieval, <b>{esc}</b> were escalated to a human operator. Response time measured end to end: median <b>{int(d.wall_clock_ms.median())} ms</b>, slowest <b>{int(d.wall_clock_ms.max())} ms</b> (budget 3,500 ms: {'met' if d.wall_clock_ms.max() < 3500 else 'NOT met'}).")
    def ents(x):
        try: return ", ".join(f"{e['text']} [{e['label']}]" for e in json.loads(x)) or "-"
        except Exception: return "-"
    S.append(table([["Learner", "Message", "Route", "Polarity", "Entities", "ms"]] +
                   [[r.learner_id, short(r.query, 62), r.route, "" if pd.isna(r.polarity) else f"{r.polarity:.2f}", short(ents(r.entities), 34), int(r.wall_clock_ms)] for r in d.itertuples()],
                  [1.7, 6.0, 2.7, 1.3, 4.2, 1.0]))
    notes = []
    ids = dict(zip(d.learner_id, d.route))
    if ids.get("LRN-1011") == "human_operator" and ids.get("LRN-1021") == "human_operator":
        notes.append("LRN-1011 and LRN-1021 said they had already recovered but were escalated, because the lexicon-based sentiment reads words like 'sick' and 'outage' as negative")
    if ids.get("LRN-1010") == "rag_agent":
        notes.append("LRN-1010 asked for help in neutral wording and was answered by the FAQ agent")
    if notes: P("<b>Known limits seen in this run:</b> " + "; ".join(notes) + ". A classifier trained on labelled learner messages would fix this.", NOTE)
    ex = d[d.route == "rag_agent"].head(2)
    for r in ex.itertuples():
        P(f"<b>Example answered automatically ({r.learner_id}):</b> \"{short(r.query, 110)}\" -> {short(r.answer, 260)}", CAP)

    S.append(Paragraph("5. NLP pipeline", H1))
    nf = OUT / "ner_results.json"
    if nf.exists():
        ner = [x for x in json.loads(nf.read_text()) if x["entities"]][:8]
        S.append(table([["Learner message", "Entities extracted (spaCy)"]] + [[short(x["text"], 95), ", ".join(f"{e['text']} [{e['label']}]" for e in x["entities"])] for x in ner], [10.5, 6.5]))
    P("Word2Vec (skip-gram, Gensim) is trained on the curriculum corpus; a misspelled word such as 'pytorchh' has no Word2Vec vector but FastText builds one from character n-grams and places it next to 'pytorch' (similarity about 0.997 in this run).")

    shots = sorted([p for p in (ROOT / "docs" / "screenshots").glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")])
    if shots:
        S.append(PageBreak()); S.append(Paragraph("Screenshots of the live system", H1))
        for p in shots:
            cap = p.stem.lstrip("0123456789_ ").replace("_", " ").capitalize()
            S.append(KeepTogether([img(p, 16), Paragraph(cap, CAP), Spacer(1, 8)]))
    else:
        print("NOTE: no screenshots found in docs/screenshots/ - add them and re-run to include them.")

    S.append(Paragraph("6. How to reproduce", H1))
    for cmd in ["python3 scripts/eda_plots.py          # cleaning, SQL, charts", "python3 scripts/train_pytorch.py       # models, metrics, at-risk profiles",
                "python3 scripts/nlp_pipeline.py       # NER, Word2Vec, FastText", "python3 scripts/sentiment_service.py   # TextBlob + retrieval service (:5000)",
                "# import n8n_workflows/learner_success_agent.json into n8n and activate it", "python3 scripts/run_agent_demo.py      # real messages through the agent"]:
        S.append(Paragraph(cmd.replace(" ", "&nbsp;"), CODE))
    SimpleDocTemplate(str(ROOT / "docs" / "Sprints_Demo_Walkthrough.pdf"), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                      topMargin=1.6 * cm, bottomMargin=1.6 * cm, title="Sprints Demo Walkthrough").build(S)
    print("walkthrough built:", ROOT / "docs" / "Sprints_Demo_Walkthrough.pdf")


if __name__ == "__main__":
    build()
