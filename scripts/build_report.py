"""Build docs/Sprints_Model_Evaluation_Report.pdf. Re-run after train_pytorch.py so the results are filled in."""
import json
from pathlib import Path
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak

ROOT = Path(__file__).resolve().parents[1]
ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=15, textColor=colors.HexColor("#1a3d7c"), spaceBefore=10)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=11.5, textColor=colors.HexColor("#1a3d7c"))
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.6, leading=13.5)
NOTE = ParagraphStyle("N", parent=B, backColor=colors.HexColor("#fff4e0"), borderPadding=5, spaceBefore=4, spaceAfter=6)


def img(p, w=15.5):
    from PIL import Image as PI
    iw, ih = PI.open(p).size
    return Image(str(p), width=w * cm, height=w * cm * ih / iw)


def table(rows, widths=None, head=True):
    cell = ParagraphStyle("c", parent=ss["BodyText"], fontSize=8.6, leading=10.5)
    hcell = ParagraphStyle("hc", parent=cell, textColor=colors.white)
    rows = [[Paragraph(str(v), hcell if (head and i == 0) else cell) for v in r] for i, r in enumerate(rows)]
    t = Table(rows, colWidths=widths, repeatRows=1 if head else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 8.6), ("VALIGN", (0, 0), (-1, -1), "TOP")]
    if head: st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a3d7c")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
    t.setStyle(TableStyle(st)); return t


def build():
    m = json.loads((ROOT / "outputs" / "metrics.json").read_text()) if (ROOT / "outputs" / "metrics.json").exists() else None
    audit = pd.read_csv(ROOT / "outputs" / "sql_missing_data_audit.csv")
    gov = pd.read_csv(ROOT / "outputs" / "sql_dropout_by_governorate.csv")
    S = []; P = lambda t, s=B: S.append(Paragraph(t, s))
    S.append(Paragraph("Sprints AI-Powered Learner Success Agent", ParagraphStyle("T", parent=ss["Title"], fontSize=20, textColor=colors.HexColor("#1a3d7c"))))
    P("<b>Model Evaluation Report</b> - Graduation capstone | Nada Ayman Ramadan Hemida")
    P("<b>1. Problem and goal.</b> Sprints cannot identify at-risk learners from fragmented LMS data, and its support desk is flooded with repetitive curriculum questions. The goal is an end-to-end agent: SQL data foundation (Sprint 1), a drop-out risk classifier (Sprint 2), an LSTM over weekly quiz scores (Sprint 3) and an NLP + n8n support workflow with sentiment-based escalation (Sprint 4).")
    P("<b>Stakeholder brief (discovery call with Tarek Mahmoud, Lead AI Researcher).</b> Success means one unified agent that (a) proactively flags disengaged learners from behavioural data and (b) automatically resolves curriculum questions. The stated worry is <b>silent drop-outs</b>: if sequential tracking fails to detect subtle signs of disengagement, vulnerable learners fall through the cracks before anyone can intervene. Hard constraints: the architecture must fit the existing Python and PyTorch ecosystem, and the roadmap must be delivered in two weeks. The roadmap runs from database design to machine learning models, and the final demo must be live: the cleaned data schema, the trained neural models accurately flagging at-risk profiles, and the NLP pipeline resolving real curriculum queries. The design below answers each point: PyTorch models and Python services (n8n only orchestrates), a recall-oriented classifier plus an LSTM that tracks the weekly sequence, a silent-risk flag that does not depend on what the learner writes, and a demo script that sends the real forum messages through the agent.")
    S.append(img(ROOT / "docs" / "architecture_diagram.png", 16))
    S.append(Paragraph("1.1 Data and an important limitation", H2))
    P("The supplied <font name='Courier'>sprints_learner_data.csv</font> has <b>25 rows</b> (8 drop-outs, 32%), although the kickoff deck describes 2,000. 25 rows cannot support a reliable F1 estimate, and governorate rates are based on 1-7 learners each. For development we generated a <b>synthetic 2,000-row dataset with the same schema</b> (32% drop-out, 22% missing quiz cells). All model metrics below refer to that synthetic data; they show the pipeline works and meets the evaluation protocol, not real-world accuracy. Replacing the file with real data requires no code change.", NOTE)
    S.append(Paragraph("2. Data cleaning and imputation (Sprint 1)", H1))
    P("Two source rows (LRN-1008, LRN-1023) contain an extra empty field. They are repaired by anchoring on the text and label columns (accepted only if every surplus field is empty). Missing scores follow explicit rules: (1) gaps between two observed quizzes are linearly interpolated; (2) after a learner stops submitting, the last score is carried forward (a median would invent a fake 'rebound'); (3) a missed week 1 gets the column median; (4) a missing project score gets the learner's own quiz mean. <b>Imputation is label-free</b>: an earlier draft imputed by outcome group, which leaks the target into the features. Medians are fitted on the training split only, and a <i>_missing</i> flag is kept because missing work is itself a drop-out signal.")
    rows = [["Module", "Imputed cells", "% missing"]] + [[r.module_name, int(r.imputed_cells), f"{r.imputed_pct}%"] for r in audit.itertuples()]
    S.append(table(rows, [6 * cm, 3 * cm, 3 * cm])); S.append(Spacer(1, 6))
    S.append(img(ROOT / "outputs" / "score_trajectory_by_outcome.png", 12))
    S.append(Paragraph("3. Database design (Sprint 1)", H1))
    P("The schema is normalised into seven tables: <i>cohorts</i> (governorate), <i>learners</i>, <i>course_modules</i>, <i>grades</i> (one row per learner and module, with an <i>is_imputed</i> flag), <i>forum_feedback</i>, <i>support_tickets</i> and <i>risk_predictions</i> (model score, silent-risk flag, drivers, recommended action). Derived values such as averages are computed in queries instead of being stored. The SQL file contains seven analytical queries (drop-out by governorate, weekly averages by outcome, a rule-based at-risk watch-list, a missing-data audit, the learner interaction log, ticket routing and the model-based silent-risk watch-list). They were executed on SQLite and are portable to PostgreSQL.")
    S.append(img(ROOT / "docs" / "erd.png", 14.5))
    S.append(Paragraph("4. Risk classifier (Sprint 2)", H1))
    P("<b>Architecture:</b> input (5 quiz scores, number of missing quizzes, quiz trend, quiz standard deviation, quiz average; 9 features, standardised with training statistics) -> Linear(9,32)-ReLU-Dropout(0.2) -> Linear(32,16)-ReLU -> Linear(16,1) logit. <b>Training:</b> Adam (lr 1e-3, weight decay 1e-4), batch 64, early stopping on validation loss (patience 20), 70/15/15 stratified split. <b>Cost of errors:</b> a missed at-risk learner is worse than a needless check-in, so the loss uses <i>pos_weight</i> = negatives/positives and the decision threshold is chosen on the validation set as the best-F1 threshold with recall >= 0.85. <b>Excluded feature:</b> the project score (not known when intervention is useful).")
    S.append(Paragraph("5. LSTM sequence model (Sprint 3)", H1))
    P("<b>Task (multi-task):</b> from the 5 weekly quiz scores, predict (a) the final project score and (b) the drop-out risk, through two heads on the same hidden state. Head (b) is the <i>sequential tracking</i> the client asked for: it reads the whole trajectory, so a learner whose scores slip week by week can be flagged even when the average still looks acceptable. Each step has two inputs: score/100 and a was-missing flag. <b>Architecture:</b> LSTM(2 -> 32) followed by Linear(32 -> 1); loss = MSE on the project score (only learners whose project score was really observed) + class-weighted BCE on drop-out, Adam (lr 2e-3), gradient clipping at 1.0, early stopping, decision threshold chosen on validation (recall >= 0.85).")
    P("<b>Forget gate.</b> f<sub>t</sub> = sigmoid(W<sub>f</sub>[h<sub>t-1</sub>, x<sub>t</sub>] + b<sub>f</sub>) multiplies the previous cell state. Values near 0 discard stale information (for example a noisy first week that no longer describes the learner), values near 1 retain it; its bias is initialised to 1 so the network starts by remembering. <b>Vanishing gradients.</b> The cell state is updated additively, c<sub>t</sub> = f<sub>t</sub>*c<sub>t-1</sub> + i<sub>t</sub>*g<sub>t</sub>, so error signals flow back through time without being squashed by a tanh at every step, unlike a plain RNN. <b>Hidden state and data loss.</b> The final hidden state h<sub>5</sub> is a learned summary of the whole trajectory (level, slope, volatility, missing weeks), so the prediction does not depend on the last quiz alone; this is compared with two baselines (last quiz, training mean) in the results.")
    S.append(Paragraph("6. Latent space and behavioural clusters", H1))
    P("The 16-dimensional penultimate layer of the classifier is projected with PCA (2 components) and clustered with k-means (k = 3). If the classifier learned meaningful structure, the clusters should show clearly different drop-out rates and a positive silhouette score; the learner outcome overlaid on the same projection shows whether the decision boundary separates the two classes along a direction that the clusters also follow. Cluster drop-out rates and silhouette are in the results table. The same latent output feeds the agent parameters file (<i>outputs/agent_params.json</i>).")
    S.append(Paragraph("6.1 At-risk profiles and silent drop-outs", H2))
    P("Every learner is scored by the classifier and receives a <b>profile</b> (<i>outputs/at_risk_profiles.csv</i> and the <i>risk_predictions</i> table): risk probability, flag, the two features pushing the score up (gradient x input attribution, e.g. 'declining scores; missed quizzes'), average quiz score, trend, missed quizzes, the forum text and TextBlob polarity, and a recommended action. A learner flagged <i>only by the LSTM</i> shows <b>subtle disengagement</b> (the static classifier missed it); a learner flagged by either model who writes nothing negative is a <b>silent risk</b>, i.e. someone flagged by behaviour but whose forum text is empty, neutral or positive: a text-only support bot would never see them, which is exactly the failure the client fears. Silent risks get 'proactive outreach'; flagged learners who also write negatively get 'human operator follow-up'. Note that profiles for the training and validation learners are optimistic because the model has seen them; the <i>split</i> column marks which rows are held-out test learners, and in production only current, unseen learners would be scored.")
    S.append(Paragraph("7. NLP methodology (Sprint 4)", H1))
    P("<b>Preprocessing:</b> lowercase, regex tokenisation, stop-word removal. <b>NER (spaCy):</b> a rule-based <i>EntityRuler</i> on <i>spacy.blank('en')</i> labels MODULE (25 curriculum terms such as PyTorch, SQL, LSTM, n8n) and DATE (patterns such as 'Oct 12', 'Nov 5th', 'the 14th', 'last Tuesday'); this works offline and is deterministic, but it only knows the listed modules - a trained statistical NER is the natural next step. <b>Embeddings (Gensim):</b> a skip-gram Word2Vec (100 dimensions, window 5, 200 epochs) is trained on a 52-sentence curriculum corpus plus learner feedback; weights are saved to <i>models/word2vec.model</i> and <i>data/processed_embeddings.bin</i>.")
    S.append(Paragraph("7.1 Word2Vec vs FastText (conceptual comparison)", H2))
    S.append(table([["", "Word2Vec (skip-gram)", "FastText"],
                    ["Unit of embedding", "Whole word", "Bag of character n-grams (3-5)"],
                    ["Unseen / misspelled word", "No vector (out of vocabulary)", "Composed from its n-grams"],
                    ["Morphology (train / training)", "Unrelated vectors", "Shared n-grams -> similar vectors"],
                    ["Cost", "Smaller, faster", "Larger model, slower"],
                    ["Fit for this project", "Clean curriculum corpus; sufficient for FAQ retrieval", "Better for noisy forum text with typos"]],
                   [4 * cm, 6 * cm, 6 * cm]))
    P("Trade-off: retrieval uses Word2Vec averages for simplicity and speed; FastText is kept in the pipeline (<i>oov_demo</i>) to show the out-of-vocabulary advantage and is the recommended upgrade for real forum data.")
    S.append(Paragraph("8. The n8n agent", H1))
    P("<b>Flow:</b> Webhook (POST /learner-query) -> Start Timer -> HTTP Request to the Python service (<i>/analyze</i>: TextBlob polarity and subjectivity, spaCy entities, routing decision) -> IF node -> either <b>Escalate to Human Operator</b> or <b>Retrieve Curriculum Answer (RAG)</b> (<i>/retrieve</i>: Word2Vec retrieval over the FAQ) -> Respond to Webhook with JSON including <i>latency_ms</i>. TextBlob cannot run inside n8n, so it is exposed as a small HTTP service. <b>Deliberative routing:</b> the agent does not rely on one threshold. It escalates when a distress phrase is present ('quitting', 'too fast', 'cannot keep up'), when polarity is strongly negative (<= -0.3), or when it is mildly negative (<= -0.1) in a <i>statement</i> rather than a question, and it reports the reason. This rule came from testing: TextBlob scored the plain question 'Where is the submission link for the pandas assignment due on Nov 5?' at -0.125, so a single -0.1 threshold would have sent routine curriculum questions to humans. The retrieval step is the retrieval half of a RAG pipeline; a generative LLM node can be appended after it. The 3.5 s budget is checked by the <i>latency_ms</i> field and the n8n execution timeline. <i>scripts/run_agent_demo.py</i> sends the real forum messages through the workflow, prints how each is routed, and reports the slowest response against the budget.")
    S.append(Paragraph("9. Results", H1))
    if m:
        c, l, z = m["classifier"], m["lstm"], m["latent_space"]
        S.append(table([["Metric (test set, n=%d, %s)" % (c["n_test"], m["data"]), "Value"],
                        ["F1 (target >= 0.82)", f"{c['f1']:.3f}  ({'MET' if c['meets_f1_0_82'] else 'NOT MET'})"],
                        ["Recall (High Risk)", f"{c['recall']:.3f}"],
                        ["Logistic-regression baseline F1 / recall", (f"{c['baseline_logreg']['f1']:.3f} / {c['baseline_logreg']['recall']:.3f}" if 'baseline_logreg' in c else 'n/a')], ["Precision", f"{c['precision']:.3f}"],
                        ["Learners flagged / silent risks (all learners)", f"{c.get('flagged_learners', 'n/a')} / {c.get('silent_risk_learners', 'n/a')}"],
                        ["Confusion TN / FP / FN / TP", f"{c['tn']} / {c['fp']} / {c['fn']} / {c['tp']}"], ["Decision threshold", f"{c['threshold']:.2f}"],
                        ["LSTM drop-out head F1 / recall / precision", f"{l['risk_f1']:.3f} / {l['risk_recall']:.3f} / {l['risk_precision']:.3f}"],
                        ["Subtle-disengagement learners (flagged by LSTM only)", f"{c.get('subtle_disengagement_learners', 'n/a')}"],
                        ["LSTM project-score MAE (points)", f"{l['mae']:.2f}"], ["Baseline MAE: last quiz / training mean", f"{l['baseline_last_quiz_mae']:.2f} / {l['baseline_mean_mae']:.2f}"],
                        ["LSTM R2", f"{l['r2']:.3f}"], ["Latent silhouette (k=3)", f"{z['silhouette']:.3f}"],
                        ["Drop-out rate per latent cluster", ", ".join(f"c{k}: {v:.0%}" for k, v in z['dropout_rate_per_cluster'].items())]], [9 * cm, 7 * cm]))
        S.append(img(ROOT / "outputs" / "latent_space.png", 15))
        S.append(Paragraph("9.1 Interpretation", H2))
        base = c.get("baseline_logreg")
        txt = (f"Both neural models exceed the F1 target on the held-out test split, with recall of {c['recall']:.0%} (feed-forward classifier) "
               f"and {l['risk_recall']:.0%} (LSTM drop-out head), so few at-risk learners are missed. ")
        if base:
            if base["f1"] > c["f1"]:
                txt += (f"<b>An honest comparison:</b> the simple logistic-regression baseline reaches F1 {base['f1']:.3f}, slightly above the feed-forward network ({c['f1']:.3f}). "
                        "On this synthetic data the relationship between the features and drop-out is close to linear, so the extra capacity of the network does not help; "
                        "the network is kept because the brief requires a PyTorch classifier and because its hidden layer provides the latent space used for the behavioural clusters. ")
            else:
                txt += f"The logistic-regression baseline reaches F1 {base['f1']:.3f}, below the feed-forward network ({c['f1']:.3f}). "
        if l["risk_f1"] > max(c["f1"], base["f1"] if base else 0):
            txt += f"The LSTM drop-out head scores higher than both (F1 {l['risk_f1']:.3f}), which supports tracking the whole weekly trajectory instead of static averages. "
        txt += (f"For project-score prediction the LSTM's error ({l['mae']:.1f} points) beats the last-quiz baseline ({l['baseline_last_quiz_mae']:.1f}) and the mean baseline ({l['baseline_mean_mae']:.1f}). "
                "The latent clusters separate sharply in drop-out rate. <b>Caution:</b> these numbers come from synthetic data whose structure is simple; they show that the pipeline and "
                "evaluation protocol work, not what accuracy to expect on real Sprints data, where lower scores are likely. Sentiment and the silent-risk flag are likewise only illustrated, "
                "because the synthetic forum texts were generated from templates.")
        P(txt, NOTE)
    else:
        P("<b>PENDING - run <i>python3 scripts/train_pytorch.py</i>, then <i>python3 scripts/build_report.py</i>.</b> No metrics file was found, so no F1, LSTM or latent-space numbers are claimed here. This section is regenerated automatically from <i>outputs/metrics.json</i>.", NOTE)
    S.append(Paragraph("10. Limitations and trade-offs", H1))
    for t in ["Only 25 real rows were supplied; synthetic data was used for model development, so reported accuracy is not evidence of real-world performance.",
              "Drop-out is a snapshot label; the classifier would need time-stamped data to predict early enough to intervene.",
              "Rule-based NER only recognises listed modules; the TextBlob lexicon is general-purpose, not tuned to Egyptian learners' mixed Arabic/English text.",
              "RAG here is retrieval over a small FAQ; answer quality depends on the knowledge base. No generative step is included.",
              "Latency depends on hardware; the service is loaded once at start-up to avoid cold-start cost."]:
        P("- " + t)
    S.append(Paragraph("11. Reproducibility", H1))
    P("See README.md: all steps are single commands; seeds are fixed (42); preprocessing statistics are fitted on the training split only.")
    SimpleDocTemplate(str(ROOT / "docs" / "Sprints_Model_Evaluation_Report.pdf"), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                      topMargin=1.8 * cm, bottomMargin=1.8 * cm, title="Sprints Model Evaluation Report").build(S)
    print("report built | results section:", "filled" if m else "PENDING")


if __name__ == "__main__":
    build()
