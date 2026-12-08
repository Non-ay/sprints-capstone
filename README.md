# Sprints AI-Powered Learner Success Agent - Capstone

Author: Nada Ayman Ramadan Hemida

## Quick start
```bash
pip install -r requirements.txt
python3 -m spacy download en_core_web_sm        # optional; the NER pipeline is rule-based and works without it
python3 scripts/eda_plots.py                    # Sprint 1: cleaning, SQL, charts      -> outputs/
python3 scripts/synthetic_data.py               # 2,000-row SYNTHETIC dataset (starter has 25 rows)
python3 scripts/train_pytorch.py                # Sprints 2-3: models, metrics, latent space, AT-RISK PROFILES -> models/, outputs/
python3 scripts/nlp_pipeline.py                 # Sprint 4: NER + Word2Vec + embeddings -> models/word2vec.model
python3 scripts/sentiment_service.py            # TextBlob + retrieval service on :5000
python3 scripts/run_agent_demo.py               # send the real forum messages through the n8n agent (--direct to skip n8n)
# n8n: docker compose up -> http://localhost:5678 -> import n8n_workflows/learner_success_agent.json
python3 scripts/make_diagrams.py && python3 scripts/build_report.py   # diagrams + PDF report (reads outputs/metrics.json)
```

## Layout
`data/` datasets, corpus, FAQ, embeddings - `database/` SQL + ERD - `models/` trained weights - `notebooks/` 01-03 - `n8n_workflows/` workflow export - `docs/` charter, report, deck, diagrams, demo script - `scripts/` modular code (`data_prep`, `db_connection`, `models`, `train_pytorch`, `nlp_pipeline`, `sentiment_service`).

## Honest notes
* The starter CSV has 25 rows; the brief mentions 2,000. A synthetic file with the same schema is provided for development. Metrics on synthetic data demonstrate the pipeline, not real-world accuracy.
* `outputs/at_risk_profiles.csv`, `models/*.pth`, `word2vec.model` and `outputs/metrics.json` are produced by running the scripts above (they need torch, gensim, spaCy and TextBlob).

## Demo evidence (written walkthrough instead of a recorded video)
`docs/Sprints_Demo_Walkthrough.pdf` documents the working system end to end - cleaned schema, trained models, at-risk profiles, the n8n agent resolving the real forum messages with measured latency, and the NLP pipeline - using the output files of a real run (`outputs/`). Screenshots of the live n8n workflow and its executions are in `docs/screenshots/`. Rebuild it with `python3 scripts/build_walkthrough.py`.
