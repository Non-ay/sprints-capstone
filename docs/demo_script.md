# Live demo script (target 4-5 minutes, record as .mp4)
Order follows what the client asked to see: **cleaned data schema -> trained neural models flagging at-risk profiles -> NLP pipeline resolving real curriculum queries.**
Before recording: `docker compose up` (n8n + service), import and ACTIVATE `n8n_workflows/learner_success_agent.json`, and run `python3 scripts/train_pytorch.py` and `python3 scripts/nlp_pipeline.py` once.

| Time | Show | Say |
|---|---|---|
| 0:00-0:25 | README + repo tree | Problem: overwhelmed desk + silent drop-outs. Two layers: batch (risk) and real-time (support agent). Python + PyTorch + n8n. |
| 0:25-1:25 | `python3 scripts/eda_plots.py`; open `database/setup_and_queries.sql` and `docs/erd.png`; show `outputs/sql_dropout_by_governorate.csv` | Cleaned, normalised schema (7 tables). Missing scores imputed without label leakage and flagged. |
| 1:25-2:40 | `python3 scripts/train_pytorch.py`; open `outputs/at_risk_profiles.csv` (sort by risk_probability); show `metrics.json`, `latent_space.png` | Two neural models: the feed-forward classifier and the LSTM that tracks the weekly sequence. Each learner gets a profile with drivers. Show `subtle_disengagement = 1`: flagged by the LSTM only. **Point at `silent_risk = 1` rows: flagged by behaviour although they never complained.** |
| 2:40-4:10 | `python3 scripts/run_agent_demo.py` while n8n is open; show the n8n execution view and one escalated and one answered response | Real forum questions are resolved by retrieval; negative or distress messages are escalated to a human; show latency vs 3.5 s. |
| 4:10-4:40 | Results/limitations slide | Honest limits (25 real rows, synthetic data for development) and next steps. |

If the workflow is not activated, use `python3 scripts/run_agent_demo.py --test` with "Execute workflow" clicked in n8n. For debugging without n8n: `--direct`.
