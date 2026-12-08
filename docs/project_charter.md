# Project Charter - Sprints Learner Success Agent

**Problem.** Sprints cannot manually spot which AI Pioneers learners are about to drop out, and the support desk is flooded with repetitive curriculum questions that delay urgent cases.

**Stakeholders and brief.** Tarek Mahmoud (Lead AI Researcher) and Salma Youssef (Technical Support PM). Manual triage no longer scales; success = one unified agent that proactively flags disengaged learners from behavioural data and automatically resolves curriculum questions. Main fear: silent drop-outs slipping under the radar - if sequential tracking misses subtle signs of disengagement, learners fall through the cracks before anyone can intervene. Hard constraints: fit the existing Python + PyTorch ecosystem; two weeks. Demo: live, showing the cleaned data schema, the trained neural models accurately flagging at-risk profiles, and the NLP pipeline resolving real curriculum queries.

**Scope.** S1: SQL schema + queries, pandas cleaning/imputation, Matplotlib trends. S2: PyTorch feed-forward risk classifier. S3: multi-task PyTorch LSTM on the 5-week quiz sequence (project score + sequential drop-out risk) + latent-space clusters. Profiles: per-learner risk score, drivers and a silent-risk flag. S4: spaCy NER, Gensim Word2Vec (vs FastText), n8n webhook workflow with TextBlob sentiment routing (RAG backbone).

**Success criteria.** Test F1 >= 0.82 with high recall on High Risk; n8n request -> sentiment -> routing < 3.5 s; modular code (DB / models / NLP separated); report, 8-10 slide deck, 3-5 min demo.

**Risks.** (1) Starter file has 25 rows vs 2,000 described -> synthetic data used for development, labelled as such. (2) Label leakage through imputation -> label-free imputation, train-only statistics. (3) TextBlob is Python-only -> served via a small HTTP service called from n8n. (4) Latency depends on hardware -> measured in the demo.

**Assumptions.** The 25-row file is representative in schema; a distress phrase, strongly negative polarity, or mildly negative polarity in a statement (not a question) warrants human escalation; the FAQ is the knowledge base for RAG retrieval.
