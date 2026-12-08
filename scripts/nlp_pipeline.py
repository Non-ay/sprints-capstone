"""Sprint 4 NLP: preprocessing, spaCy NER (MODULE + DATE), Word2Vec / FastText, FAQ retrieval for RAG.
No database or PyTorch code here. Needs: spacy, gensim, numpy."""
from __future__ import annotations
import json, re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STOP = set("the a an is are was were to of and in on for with it this that i we you my our be as at by or from can how what when where do does".split())
MODULES = ["PyTorch", "SQL", "pandas", "Matplotlib", "NumPy", "LSTM", "gradient descent", "n8n", "spaCy", "NLTK", "Gensim",
           "Word2Vec", "FastText", "TextBlob", "supervised learning", "deep learning", "RAG", "Jupyter", "Docker",
           "generative AI", "forget gate", "PyTorch tensors", "SQL joins", "SQL Advanced joins", "Matplotlib viz"]
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
          "january", "february", "march", "april", "june", "july", "august", "september", "october", "november", "december"]
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


# ---------- shared escalation vocabulary (used by the n8n service AND the at-risk profiles) ----------
DISTRESS = ["quit", "quitting", "drop out", "dropping out", "give up", "worst", "lost my", "completely lost", "i am lost",
            "cannot continue", "can't continue", "i'm lost", "im lost", "can't keep up", "cannot keep up", "too fast", "not for me",
            "isn't for me", "is not for me"]


def has_distress(text: str) -> list[str]:
    t = (text or "").lower().replace("\u2019", "'")
    return [p for p in DISTRESS if p in t]


STRONG_NEG, MILD_NEG = -0.3, -0.1          # TextBlob polarity thresholds
QUESTION_STARTS = ("where", "when", "how", "what", "which", "who", "why", "can ", "could ", "is ", "are ", "do ", "does ",
                   "did ", "will ", "should ", "explain", "please explain")


def is_question(text: str) -> bool:
    t = (text or "").strip().lower()
    return "?" in t or t.startswith(QUESTION_STARTS)


def escalation_reasons(text: str, polarity: float) -> list[str]:
    """Deliberative routing: weigh several signals instead of one threshold.
    TextBlob gives short technical QUESTIONS small negative scores (e.g. -0.125 for a plain
    'where is the submission link' question), so a mild negative score only escalates for statements."""
    reasons = []
    hits = has_distress(text)
    if hits: reasons.append("distress phrase: " + ", ".join(hits))
    if polarity <= STRONG_NEG: reasons.append(f"strongly negative polarity {polarity:.2f}")
    elif polarity <= MILD_NEG and not is_question(text): reasons.append(f"negative polarity {polarity:.2f} in a statement")
    return reasons


# ---------- preprocessing ----------
def preprocess_text(text: str, remove_stop: bool = True) -> list[str]:
    toks = re.findall(r"[a-zA-Z0-9_+#]+", text.lower())
    return [t for t in toks if not (remove_stop and t in STOP)]


# ---------- NER ----------
def build_ner_pipeline():
    """Rule-based spaCy pipeline (works offline with spacy.blank): MODULE and DATE entities."""
    import spacy
    nlp = spacy.blank("en")
    ruler = nlp.add_pipe("entity_ruler")
    patterns = [{"label": "MODULE", "pattern": [{"LOWER": w.lower()} for w in m.split()]} for m in MODULES]
    day = {"TEXT": {"REGEX": r"^\d{1,2}(st|nd|rd|th)?$"}}
    patterns += [
        {"label": "DATE", "pattern": [{"LOWER": {"IN": MONTHS}}, day]},
        {"label": "DATE", "pattern": [day, {"LOWER": {"IN": MONTHS}}]},
        {"label": "DATE", "pattern": [{"LOWER": "the"}, {"TEXT": {"REGEX": r"^\d{1,2}(st|nd|rd|th)$"}}]},
        {"label": "DATE", "pattern": [{"LOWER": {"IN": ["last", "next", "this"]}}, {"LOWER": {"IN": WEEKDAYS + ["week", "month"]}}]},
        {"label": "DATE", "pattern": [{"LOWER": "week"}, {"IS_DIGIT": True}]},
    ]
    ruler.add_patterns(patterns)
    return nlp


def extract_entities(nlp, text: str) -> list[dict]:
    doc = nlp(text)
    return [{"text": e.text, "label": e.label_} for e in doc.ents]


# ---------- embeddings ----------
def load_corpus(path=ROOT / "data" / "curriculum_corpus.txt", extra_texts=()):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [preprocess_text(l) for l in list(lines) + list(extra_texts) if l.strip()]


def train_word2vec(sentences, vector_size=100, window=5, epochs=200, seed=42):
    from gensim.models import Word2Vec
    return Word2Vec(sentences, vector_size=vector_size, window=window, min_count=1, sg=1,
                    epochs=epochs, seed=seed, workers=1)


def train_fasttext(sentences, vector_size=100, window=5, epochs=200, seed=42):
    from gensim.models import FastText
    return FastText(sentences, vector_size=vector_size, window=window, min_count=1, sg=1,
                    min_n=3, max_n=5, epochs=epochs, seed=seed, workers=1)


def save_embeddings(w2v, model_path=ROOT / "models" / "word2vec.model", bin_path=ROOT / "data" / "processed_embeddings.bin"):
    w2v.save(str(model_path)); w2v.wv.save_word2vec_format(str(bin_path), binary=True)


def oov_demo(w2v, ft, word="pytorchh"):
    """Word2Vec cannot embed an unseen/misspelled word; FastText builds it from character n-grams."""
    return {"word": word, "in_word2vec": word in w2v.wv.key_to_index, "in_fasttext_vocab": word in ft.wv.key_to_index,
            "fasttext_can_embed": True, "fasttext_nearest": ft.wv.most_similar(word, topn=3)}


# ---------- RAG retrieval ----------
def sentence_vector(wv, tokens):
    vecs = [wv[t] for t in tokens if t in wv.key_to_index]
    return np.mean(vecs, axis=0) if vecs else np.zeros(wv.vector_size)


def build_faq_index(wv, faq_path=ROOT / "data" / "curriculum_faq.json"):
    faq = json.loads(Path(faq_path).read_text(encoding="utf-8"))
    mat = np.stack([sentence_vector(wv, preprocess_text(f["q"] + " " + f["a"])) for f in faq])
    return faq, mat


def retrieve(wv, faq, mat, query: str, top_k: int = 2) -> list[dict]:
    q = sentence_vector(wv, preprocess_text(query))
    sims = mat @ q / (np.linalg.norm(mat, axis=1) * (np.linalg.norm(q) + 1e-9) + 1e-9)
    return [{"question": faq[i]["q"], "answer": faq[i]["a"], "score": float(sims[i])} for i in np.argsort(-sims)[:top_k]]


def main():
    """Train + save everything: python3 scripts/nlp_pipeline.py"""
    from data_prep import load_raw          # safe CSV loader (two source rows have an extra empty field)
    feedback = [t for t in load_raw(str(ROOT / "data" / "sprints_learner_data.csv"))["forum_feedback_text"] if t]
    sents = load_corpus(extra_texts=feedback)
    w2v, ft = train_word2vec(sents), train_fasttext(sents)
    (ROOT / "models").mkdir(exist_ok=True); save_embeddings(w2v)
    nlp = build_ner_pipeline()
    ner = [{"text": t, "entities": extract_entities(nlp, t)} for t in feedback]
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "outputs" / "ner_results.json").write_text(json.dumps(ner, indent=2))
    print("w2v nearest to 'lstm':", w2v.wv.most_similar("lstm", topn=3))
    print(oov_demo(w2v, ft)); print(ner[0])


if __name__ == "__main__":
    main()
