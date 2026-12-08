"""Small HTTP service that n8n calls (TextBlob can't run inside n8n itself).
  POST /analyze  {"query": "..."}  -> sentiment (TextBlob), entities (spaCy), escalation decision
  POST /retrieve {"query": "..."}  -> top FAQ answers (Word2Vec retrieval = the R in RAG)
Run: python3 scripts/sentiment_service.py   (listens on 0.0.0.0:5000)"""
import json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import nlp_pipeline as nlp_mod
from textblob import TextBlob

ROOT = Path(__file__).resolve().parents[1]
NER = nlp_mod.build_ner_pipeline()
_RAG = {}


def _rag():
    if not _RAG:
        from gensim.models import Word2Vec
        w2v = Word2Vec.load(str(ROOT / "models" / "word2vec.model"))
        faq, mat = nlp_mod.build_faq_index(w2v.wv)
        _RAG.update(wv=w2v.wv, faq=faq, mat=mat)
    return _RAG


def analyze(query: str) -> dict:
    """Deliberative routing: combine polarity AND distress phrases before choosing a queue."""
    t0 = time.perf_counter()
    blob = TextBlob(query)
    pol, subj = float(blob.sentiment.polarity), float(blob.sentiment.subjectivity)
    reasons = nlp_mod.escalation_reasons(query, pol)
    escalate = bool(reasons)
    return {"polarity": round(pol, 3), "subjectivity": round(subj, 3),
            "label": "negative" if pol < -0.05 else "positive" if pol > 0.05 else "neutral",
            "escalate": escalate, "route": "human_operator" if escalate else "rag_agent",
            "reason": "; ".join(reasons) or "no escalation signal",
            "entities": nlp_mod.extract_entities(NER, query),
            "processing_ms": round((time.perf_counter() - t0) * 1000, 1)}


def retrieve(query: str, k: int = 2) -> dict:
    r = _rag()
    return {"results": nlp_mod.retrieve(r["wv"], r["faq"], r["mat"], query, k)}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj).encode(); self.send_response(code)
        self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)

    def do_POST(self):
        try:
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            q = str(data.get("query", "")).strip()
            if not q: return self._send(400, {"error": "query is required"})
            if self.path == "/analyze": return self._send(200, analyze(q))
            if self.path == "/retrieve": return self._send(200, retrieve(q))
            self._send(404, {"error": "unknown path"})
        except Exception as e:                       # keep the agent alive and tell n8n what happened
            self._send(500, {"error": str(e)})

    def do_GET(self):
        self._send(200, {"status": "ok"})

    def log_message(self, *a): pass


if __name__ == "__main__":
    print("listening on :5000"); ThreadingHTTPServer(("0.0.0.0", 5000), Handler).serve_forever()
