"""Live demo: send the REAL learner forum messages to the agent and print how each one is resolved.
  python3 scripts/run_agent_demo.py                 # through n8n  (http://localhost:5678/webhook/learner-query)
  python3 scripts/run_agent_demo.py --test          # use the n8n test URL (/webhook-test/) while the workflow is not activated
  python3 scripts/run_agent_demo.py --direct        # skip n8n, call the Python service on :5000 (debugging)
Saves outputs/demo_agent_results.csv (route, polarity, entities, answer, latency)."""
import argparse, csv, json, sys, time, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from data_prep import load_raw

ROOT = Path(__file__).resolve().parents[1]


def post(url, payload, timeout=10):
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "sprints_learner_data.csv"))
    ap.add_argument("--direct", action="store_true"); ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    df = load_raw(a.data)
    rows = [r for r in df.to_dict("records") if r["forum_feedback_text"].strip()]
    base = "http://localhost:5678/webhook-test/learner-query" if a.test else "http://localhost:5678/webhook/learner-query"
    out, worst = [], 0.0
    for r in rows:
        q = r["forum_feedback_text"]; t0 = time.perf_counter()
        if a.direct:
            an = post("http://localhost:5000/analyze", {"query": q})
            res = {**an, "latency_ms": an["processing_ms"]}
            if not an["escalate"]:
                ans = post("http://localhost:5000/retrieve", {"query": q})["results"][0]; res["answer"] = ans["answer"]
        else:
            res = post(base, {"learner_id": r["learner_id"], "query": q})
        wall = (time.perf_counter() - t0) * 1000; worst = max(worst, wall)
        out.append({"learner_id": r["learner_id"], "query": q, "route": res.get("route"), "polarity": res.get("sentiment", res.get("polarity")),
                    "entities": json.dumps(res.get("entities", [])), "answer": res.get("answer", res.get("message", "")),
                    "workflow_latency_ms": res.get("latency_ms"), "wall_clock_ms": round(wall)})
        print(f"{r['learner_id']} -> {res.get('route'):15s} {wall:6.0f} ms | {q[:70]}")
    (ROOT / "outputs").mkdir(exist_ok=True)
    with open(ROOT / "outputs" / "demo_agent_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    esc = sum(o["route"] == "human_operator" for o in out)
    print(f"\n{len(out)} queries | {esc} escalated to a human | {len(out) - esc} answered by RAG | slowest {worst:.0f} ms "
          f"({'within' if worst < 3500 else 'OVER'} the 3.5 s budget)")


if __name__ == "__main__":
    main()
