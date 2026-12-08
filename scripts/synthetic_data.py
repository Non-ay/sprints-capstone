"""Generate a SYNTHETIC 2,000-row dataset with the same schema as the 25-row starter file.
The starter brief mentions 2,000 rows but only 25 were provided. This file is clearly synthetic:
use it for developing/testing the pipeline; replace with the real file if Sprints supplies it.
Usage: python3 scripts/synthetic_data.py"""
import numpy as np, pandas as pd

RNG = np.random.default_rng(42)
CITIES = {"Cairo": .26, "Alexandria": .12, "Giza": .12, "Mansoura": .07, "Tanta": .06, "Assiut": .08,
          "Aswan": .05, "Suez": .05, "Port Said": .05, "Ismailia": .04, "Minya": .05, "Fayoum": .05}
MODULES = ["PyTorch tensors", "SQL joins", "pandas", "Matplotlib", "LSTM", "gradient descent", "n8n", "spaCy",
           "Gensim Word2Vec", "TextBlob", "supervised learning", "RAG"]
NEG = ["I am completely lost in the {m} module, the {d} session was too fast.",
       "I can't keep up with {m}. Thinking of quitting.",
       "This is the worst experience, nothing from {m} works for me.",
       "Dropping out. {m} needs more background than I have; I missed the deadline on {d}.",
       "I don't think this bootcamp is for me, the pace of {m} is too fast."]
NEU = ["Where is the submission link for the {m} assignment due on {d}?",
       "Can someone explain {m}? The lecture on {d} was cut off.",
       "When are the {m} grades being released?",
       "Are we allowed to use spaCy instead of NLTK for the {m} project?"]
POS = ["Loved the {m} session on {d}! Great instructor.", "Really enjoying {m}, the explanation was perfect.",
       "The {m} sprint was excellent. Ready to move on.", "Slowly getting the hang of {m}, the TAs have been very helpful."]
DATES = ["Oct 12", "Oct 14", "Nov 5th", "Nov 22nd", "last Tuesday", "the 14th", "Sep 30", "Dec 1st"]


def make(n=2000):
    city = RNG.choice(list(CITIES), n, p=np.array(list(CITIES.values())) / sum(CITIES.values()))
    eng = RNG.normal(0, 1, n)                                  # latent engagement
    p = 1 / (1 + np.exp(-(-1.1 - 1.5 * eng + 0.5 * RNG.normal(0, 1, n))))
    drop = RNG.random(n) < p
    base = 74 + 11 * eng + RNG.normal(0, 6, n)
    slope = np.where(drop, RNG.normal(-6, 3, n), RNG.normal(1.0, 2.0, n))
    q = np.clip(base[:, None] + slope[:, None] * np.arange(5) + RNG.normal(0, 5, (n, 5)), 0, 100)
    last = np.where(drop, RNG.integers(1, 5, n), 5)             # last week a dropout submitted
    for i in range(n):
        q[i, last[i]:] = np.nan
    q[(RNG.random((n, 5)) < 0.06) & ~drop[:, None].repeat(5, 1) | (RNG.random((n, 5)) < 0.03)] = np.nan
    proj = np.clip(base + 0.8 * slope * 2 + RNG.normal(0, 6, n), 0, 100)
    proj[drop & (RNG.random(n) < 0.8)] = np.nan
    proj[~drop & (RNG.random(n) < 0.08)] = np.nan
    text = []
    for i in range(n):
        tone = NEG if (drop[i] and RNG.random() < .75) or (not drop[i] and RNG.random() < .08) else \
               POS if RNG.random() < .55 else NEU
        text.append(RNG.choice(tone).format(m=RNG.choice(MODULES), d=RNG.choice(DATES)))
    df = pd.DataFrame(q.round(0), columns=[f"week_{i}_quiz" for i in range(1, 6)])
    df.insert(0, "cohort_city", city); df.insert(0, "learner_id", [f"LRN-{2001 + i}" for i in range(n)])
    df["project_score"] = proj.round(0); df["forum_feedback_text"] = text; df["dropped_out"] = drop
    return df


if __name__ == "__main__":
    d = make()
    d.to_csv("data/sprints_learner_data_synthetic_2000.csv", index=False)
    print(d.shape, "dropout rate: %.1f%%" % (100 * d.dropped_out.mean()), "| NaN quiz cells: %.1f%%" % (100 * d.filter(like="_quiz").isna().mean().mean()))
