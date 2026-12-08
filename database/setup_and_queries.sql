-- Sprints Learner Success Agent - schema + analytical queries (portable SQL; tested on SQLite)
-- Setup script first, then named queries (each introduced by a name marker line).

CREATE TABLE cohorts (
    cohort_id   INTEGER PRIMARY KEY,
    governorate TEXT NOT NULL UNIQUE
);
CREATE TABLE learners (
    learner_id  TEXT PRIMARY KEY,
    cohort_id   INTEGER NOT NULL REFERENCES cohorts(cohort_id),
    dropped_out INTEGER NOT NULL CHECK (dropped_out IN (0,1))
);
CREATE TABLE course_modules (
    module_id   INTEGER PRIMARY KEY,
    week_no     INTEGER NOT NULL,
    module_name TEXT NOT NULL,
    module_type TEXT NOT NULL CHECK (module_type IN ('quiz','project'))
);
CREATE TABLE grades (
    grade_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    learner_id TEXT    NOT NULL REFERENCES learners(learner_id),
    module_id  INTEGER NOT NULL REFERENCES course_modules(module_id),
    score      REAL    NOT NULL CHECK (score BETWEEN 0 AND 100),
    is_imputed INTEGER NOT NULL DEFAULT 0,   -- 1 = score was missing in the source and was filled
    UNIQUE (learner_id, module_id)
);
CREATE TABLE forum_feedback (
    feedback_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    learner_id    TEXT NOT NULL REFERENCES learners(learner_id),
    feedback_text TEXT NOT NULL,
    sentiment     REAL,          -- TextBlob polarity, filled by the NLP pipeline
    entities      TEXT           -- spaCy entities (modules, dates), filled by the NLP pipeline
);
CREATE TABLE support_tickets (
    ticket_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    learner_id   TEXT REFERENCES learners(learner_id),
    query_text   TEXT NOT NULL,
    sentiment    REAL,
    routed_to    TEXT CHECK (routed_to IN ('rag_agent','human_operator')),
    latency_ms   INTEGER,
    created_at   TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE risk_predictions (
    prediction_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    learner_id         TEXT NOT NULL REFERENCES learners(learner_id),
    risk_probability   REAL NOT NULL CHECK (risk_probability BETWEEN 0 AND 1),
    risk_flag          INTEGER NOT NULL CHECK (risk_flag IN (0,1)),   -- feed-forward classifier
    seq_risk_probability REAL,                                         -- LSTM drop-out probability
    seq_flag           INTEGER NOT NULL DEFAULT 0,
    subtle_disengagement INTEGER NOT NULL DEFAULT 0,                   -- flagged by the LSTM only
    silent_risk        INTEGER NOT NULL DEFAULT 0,  -- 1 = flagged by behaviour but no complaint in the forum
    top_drivers        TEXT,
    sentiment          REAL,
    recommended_action TEXT,
    scored_at          TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX idx_grades_learner ON grades(learner_id);
CREATE INDEX idx_learners_cohort ON learners(cohort_id);

-- name: dropout_by_governorate
SELECT c.governorate,
       COUNT(*)                                   AS learners,
       SUM(l.dropped_out)                         AS dropped,
       ROUND(100.0 * SUM(l.dropped_out) / COUNT(*), 1) AS dropout_pct
FROM learners l JOIN cohorts c ON c.cohort_id = l.cohort_id
GROUP BY c.governorate
ORDER BY dropout_pct DESC, learners DESC;

-- name: weekly_avg_by_outcome
SELECT m.module_name,
       CASE l.dropped_out WHEN 1 THEN 'dropped' ELSE 'retained' END AS outcome,
       ROUND(AVG(g.score), 1) AS avg_score
FROM grades g
JOIN learners l ON l.learner_id = g.learner_id
JOIN course_modules m ON m.module_id = g.module_id
GROUP BY m.module_id, l.dropped_out
ORDER BY m.module_id, outcome;

-- name: at_risk_watchlist
-- Still-enrolled learners whose latest quiz is >=15 points below their first quiz (early-warning list)
SELECT l.learner_id, c.governorate,
       q1.score AS week_1, q5.score AS week_5,
       ROUND(q5.score - q1.score, 1) AS change
FROM learners l
JOIN cohorts c ON c.cohort_id = l.cohort_id
JOIN grades q1 ON q1.learner_id = l.learner_id AND q1.module_id = 1
JOIN grades q5 ON q5.learner_id = l.learner_id AND q5.module_id = 5
WHERE l.dropped_out = 0 AND q5.score - q1.score <= -15
ORDER BY change;

-- name: missing_data_audit
SELECT m.module_name,
       SUM(g.is_imputed) AS imputed_cells,
       ROUND(100.0 * SUM(g.is_imputed) / COUNT(*), 1) AS imputed_pct
FROM grades g JOIN course_modules m ON m.module_id = g.module_id
GROUP BY m.module_id
ORDER BY m.module_id;

-- name: learner_interaction_log
-- Historical interaction log: one row per learner with scores, feedback and outcome
SELECT l.learner_id, c.governorate, l.dropped_out,
       ROUND(AVG(CASE WHEN m.module_type='quiz' THEN g.score END), 2) AS avg_quiz,
       MAX(CASE WHEN m.module_type='project' THEN g.score END)        AS project_score,
       SUM(g.is_imputed)                                              AS n_imputed,
       f.feedback_text
FROM learners l
JOIN cohorts c ON c.cohort_id = l.cohort_id
JOIN grades g ON g.learner_id = l.learner_id
JOIN course_modules m ON m.module_id = g.module_id
LEFT JOIN forum_feedback f ON f.learner_id = l.learner_id
GROUP BY l.learner_id
ORDER BY l.learner_id;

-- name: ticket_routing_summary
SELECT routed_to, COUNT(*) AS tickets, ROUND(AVG(latency_ms),0) AS avg_latency_ms
FROM support_tickets GROUP BY routed_to;

-- name: silent_risk_watchlist
-- Learners the model flags although they have NOT complained: the silent drop-outs
SELECT r.learner_id, c.governorate, ROUND(r.risk_probability, 3) AS risk_probability,
       r.top_drivers, r.recommended_action
FROM risk_predictions r
JOIN learners l ON l.learner_id = r.learner_id
JOIN cohorts c ON c.cohort_id = l.cohort_id
WHERE r.silent_risk = 1 AND l.dropped_out = 0
ORDER BY r.risk_probability DESC;

-- name: subtle_disengagement_watchlist
-- Learners that only the sequential (LSTM) model flags: the subtle signs a static view misses
SELECT r.learner_id, c.governorate, ROUND(r.seq_risk_probability, 3) AS lstm_risk,
       ROUND(r.risk_probability, 3) AS classifier_risk, r.recommended_action
FROM risk_predictions r
JOIN learners l ON l.learner_id = r.learner_id
JOIN cohorts c ON c.cohort_id = l.cohort_id
WHERE r.subtle_disengagement = 1 AND l.dropped_out = 0
ORDER BY r.seq_risk_probability DESC;
