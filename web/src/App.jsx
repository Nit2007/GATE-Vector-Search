import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Bookmark,
  ChevronLeft,
  ChevronRight,
  Flame,
  RotateCcw,
  Search,
  Sparkles,
  Target,
  Trophy,
} from "lucide-react";
import QuestionCard from "./components/QuestionCard";
import { gradeMcq } from "./utils/grader";

const LS_ATTEMPTS = "gate_pyq_attempts_v1";
const LS_BOOKMARKS = "gate_pyq_bookmarks_v1";

function todayKey() {
  return new Date().toISOString().slice(0, 10);
}

function hashDateSeed(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function loadJson(key, fallback) {
  try {
    const raw = localStorage.getItem(key);
    return raw ? JSON.parse(raw) : fallback;
  } catch {
    return fallback;
  }
}

export default function App() {
  const [questions, setQuestions] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const [attempts, setAttempts] = useState(() => loadJson(LS_ATTEMPTS, {}));
  const [bookmarks, setBookmarks] = useState(() => loadJson(LS_BOOKMARKS, []));

  const [mode, setMode] = useState("daily"); // daily | all | mistakes | bookmarked
  const [subjectFilter, setSubjectFilter] = useState("ALL");
  const [yearFilter, setYearFilter] = useState("ALL");
  const [typeFilter, setTypeFilter] = useState("ALL");
  const [keyedOnly, setKeyedOnly] = useState(true);
  const [search, setSearch] = useState("");
  const [idx, setIdx] = useState(0);

  useEffect(() => {
    fetch("/gate_cse.json")
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((data) => {
        setQuestions(data);
        setLoading(false);
      })
      .catch((e) => {
        setError(e.message);
        setLoading(false);
      });
  }, []);

  useEffect(() => {
    localStorage.setItem(LS_ATTEMPTS, JSON.stringify(attempts));
  }, [attempts]);

  useEffect(() => {
    localStorage.setItem(LS_BOOKMARKS, JSON.stringify(bookmarks));
  }, [bookmarks]);

  const subjects = useMemo(() => {
    const s = new Set(questions.map((q) => q.subject).filter(Boolean));
    return ["ALL", ...Array.from(s).sort()];
  }, [questions]);

  const years = useMemo(() => {
    const y = new Set(questions.map((q) => q.year).filter(Boolean));
    return ["ALL", ...Array.from(y).sort((a, b) => b - a)];
  }, [questions]);

  // Deterministic Daily 10 set from keyed questions
  const dailyIds = useMemo(() => {
    const keyed = questions.filter((q) => Boolean(q.answer));
    if (keyed.length === 0) return new Set();
    const seed = hashDateSeed(todayKey());
    const scored = keyed.map((q) => ({
      id: q.id,
      score: hashDateSeed(`${seed}:${q.id}`),
    }));
    scored.sort((a, b) => a.score - b.score);
    return new Set(scored.slice(0, 10).map((x) => x.id));
  }, [questions]);

  const filtered = useMemo(() => {
    const qLower = search.trim().toLowerCase();
    return questions.filter((q) => {
      if (mode === "daily" && !dailyIds.has(q.id)) return false;
      if (mode === "mistakes" && (!attempts[q.id] || attempts[q.id].correct)) return false;
      if (mode === "bookmarked" && !bookmarks.includes(q.id)) return false;
      if (keyedOnly && !q.answer) return false;
      if (subjectFilter !== "ALL" && q.subject !== subjectFilter) return false;
      if (yearFilter !== "ALL" && String(q.year) !== String(yearFilter)) return false;
      if (typeFilter !== "ALL" && q.type !== typeFilter) return false;
      if (
        qLower &&
        !(q.search_text || q.text).toLowerCase().includes(qLower) &&
        !(q.topic || "").toLowerCase().includes(qLower) &&
        !q.id.toLowerCase().includes(qLower)
      ) {
        return false;
      }
      return true;
    });
  }, [questions, mode, dailyIds, attempts, bookmarks, keyedOnly, subjectFilter, yearFilter, typeFilter, search]);

  useEffect(() => {
    setIdx((cur) => (filtered.length === 0 ? 0 : Math.min(cur, filtered.length - 1)));
  }, [filtered.length]);

  const current = filtered[idx] || null;

  const handleAttempt = useCallback((q, result) => {
    setAttempts((prev) => ({
      ...prev,
      [q.id]: { ...result, date: todayKey(), marks: q.marks, neg: q.negative_marks },
    }));
  }, []);

  const handleClearAttempt = useCallback((qid) => {
    setAttempts((prev) => {
      const next = { ...prev };
      delete next[qid];
      return next;
    });
  }, []);

  const handleToggleBookmark = useCallback((qid) => {
    setBookmarks((prev) =>
      prev.includes(qid) ? prev.filter((x) => x !== qid) : [...prev, qid]
    );
  }, []);

  // Keyboard shortcuts: Left/Right to navigate, B to bookmark, A-D / 1-4 for MCQ
  useEffect(() => {
    const onKey = (e) => {
      if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
      if (e.key === "ArrowRight" || e.key.toLowerCase() === "n") {
        setIdx((i) => Math.min(filtered.length - 1, i + 1));
      } else if (e.key === "ArrowLeft" || e.key.toLowerCase() === "p") {
        setIdx((i) => Math.max(0, i - 1));
      } else if (e.key.toLowerCase() === "b" && current) {
        handleToggleBookmark(current.id);
      } else if (current && current.type === "MCQ" && current.answer && !attempts[current.id]) {
        const map = { "1": "A", "2": "B", "3": "C", "4": "D", a: "A", b: "B", c: "C", d: "D" };
        const opt = map[e.key.toLowerCase()];
        if (opt && current.options?.[opt] !== undefined) {
          handleAttempt(current, {
            type: "MCQ",
            selected: opt,
            correct: gradeMcq(opt, current.answer),
          });
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [filtered.length, current, attempts, handleAttempt, handleToggleBookmark]);

  const stats = useMemo(() => {
    const vals = Object.values(attempts);
    const total = vals.length;
    const correct = vals.filter((a) => a.correct).length;
    const today = vals.filter((a) => a.date === todayKey()).length;
    const netMarks = vals.reduce((acc, a) => acc + (a.correct ? a.marks || 1 : a.neg || 0), 0);
    const days = new Set(vals.map((a) => a.date).filter(Boolean));
    return {
      total,
      correct,
      accuracy: total ? Math.round((correct / total) * 100) : 0,
      today,
      netMarks: Math.round(netMarks * 100) / 100,
      streak: days.size,
    };
  }, [attempts]);

  if (loading) return <div className="center-msg">Loading GATE CSE PYQ bank...</div>;
  if (error) return <div className="center-msg err">Failed to load gate_cse.json: {error}</div>;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <Target size={22} className="brand-icon" />
          <div>
            <h1>GATE CSE PYQ Prep</h1>
            <span className="subtitle">2019–2026 · Official Answer Key Mode</span>
          </div>
        </div>

        <div className="stats-strip">
          <div className="stat-box">
            <Flame size={16} className="stat-ico orange" />
            <div>
              <strong>{stats.today}</strong>
              <span>Today</span>
            </div>
          </div>
          <div className="stat-box">
            <Sparkles size={16} className="stat-ico green" />
            <div>
              <strong>{stats.accuracy}%</strong>
              <span>Accuracy ({stats.correct}/{stats.total})</span>
            </div>
          </div>
          <div className="stat-box">
            <Trophy size={16} className="stat-ico blue" />
            <div>
              <strong>{stats.netMarks}</strong>
              <span>Net Marks</span>
            </div>
          </div>
          {stats.total > 0 && (
            <button
              className="reset-all-btn"
              onClick={() => {
                if (window.confirm("Clear all saved attempts?")) setAttempts({});
              }}
              title="Reset all progress"
            >
              <RotateCcw size={14} />
            </button>
          )}
        </div>
      </header>

      <div className="mode-bar">
        <div className="mode-tabs">
          {[
            ["daily", `Daily 10 (${todayKey()})`],
            ["all", `All PYQs (${questions.length})`],
            ["mistakes", `Mistakes (${Object.values(attempts).filter((a) => !a.correct).length})`],
            ["bookmarked", `Bookmarked (${bookmarks.length})`],
          ].map(([k, label]) => (
            <button
              key={k}
              className={`mode-tab ${mode === k ? "active" : ""}`}
              onClick={() => {
                setMode(k);
                setIdx(0);
              }}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="filters">
          <select value={subjectFilter} onChange={(e) => { setSubjectFilter(e.target.value); setIdx(0); }}>
            {subjects.map((s) => (
              <option key={s} value={s}>{s === "ALL" ? "All Subjects" : s}</option>
            ))}
          </select>
          <select value={yearFilter} onChange={(e) => { setYearFilter(e.target.value); setIdx(0); }}>
            {years.map((y) => (
              <option key={y} value={y}>{y === "ALL" ? "All Years" : `GATE ${y}`}</option>
            ))}
          </select>
          <select value={typeFilter} onChange={(e) => { setTypeFilter(e.target.value); setIdx(0); }}>
            {["ALL", "MCQ", "MSQ", "NAT"].map((t) => (
              <option key={t} value={t}>{t === "ALL" ? "All Types" : t}</option>
            ))}
          </select>
          <label className="keyed-toggle">
            <input
              type="checkbox"
              checked={keyedOnly}
              onChange={(e) => { setKeyedOnly(e.target.checked); setIdx(0); }}
            />
            <span>With Answer Key</span>
          </label>
          <div className="search-wrap">
            <Search size={14} />
            <input
              type="text"
              placeholder="Search..."
              value={search}
              onChange={(e) => { setSearch(e.target.value); setIdx(0); }}
            />
          </div>
        </div>
      </div>

      <main className="workspace">
        <section className="main-pane">
          {current ? (
            <>
              <QuestionCard
                question={current}
                attempt={attempts[current.id]}
                bookmarked={bookmarks.includes(current.id)}
                onAttempt={handleAttempt}
                onClearAttempt={handleClearAttempt}
                onToggleBookmark={handleToggleBookmark}
              />
              <div className="nav-footer">
                <button
                  className="nav-btn"
                  disabled={idx === 0}
                  onClick={() => setIdx((i) => Math.max(0, i - 1))}
                >
                  <ChevronLeft size={18} /> Previous
                </button>
                <span className="nav-counter">
                  Question {idx + 1} of {filtered.length}
                </span>
                <button
                  className="nav-btn"
                  disabled={idx >= filtered.length - 1}
                  onClick={() => setIdx((i) => Math.min(filtered.length - 1, i + 1))}
                >
                  Next <ChevronRight size={18} />
                </button>
              </div>
              <div className="shortcut-hint">
                Shortcuts: <kbd>A</kbd>–<kbd>D</kbd> or <kbd>1</kbd>–<kbd>4</kbd> answer ·{" "}
                <kbd>←</kbd>/<kbd>→</kbd> navigate · <kbd>B</kbd> bookmark
              </div>
            </>
          ) : (
            <div className="empty-state">
              No questions match your current filters.
            </div>
          )}
        </section>

        <aside className="palette-pane">
          <div className="palette-header">
            <span>Question Palette</span>
            <span>{filtered.length} Qs</span>
          </div>
          <div className="palette-grid">
            {filtered.map((q, i) => {
              const att = attempts[q.id];
              const cls = att ? (att.correct ? "pal-ok" : "pal-bad") : "pal-idle";
              return (
                <button
                  key={q.id}
                  className={`pal-btn ${cls} ${i === idx ? "pal-cur" : ""}`}
                  onClick={() => setIdx(i)}
                  title={`${q.year} Q.${q.number} (${q.subject})`}
                >
                  {i + 1}
                </button>
              );
            })}
          </div>
        </aside>
      </main>
    </div>
  );
}
