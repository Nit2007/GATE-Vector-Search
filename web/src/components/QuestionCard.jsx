import { useEffect, useState } from "react";
import { Bookmark, CheckCircle2, RotateCcw, XCircle } from "lucide-react";
import MathText from "./MathText";
import DiagramView from "./DiagramView";
import { gradeMcq, gradeMsq, gradeNat, parseMsqAnswer } from "../utils/grader";

export default function QuestionCard({
  question,
  attempt,
  bookmarked,
  onAttempt,
  onClearAttempt,
  onToggleBookmark,
}) {
  const [msqDraft, setMsqDraft] = useState([]);
  const [natDraft, setNatDraft] = useState("");

  useEffect(() => {
    if (attempt?.type === "MSQ") setMsqDraft(attempt.selected || []);
    else setMsqDraft([]);
    if (attempt?.type === "NAT") setNatDraft(attempt.selected || "");
    else setNatDraft("");
  }, [question.id, attempt]);

  const hasKey = Boolean(question.answer);
  const officialUpper = (question.answer || "").trim().toUpperCase();
  const isMta = officialUpper === "MTA";

  const handleMcqClick = (optKey) => {
    if (attempt || !hasKey) return;
    const correct = gradeMcq(optKey, question.answer);
    onAttempt(question, { type: "MCQ", selected: optKey, correct });
  };

  const toggleMsqOpt = (optKey) => {
    if (attempt || !hasKey) return;
    setMsqDraft((prev) =>
      prev.includes(optKey) ? prev.filter((k) => k !== optKey) : [...prev, optKey]
    );
  };

  const submitMsq = () => {
    if (attempt || !hasKey || msqDraft.length === 0) return;
    const correct = gradeMsq(msqDraft, question.answer);
    onAttempt(question, { type: "MSQ", selected: [...msqDraft].sort(), correct });
  };

  const submitNat = (e) => {
    e.preventDefault();
    if (attempt || !hasKey || natDraft.trim() === "") return;
    const correct = gradeNat(natDraft, question.answer);
    onAttempt(question, { type: "NAT", selected: natDraft.trim(), correct });
  };

  const getOptionState = (optKey) => {
    if (!attempt) {
      if (question.type === "MSQ" && msqDraft.includes(optKey)) return "draft";
      return "idle";
    }
    if (isMta) return "correct";

    if (question.type === "MCQ") {
      if (optKey === officialUpper) return "correct";
      if (optKey === attempt.selected && !attempt.correct) return "wrong";
      return "dim";
    }

    if (question.type === "MSQ") {
      const expected = parseMsqAnswer(officialUpper);
      const chosen = attempt.selected || [];
      if (expected.includes(optKey)) return "correct";
      if (chosen.includes(optKey) && !expected.includes(optKey)) return "wrong";
      return "dim";
    }
    return "idle";
  };

  const setLabel = question.set ? `Set ${question.set}` : "Single Paper";

  return (
    <div className="q-card">
      <div className="q-meta">
        <div className="q-meta-left">
          <span className="pill year-pill">
            GATE {question.year} · {setLabel}
          </span>
          <span className="pill subject-pill">{question.subject}</span>
          {question.topic && question.topic !== question.subject && (
            <span className="pill">{question.topic}</span>
          )}
          <span className="pill type-pill">{question.type}</span>
          <span className="pill marks-pill">
            +{question.marks} / {question.negative_marks}
          </span>
        </div>
        <div className="q-meta-right">
          {attempt && (
            <button
              className="icon-btn"
              onClick={() => onClearAttempt(question.id)}
              title="Reset this question"
            >
              <RotateCcw size={16} />
              <span>Retry</span>
            </button>
          )}
          <button
            className={`icon-btn ${bookmarked ? "active" : ""}`}
            onClick={() => onToggleBookmark(question.id)}
            title="Bookmark question (B)"
          >
            <Bookmark size={16} fill={bookmarked ? "currentColor" : "none"} />
          </button>
        </div>
      </div>

      <div className="q-stem">
        <span className="q-num">Q.{question.number}</span>
        <div className="q-text">
          <MathText text={question.text} />
        </div>
      </div>

      <DiagramView diagram={question.diagram} image={question.image} />

      {!hasKey && (
        <div className="no-key-banner">
          Official answer key is not available for GATE {question.year} in this dataset.
        </div>
      )}

      {(question.type === "MCQ" || question.type === "MSQ") && (
        <div className="options-list">
          {["A", "B", "C", "D"].map((k) => {
            const val = question.options?.[k];
            if (val === undefined) return null;
            const state = getOptionState(k);
            return (
              <button
                key={k}
                type="button"
                disabled={Boolean(attempt) || !hasKey}
                onClick={() =>
                  question.type === "MCQ" ? handleMcqClick(k) : toggleMsqOpt(k)
                }
                className={`option-btn opt-${state}`}
              >
                <span className="opt-key">{k}</span>
                <span className="opt-val">
                  {val ? <MathText text={val} /> : <em>(See figure above)</em>}
                </span>
                {state === "correct" && <CheckCircle2 size={18} className="opt-icon" />}
                {state === "wrong" && <XCircle size={18} className="opt-icon" />}
              </button>
            );
          })}
        </div>
      )}

      {question.type === "MSQ" && !attempt && hasKey && (
        <div className="submit-row">
          <button
            type="button"
            className="primary-btn"
            disabled={msqDraft.length === 0}
            onClick={submitMsq}
          >
            Check Answer ({msqDraft.length} selected)
          </button>
        </div>
      )}

      {question.type === "NAT" && (
        <form className="nat-form" onSubmit={submitNat}>
          <input
            type="text"
            inputMode="decimal"
            placeholder="Enter numerical answer..."
            value={natDraft}
            disabled={Boolean(attempt) || !hasKey}
            onChange={(e) => setNatDraft(e.target.value)}
            className={`nat-input ${
              attempt ? (attempt.correct ? "nat-correct" : "nat-wrong") : ""
            }`}
          />
          {!attempt && hasKey && (
            <button type="submit" className="primary-btn" disabled={!natDraft.trim()}>
              Check Answer
            </button>
          )}
        </form>
      )}

      {attempt && (
        <div className={`verdict-bar ${attempt.correct ? "verdict-ok" : "verdict-bad"}`}>
          <div className="verdict-left">
            {attempt.correct ? <CheckCircle2 size={18} /> : <XCircle size={18} />}
            <span>
              {attempt.correct
                ? isMta
                  ? `Marks to All (+${question.marks})`
                  : `Correct (+${question.marks})`
                : `Incorrect (${question.negative_marks})`}
            </span>
          </div>
          <div className="verdict-key">
            Official Key: <strong>{question.answer}</strong>
          </div>
        </div>
      )}
    </div>
  );
}
