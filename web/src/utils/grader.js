/**
 * Pure grading logic strictly against the official GATE answer key.
 */

export function parseMsqAnswer(ans) {
  if (!ans) return [];
  return ans
    .split(/[;,\s]+/)
    .map((s) => s.trim().toUpperCase())
    .filter((s) => ["A", "B", "C", "D"].includes(s))
    .sort();
}

export function gradeMcq(selected, official) {
  if (!official) return null;
  const off = official.trim().toUpperCase();
  if (off === "MTA") return true; // Marks to All
  return selected.toUpperCase() === off;
}

export function gradeMsq(selectedList, official) {
  if (!official) return null;
  const off = official.trim().toUpperCase();
  if (off === "MTA") return true;
  const actual = [...new Set(selectedList.map((s) => s.toUpperCase()))].sort();
  const alts = off.split(/\s+OR\s+/i).map((a) => parseMsqAnswer(a));
  return alts.some(
    (expected) => expected.length === actual.length && expected.every((v, i) => v === actual[i])
  );
}

export function gradeNat(inputStr, official) {
  if (!official) return null;
  const off = official.trim();
  if (off.toUpperCase() === "MTA") return true;
  const val = Number(inputStr.trim());
  if (!Number.isFinite(val) || inputStr.trim() === "") return false;

  // Official keys may have multiple valid values/ranges separated by "OR" or ";"
  const parts = off.split(/\s+or\s+|;/i).map((p) => p.trim());
  for (const part of parts) {
    const rangeMatch = part.match(/^(-?\d+(?:\.\d+)?)\s*(?:to|:|-)\s*(-?\d+(?:\.\d+)?)$/i);
    if (rangeMatch) {
      const lo = Number(rangeMatch[1]);
      const hi = Number(rangeMatch[2]);
      if (val >= lo - 1e-4 && val <= hi + 1e-4) return true;
    } else {
      const exact = Number(part);
      if (Number.isFinite(exact) && Math.abs(val - exact) <= 1e-4) return true;
    }
  }
  return false;
}
