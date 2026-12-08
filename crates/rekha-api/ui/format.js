// Formatting helpers shared by the views. Everything here is pure so it can be
// exercised with `node --test` without a DOM.

const number = new Intl.NumberFormat();

export function formatNumber(value) {
  if (value === null || value === undefined) return "—";
  return number.format(value);
}

/// A count that could not be fetched is not zero. The server returns `null`
/// when no replica answered; showing `0` there is a wrong answer that looks
/// right, so the UI says "unavailable" instead.
export function formatCount(value) {
  if (value === null || value === undefined) return "unavailable";
  return number.format(value);
}

export function formatBytes(value) {
  if (value === null || value === undefined) return "—";
  const units = ["B", "KiB", "MiB", "GiB"];
  let n = Number(value);
  let unit = 0;
  while (n >= 1024 && unit < units.length - 1) {
    n /= 1024;
    unit += 1;
  }
  return `${n.toFixed(unit === 0 ? 0 : 1)} ${units[unit]}`;
}

export function formatDate(ms) {
  if (ms === null || ms === undefined) return "—";
  const date = new Date(ms);
  if (Number.isNaN(date.getTime())) return "—";
  return date.toLocaleString();
}

export function formatDuration(ms) {
  if (ms === null || ms === undefined) return "—";
  if (ms < 1_000) return `${ms} ms`;
  if (ms < 60_000) return `${(ms / 1_000).toFixed(1)} s`;
  if (ms < 3_600_000) return `${Math.floor(ms / 60_000)}m ${Math.floor((ms % 60_000) / 1_000)}s`;
  return `${Math.floor(ms / 3_600_000)}h ${Math.floor((ms % 3_600_000) / 60_000)}m`;
}

export function shortId(value, head = 8, tail = 4) {
  if (value === null || value === undefined) return "—";
  const text = String(value);
  if (text.length <= head + tail + 1) return text;
  return `${text.slice(0, head)}…${text.slice(-tail)}`;
}

export function truncate(value, limit = 120) {
  if (value === null || value === undefined) return "—";
  const text = String(value);
  if (text.length <= limit) return text;
  return `${text.slice(0, limit - 1)}…`;
}

/// Compact, safe display for metadata. The caller puts this in a text node, so
/// a value that looks like markup is never parsed as markup.
export function metadataText(value) {
  if (value === null || value === undefined) return "—";
  if (typeof value !== "object") return String(value);
  try {
    return truncate(JSON.stringify(value), 160);
  } catch {
    return "—";
  }
}

export function embeddingPreview(value, limit = 4) {
  if (!Array.isArray(value) || value.length === 0) return "—";
  const shown = value.slice(0, limit).map((n) => (Number.isFinite(n) ? Number(n.toFixed(4)) : n));
  const suffix = value.length > limit ? ` … (${value.length}d)` : ` (${value.length}d)`;
  return `[${shown.join(", ")}${suffix}]`;
}

export function distanceName(value) {
  if (value === null || value === undefined) return "—";
  if (typeof value === "string") return value;
  if (typeof value === "object") {
    return value.hnsw?.space ?? value.space ?? "—";
  }
  return String(value);
}

export function roleLabel(value) {
  const role = String(value ?? "").toLowerCase();
  if (role === "leader") return "Leader";
  if (role === "follower") return "Follower";
  if (role === "learner") return "Learner";
  if (role === "candidate") return "Candidate";
  return value ? String(value) : "—";
}

export function yesNo(value) {
  if (value === null || value === undefined) return "—";
  return value ? "yes" : "no";
}

export function plural(count, singular, pluralForm = `${singular}s`) {
  return count === 1 ? singular : pluralForm;
}
