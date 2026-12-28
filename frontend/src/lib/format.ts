import type { Scalar } from "./types";

const compact = new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 });

/** Readable number: grouped when large, about three significant figures when small. */
export function num(v: unknown, digits?: number): string {
  if (v === null || v === undefined || v === "") return "–";
  if (typeof v !== "number") return String(v);
  if (!Number.isFinite(v)) return "–";
  if (digits !== undefined) return v.toLocaleString("en", { minimumFractionDigits: digits, maximumFractionDigits: digits });
  if (Number.isInteger(v)) return v.toLocaleString("en");
  const a = Math.abs(v);
  if (a >= 1000) return v.toLocaleString("en", { maximumFractionDigits: 0 });
  if (a >= 100) return v.toFixed(1);
  if (a >= 1) return v.toFixed(2);
  if (a >= 0.001) return v.toFixed(3);
  return v === 0 ? "0" : v.toExponential(1);
}
export const short = (v: number) => (Math.abs(v) >= 10_000 ? compact.format(v) : Number(v.toPrecision(3)).toLocaleString("en"));
export const pct = (v: number, digits = 1) => `${(v * 100).toFixed(digits)}%`;
export const pValue = (p: number) => (p < 0.001 ? "p < 0.001" : `p = ${p.toFixed(3)}`);
export const plural = (n: number, one: string, many = `${one}s`) => `${n.toLocaleString("en")} ${n === 1 ? one : many}`;

export function cell(v: Scalar | undefined): string {
  if (v === null || v === undefined) return "";
  if (typeof v === "boolean") return v ? "true" : "false";
  return typeof v === "number" ? (Number.isInteger(v) ? String(v) : String(Number(v.toFixed(4)))) : v;
}

export function day(iso: string | number, withYear = true): string {
  const s = String(iso);
  const d = new Date(s.length <= 10 ? `${s}T00:00:00` : s);
  return Number.isNaN(d.getTime()) ? s : d.toLocaleDateString("en", { month: "short", day: "numeric", ...(withYear ? { year: "numeric" } : {}) });
}
export function ago(iso: string): string {
  // SQLite drops the offset; the server always writes UTC.
  const t = new Date(/[zZ]|[+-]\d\d:\d\d$/.test(iso) ? iso : `${iso}Z`).getTime();
  const s = Math.max(0, (Date.now() - t) / 1000);
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return day(new Date(t).toISOString());
}

export const MODEL: Record<string, string> = {
  baseline: "Simple guessing", linear: "Linear regression", logistic: "Logistic regression", tree: "Decision tree", forest: "Random forest", boosting: "Gradient boosting",
  kmeans: "K-means", isolation_forest: "Isolation forest", seasonal_naive: "Seasonal naive", holt_winters: "Holt-Winters", lag_regression: "Lag regression",
};
export const METRIC: Record<string, { label: string; help: string; low?: boolean }> = {
  rmse: { label: "RMSE", help: "Typical size of a miss, in the target's units. Big misses count more.", low: true },
  mae: { label: "MAE", help: "Average size of a miss, in the target's units.", low: true },
  median_ae: { label: "Median error", help: "Half of misses are smaller than this.", low: true },
  r2: { label: "R²", help: "Share of the target's variation the model explains. 1 is perfect; 0 is no better than the average." },
  roc_auc: { label: "ROC AUC", help: "Chance that a random positive row is ranked above a random negative one. 0.5 is guessing." },
  roc_auc_ovr: { label: "ROC AUC (avg)", help: "ROC AUC averaged over one-against-the-rest comparisons." },
  average_precision: { label: "Avg precision", help: "Area under the precision-recall curve. Compare it with the share of positives." },
  accuracy: { label: "Accuracy", help: "Share of rows predicted correctly. Misleading when classes are uneven." },
  balanced_accuracy: { label: "Balanced accuracy", help: "Average of the recall for each class." },
  precision: { label: "Precision", help: "Of the rows predicted positive, how many were." },
  recall: { label: "Recall", help: "Of the truly positive rows, how many were found." },
  f1: { label: "F1", help: "Balance of precision and recall." },
  precision_macro: { label: "Precision (macro)", help: "Precision averaged over classes." },
  recall_macro: { label: "Recall (macro)", help: "Recall averaged over classes." },
  f1_macro: { label: "F1 (macro)", help: "F1 averaged over classes, so small classes count as much as large ones." },
  brier: { label: "Brier score", help: "Squared error of the predicted probabilities.", low: true },
  log_loss: { label: "Log loss", help: "Penalises confident wrong probabilities.", low: true },
  mase: { label: "MASE", help: "Error relative to repeating last season one step ahead. Below 1 beats it.", low: true },
  smape: { label: "sMAPE", help: "Average percentage error, treating over and under equally.", low: true },
  coverage: { label: "Interval coverage", help: "How often the truth fell inside the 90% range in backtests." },
  silhouette: { label: "Silhouette", help: "How separate the groups are, from -1 to 1." },
  inertia: { label: "Inertia", help: "Spread within groups. Always falls as groups are added.", low: true },
  flagged: { label: "Rows flagged", help: "Set by the share you chose." },
  share: { label: "Share flagged", help: "Set by you." }, max_score: { label: "Highest score", help: "Isolation score of the most unusual row." }, k: { label: "Groups", help: "Number of clusters." },
};
export const metricLabel = (k: string | null | undefined) => (k ? METRIC[k]?.label ?? k : "");
export const metricValue = (k: string, v: number | null | undefined) =>
  v === null || v === undefined ? "–" : ["rmse", "mae", "median_ae", "flagged", "inertia", "k"].includes(k) ? num(v) : k === "smape" ? `${v.toFixed(1)}%` : k === "coverage" || k === "share" ? pct(v) : v.toFixed(3);
