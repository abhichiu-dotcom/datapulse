export type ColumnType = "numeric" | "categorical" | "boolean" | "datetime" | "text" | "id" | "constant";
export type Scalar = string | number | boolean | null;

export interface PulseColumn { name: string; type: ColumnType; counts: number[]; missing_pct: number }

export interface DatasetBrief {
  id: string; name: string; source: string; description: string; version: number; rows: number; columns: number;
  quality: number; grade: string; created_at: string; updated_at: string; pulse: PulseColumn[];
}

export interface ColumnStats {
  mean?: number; std?: number | null; median?: number; min?: number | string; max?: number | string; q1?: number; q3?: number;
  skew?: number | null; outliers?: number; span_days?: number; histogram?: { counts: number[]; edges?: number[] };
  top?: { value: string; count: number }[]; variants?: Record<string, string[]>; examples?: string[]; mean_length?: number;
}
export interface Column { name: string; type: ColumnType; dtype: string; missing: number; missing_pct: number; unique: number; stats: ColumnStats }

export type FilterOp = "eq" | "ne" | "gt" | "gte" | "lt" | "lte" | "contains" | "in" | "missing" | "present";
export interface Filter { column: string; op: FilterOp; value?: Scalar }
export interface Operation { op: string; column?: string; other?: string; name?: string; strategy?: string; value?: Scalar; k?: number; to?: string; fn?: string; filters?: Filter[] }

export interface Recommendation { id: string; severity: "high" | "medium" | "low"; title: string; why: string; operation: Operation }
export interface Quality { score: number; grade: string; components: { name: string; weight: number; score: number; detail: string }[] }
export interface Profile {
  rows: number; columns: Column[]; duplicates: number; missing_cells: number; memory_bytes: number;
  type_counts: Partial<Record<ColumnType, number>>; quality: Quality; recommendations: Recommendation[];
}
export interface Version { number: number; operation: string; rows: number; columns: number; quality: number; created_at: string }
export interface Dataset extends DatasetBrief { profile: Profile; versions: Version[]; applied?: string[] }
export interface RowsPage { total: number; matched: number; page: number; page_size: number; columns: string[]; rows: { i: number; v: Scalar[] }[] }

export interface CorrelationPair { a: string; b: string; r: number; n: number; p: number; p_adjusted: number; significant: boolean }
export interface Correlations { method: string; columns: string[]; matrix: (number | null)[][]; pairs: CorrelationPair[] }
export interface Relationship {
  a: string; b: string; kind: "numeric-numeric" | "numeric-categorical" | "categorical-categorical"; test: string; statistic: number;
  effect: number; effect_name: string; direction?: string; p: number; p_adjusted: number; significant: boolean; n: number; strength: string;
  measure?: "median" | "mean"; highest?: { group: string; value: number }; lowest?: { group: string; value: number }; caution?: string | null;
}
export interface Relationships { tested: number; significant: number; items: Relationship[] }

export type ChartKind = "histogram" | "scatter" | "box" | "bar" | "line";
export interface ChartSpec { kind: ChartKind; x: string; y?: string; color?: string; agg?: string; freq?: string; bins?: number; filters?: Filter[] }
export interface Box { group: string; n: number; low: number; q1: number; median: number; q3: number; high: number; mean: number; outliers: number[]; outlier_count: number }
export interface ChartData {
  kind: ChartKind; x: string; y: string | null; color: string | null; rows: number; agg?: string; freq?: string; series?: string[];
  bins?: Record<string, number>[]; density?: { x: number; y: number }[]; summary?: { mean: number; median: number; std: number; n: number };
  points?: Record<string, Scalar>[]; n?: number; boxes?: Box[]; bars?: Record<string, Scalar>[];
  fit?: { slope: number; intercept: number; r: number; r2: number; p: number; line: { x: number; y: number; lo: number; hi: number }[] } | null;
}

export type Task = "regression" | "classification" | "clustering" | "anomaly" | "forecast";
export interface ParamSpec { key: string; label: string; kind: "int" | "float"; default: number; min: number; max: number; help: string; log: boolean }
export interface ModelSpec { key: string; label: string; tasks: Task[]; blurb: string; params: ParamSpec[] }
export interface FeatureSuggestion { feature: string; type: ColumnType; relevance: number; alone: number; leak_risk: boolean; suggested: boolean; reason: string }
export interface Suggestions {
  task: "regression" | "classification"; kind: string; classes: string[]; positive: string | null; alone_metric: string;
  items: FeatureSuggestion[]; skipped: { feature: string; reason: string }[];
}

export interface CvMetric { mean: number; std: number; folds: number[] }
export interface RunBrief { id: string; model: string; params: Record<string, number>; score: number | null; cv: CvMetric | null; metrics: Record<string, number> }
export interface ExperimentBrief {
  id: string; name: string; notes: string; task: Task; status: "queued" | "running" | "done" | "failed"; stage: string; progress: number; error: string | null;
  dataset_id: string; dataset_name: string; dataset_version: number; target: string | null; created_at: string; finished_at: string | null;
  kind: string | null; primary: string | null; higher_is_better: boolean | null; best: string | null; score: number | null; baseline: number | null; runs: RunBrief[];
}
export interface XY { x: number; y: number }
export interface Diagnostics {
  actual_vs_predicted?: { actual: number; predicted: number }[]; residuals?: { counts: number[]; edges: number[] };
  interval?: { level: number; half_width: number; holdout_coverage: number }; confusion?: { labels: string[]; matrix: number[][] };
  roc?: { label: string; auc: number; points: XY[] }[]; pr?: { points: XY[]; prevalence: number }; calibration?: { predicted: number; observed: number }[];
  thresholds?: { t: number; tp: number; fp: number; fn: number; tn: number }[];
}
export interface RuleNode { id: number; parent: number | null; side: string; depth: number; n: number; value: number | string; question?: string }
export interface Trait { feature: string; value: Scalar; overall?: number; share?: number; overall_share?: number; z: number }
export interface Artifacts {
  diagnostics?: Diagnostics; importance?: { feature: string; importance: number; std: number }[];
  effects?: { feature: string; type: ColumnType; points: { x: number | string; y: number }[] }[]; rules?: RuleNode[];
  scan?: { k: number; inertia: number; silhouette: number | null }[]; auto_k?: number; k?: number; explained?: number[];
  groups?: { id: number; size: number; share: number; traits: Trait[] }[]; points?: { x: number; y: number; g: number }[];
  rows?: { row: number; score: number; reasons: { feature: string; value: Scalar; typical: Scalar; text: string }[]; values: Record<string, Scalar> }[];
  histogram?: { counts: number[]; edges: number[] }; threshold?: number;
  history?: { t: string; y: number }[]; forecast?: { t: string; y: number; lo: number; hi: number }[];
  backtest?: { t: string; actual: number; predicted: number }[]; error_by_step?: { step: number; mae: number }[];
}
export interface RunMetrics { cv?: Record<string, CvMetric>; test?: Record<string, number>; train?: Record<string, number>; ci?: [number, number] | null; tuned?: boolean; [k: string]: unknown }
export interface Run { id: string; model: string; params: Record<string, number>; metrics: RunMetrics; artifacts: Artifacts; fit_seconds: number; can_predict: boolean }
export interface Summary {
  kind: string; primary: string; higher_is_better: boolean; best: string; warnings: string[]; n_train: number; n_test?: number; classes?: string[]; positive?: string | null;
  comparison?: { leader: string; other: string; difference: number; p: number; clear: boolean }[]; freq?: string; horizon?: number; origins?: number; level?: number;
}
export interface Experiment extends Omit<ExperimentBrief, "runs"> { runs: Run[]; summary: Summary; config: Record<string, unknown> & { features?: string[] } }

export interface FormField { name: string; type: ColumnType; default: Scalar; min?: number | string; max?: number | string; integer?: boolean; options?: string[] }
export interface PredictionForm { fields: FormField[]; task: Task; kind: string; classes: string[]; positive: string | null; target: string }
export interface Prediction {
  prediction: number | string; low?: number; high?: number; level?: number; probabilities?: { label: string; p: number }[]; notes: string[];
  contributions?: { feature: string; typical: Scalar; effect: number }[];
}

export interface Message {
  id: string; role: "user" | "assistant"; content: string; created_at: string;
  meta: { engine?: "llm" | "builtin"; model?: string; fallback?: string; unsupported?: string[]; evidence?: { tool: string; args: Record<string, string>; result: unknown }[] };
}
export interface Settings { display_name: string; role: string; default_cv_folds: number; default_test_size: number; default_seed: number; use_llm: boolean; reduce_motion: boolean }
export interface Session { settings: Settings; llm: { configured: boolean; provider: string | null; model: string | null }; limits: { max_upload_mb: number; max_rows: number; max_columns: number }; created_at: string }
export interface Overview { datasets: DatasetBrief[]; experiments: ExperimentBrief[]; totals: { datasets: number; rows: number; experiments: number; models: number; quality: number | null } }
export interface Demo { key: "retention" | "bikes"; name: string; description: string; good_for: string; target: string }
export interface Showcase {
  name: string; rows: number; columns: Column[]; quality: Quality; tested: number; significant: number;
  relationships: { a: string; b: string; effect: number; strength: string; test: string }[]; recommendations: { title: string; severity: string }[];
}
