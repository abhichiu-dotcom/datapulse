import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { useSearchParams } from "react-router-dom";
import { ExploreChart, Heatmap } from "@/components/charts";
import { Badge, Bar, Button, cn, Empty, ErrorNote, Field, Loading, PageHead, Panel, Segmented, Select, Skeleton, Tabs } from "@/components/ui";
import { api, useAnalysis } from "@/lib/api";
import { useCurrentDataset } from "@/lib/current";
import { cell, num, pValue } from "@/lib/format";
import type { ChartData, ChartKind, ChartSpec, Correlations, Dataset, Relationship, Relationships } from "@/lib/types";

const KINDS: { value: ChartKind; label: string }[] = [{ value: "histogram", label: "Histogram" }, { value: "scatter", label: "Scatter" }, { value: "box", label: "Box plot" }, { value: "bar", label: "Bars" }, { value: "line", label: "Over time" }];
const chartFor = (r: Relationship): ChartSpec => r.kind === "numeric-numeric" ? { kind: "scatter", x: r.a, y: r.b } : r.kind === "numeric-categorical" ? { kind: "box", x: r.b, y: r.a } : { kind: "bar", x: r.a, color: r.b, agg: "count" };

export default function Visualize() {
  const { data: d, error, isPending, refetch } = useCurrentDataset();
  const [params, setParams] = useSearchParams();
  if (isPending) return <Loading />;
  if (error || !d) return <ErrorNote error={error} retry={() => void refetch()} />;
  return <Workspace key={`${d.id}:${d.columns}`} d={d} view={params.get("view") ?? "build"} setView={(view) => setParams({ view }, { replace: true })} />;
}

function Workspace({ d, view, setView }: { d: Dataset; view: string; setView: (v: string) => void }) {
  const cols = d.profile.columns;
  const nums = cols.filter((c) => c.type === "numeric").map((c) => c.name), cats = cols.filter((c) => c.type === "categorical" || c.type === "boolean").map((c) => c.name), dates = cols.filter((c) => c.type === "datetime").map((c) => c.name);
  const first = nums[0] ?? cats[0] ?? cols[0]!.name;
  const [spec, setSpec] = useState<ChartSpec>(nums.length ? { kind: "histogram", x: first } : { kind: "bar", x: first, agg: "count" });
  const show = (s: ChartSpec) => { setSpec(s); setView("build"); };
  return (
    <>
      <PageHead title="Visualize" sub={`${d.name}, version ${d.version}`} />
      <Tabs value={view} onChange={setView} items={[{ value: "build", label: "Chart builder" }, { value: "patterns", label: "Patterns" }, { value: "correlation", label: "Correlation matrix" }]}>
        {view === "build" && <Builder d={d} spec={spec} setSpec={setSpec} nums={nums} cats={cats} dates={dates} />}
        {view === "patterns" && <Patterns d={d} onOpen={(r) => show(chartFor(r))} targets={[...cats, ...nums]} />}
        {view === "correlation" && <Matrix d={d} enough={nums.length > 1} onPick={(x, y) => show({ kind: "scatter", x, y })} />}
      </Tabs>
    </>
  );
}

function Builder({ d, spec, setSpec, nums, cats, dates }: { d: Dataset; spec: ChartSpec; setSpec: (s: ChartSpec) => void; nums: string[]; cats: string[]; dates: string[] }) {
  const [table, setTable] = useState(false);
  const q = useQuery({ queryKey: ["chart", d.id, d.version, spec], queryFn: () => api<ChartData>(`/datasets/${d.id}/chart`, { json: spec }), placeholderData: keepPreviousData, staleTime: Infinity });
  const can: Record<ChartKind, boolean> = { histogram: nums.length > 0, scatter: nums.length > 1, box: nums.length > 0 && cats.length > 0, bar: cats.length > 0, line: dates.length > 0 };
  const pick = (kind: ChartKind) => {
    const n = nums.includes(spec.x) ? spec.x : spec.y && nums.includes(spec.y) ? spec.y : nums[0]!;
    const c = cats.includes(spec.x) ? spec.x : cats[0]!;
    const color = kind === "box" ? undefined : spec.color;
    setSpec({ histogram: { kind, x: n, color }, scatter: { kind, x: n, y: nums.find((v) => v !== n)!, color }, box: { kind, x: c, y: n }, bar: { kind, x: c, agg: "count", color }, line: { kind, x: dates[0]!, y: n, agg: n ? "mean" : "count", color } }[kind] as ChartSpec);
  };
  const set = (p: Partial<ChartSpec>) => setSpec({ ...spec, ...p });
  const opt = (v: string[]) => v.map((c) => <option key={c}>{c}</option>);
  const xs = spec.kind === "histogram" || spec.kind === "scatter" ? nums : spec.kind === "line" ? dates : cats;
  const agg = spec.kind === "bar" || spec.kind === "line";
  return (
    <div className="grid items-start gap-6 lg:grid-cols-[250px_1fr]">
      <Panel><div className="space-y-4">
        <Field label="Chart"><Select value={spec.kind} onChange={(e) => pick(e.target.value as ChartKind)}>{KINDS.map((k) => <option key={k.value} value={k.value} disabled={!can[k.value]}>{k.label}</option>)}</Select></Field>
        <Field label={spec.kind === "box" || spec.kind === "bar" ? "Groups" : spec.kind === "line" ? "Date" : "Horizontal"}><Select value={spec.x} onChange={(e) => set({ x: e.target.value })}>{opt(xs)}</Select></Field>
        {agg && <Field label="Show"><Select value={spec.agg} onChange={(e) => set({ agg: e.target.value, y: e.target.value === "count" ? undefined : spec.y ?? nums[0] })}><option value="count">Number of rows</option>{nums.length > 0 && <><option value="mean">Mean</option><option value="median">Median</option><option value="sum">Sum</option></>}</Select></Field>}
        {(spec.kind === "scatter" || spec.kind === "box" || (agg && spec.agg !== "count")) && <Field label={spec.kind === "scatter" ? "Vertical" : "Of"}><Select value={spec.y} onChange={(e) => set({ y: e.target.value })}>{opt(nums.filter((c) => spec.kind !== "scatter" || c !== spec.x))}</Select></Field>}
        {spec.kind !== "box" && <Field label="Split by"><Select value={spec.color ?? ""} onChange={(e) => set({ color: e.target.value || undefined })}><option value="">Nothing</option>{opt(cats.filter((c) => c !== spec.x))}</Select></Field>}
        {spec.kind === "histogram" && <Field label="Bars"><Select value={spec.bins ?? ""} onChange={(e) => set({ bins: e.target.value ? Number(e.target.value) : undefined })}><option value="">Automatic</option>{[10, 20, 40, 80].map((b) => <option key={b}>{b}</option>)}</Select></Field>}
        {spec.kind === "line" && <Field label="Group dates by"><Select value={spec.freq ?? ""} onChange={(e) => set({ freq: e.target.value || undefined })}><option value="">Automatic</option><option value="D">Day</option><option value="W">Week</option><option value="MS">Month</option></Select></Field>}
      </div></Panel>
      <Panel title={title(spec)} hint={q.data && note(q.data)} actions={<Segmented label="View" value={table ? "table" : "chart"} onChange={(v) => setTable(v === "table")} items={[{ value: "chart", label: "Chart" }, { value: "table", label: "Data" }]} />}>
        {q.error ? <ErrorNote error={q.error} /> : q.data ? <div className={cn("transition-opacity", q.isPlaceholderData && "opacity-50")}>{table ? <DataTable d={q.data} /> : <ExploreChart d={q.data} />}</div> : <Skeleton className="h-96" />}
      </Panel>
    </div>
  );
}
const cap = (s = "count") => s.charAt(0).toUpperCase() + s.slice(1);
const title = (s: ChartSpec) => { const by = s.color ? `, split by ${s.color}` : ""; return { histogram: `Distribution of ${s.x}`, scatter: `${s.y} against ${s.x}`, box: `${s.y} by ${s.x}`, bar: s.agg === "count" ? `Rows by ${s.x}` : `${cap(s.agg)} ${s.y} by ${s.x}`, line: s.agg === "count" ? "Rows over time" : `${cap(s.agg)} ${s.y} over time` }[s.kind] + by; };
function note(d: ChartData): string {
  if (d.kind === "histogram") return `Mean ${num(d.summary!.mean)}, median ${num(d.summary!.median)}, standard deviation ${num(d.summary!.std)}. The line is a smoothed density.`;
  if (d.kind === "scatter") return `${d.fit ? `A straight line explains ${(d.fit.r2 * 100).toFixed(1)}% of the variation (${pValue(d.fit.p)}). ` : ""}${d.n! > d.points!.length ? `Showing ${num(d.points!.length)} random points of ${num(d.n)}.` : ""}`;
  if (d.kind === "box") return "Box: middle half. Line: median. Whiskers: 1.5 × IQR.";
  return `${num(d.rows)} rows.`;
}
function DataTable({ d }: { d: ChartData }) {
  const rows = (d.bins ?? d.bars ?? d.points ?? d.boxes?.map(({ outliers: _, ...b }) => b) ?? []) as Record<string, string | number | null>[];
  const keys = Object.keys(rows[0] ?? {}).filter((k) => rows.some((r) => r[k] !== null));
  const names: Record<string, string> = { x0: "From", x1: "To", x: d.x, y: d.y ?? "y", c: d.color ?? "c", t: d.x, group: d.x, value: d.agg === "count" ? "Rows" : `${d.agg} of ${d.y}` };
  return <div className="max-h-[440px] overflow-auto"><table className="w-full text-[13px]"><thead><tr>{keys.map((k) => <th key={k} className="sticky top-0 bg-panel px-3 py-2 text-left font-medium text-soft">{names[k] ?? k}</th>)}</tr></thead><tbody>{rows.slice(0, 300).map((r, i) => <tr key={i}>{keys.map((k) => <td key={k} className="num border-t border-line px-3 py-1.5">{cell(r[k])}</td>)}</tr>)}</tbody></table></div>;
}

function Patterns({ d, onOpen, targets }: { d: Dataset; onOpen: (r: Relationship) => void; targets: string[] }) {
  const [target, setTarget] = useState("");
  const [weak, setWeak] = useState(false);
  const q = useAnalysis<Relationships>(d, `relationships${target ? `?target=${encodeURIComponent(target)}` : ""}`);
  const items = q.data?.items.filter((r) => weak || (r.significant && r.strength !== "negligible")) ?? [];
  return (
    <Panel title="Which columns are linked" hint={q.data ? `${num(q.data.tested)} pairs tested. ${num(q.data.significant)} are unlikely to be chance, after a Benjamini-Hochberg correction at 5%. A link isn't proof that one causes the other.` : "Testing every pair of columns"}
      actions={<Select aria-label="Focus on one column" wrap="w-48" value={target} onChange={(e) => setTarget(e.target.value)}><option value="">All columns</option>{targets.map((t) => <option key={t}>{t}</option>)}</Select>}>
      <ErrorNote error={q.error} />{q.isPending && <Loading label="Running the tests" />}
      {q.data && (items.length ? <ul className="divide-y divide-line">{items.map((r) => (
        <li key={r.a + r.b}><button onClick={() => onOpen(r)} className="grid w-full items-center gap-x-6 gap-y-2 rounded-md px-2 py-3.5 text-left hover:bg-raised sm:grid-cols-[1fr_170px_90px]">
          <span className="min-w-0"><span className="block"><b className="font-semibold">{r.a}</b> <span className="text-dim">and</span> <b className="font-semibold">{r.b}</b></span><span className="block text-[13px] text-dim">{explain(r)}{r.caution && ` ${r.caution}`}</span></span>
          <span><Bar value={r.effect} color={r.significant ? "var(--color-c1)" : "#6d7482"} /><span className="mt-1.5 block text-xs text-dim">{r.effect_name} = {r.effect.toFixed(2)}, {r.significant ? pValue(r.p_adjusted) : "not significant"}</span></span>
          <span className="sm:text-right"><Badge tone={r.strength === "strong" ? "info" : "neutral"}>{r.strength}</Badge></span></button></li>))}</ul>
        : <Empty title="No reliable links found">None of the pairs passed the test. The dataset may be small, or the columns may really be unrelated.</Empty>)}
      {q.data && <Button size="sm" variant="ghost" className="mt-3" onClick={() => setWeak(!weak)}>{weak ? "Hide negligible and chance results" : "Show negligible and chance results too"}</Button>}
    </Panel>
  );
}
function explain(r: Relationship) {
  if (r.kind === "numeric-numeric") return `They ${r.direction === "positive" ? "rise together" : "move in opposite directions"}. ${r.test}.`;
  if (r.kind === "numeric-categorical") return `${r.measure === "mean" ? "Mean" : "Median"} ${num(r.highest!.value)} for ${r.highest!.group}, ${num(r.lowest!.value)} for ${r.lowest!.group}. ${r.test} test.`;
  return `Some combinations are more common than chance. ${r.test} test.`;
}
function Matrix({ d, enough, onPick }: { d: Dataset; enough: boolean; onPick: (a: string, b: string) => void }) {
  const [method, setMethod] = useState<"pearson" | "spearman">("pearson");
  const q = useAnalysis<Correlations>(d, `correlations?method=${method}`, enough);
  if (!enough) return <Empty title="Not enough numbers">A correlation matrix needs at least two number columns.</Empty>;
  return <Panel title="Correlation matrix" hint={method === "pearson" ? "Pearson measures straight-line links." : "Spearman measures any steady rise or fall, and shrugs off outliers."} actions={<Segmented label="Method" value={method} onChange={setMethod} items={[{ value: "pearson", label: "Pearson" }, { value: "spearman", label: "Spearman" }]} />}>
    {q.error ? <ErrorNote error={q.error} /> : q.data ? <Heatmap c={q.data} onPick={onPick} /> : <Skeleton className="h-96" />}</Panel>;
}
