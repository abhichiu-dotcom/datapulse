import { useQuery, useQueryClient, keepPreviousData } from "@tanstack/react-query";
import { ArrowDown, ArrowUp, ChevronLeft, ChevronRight, Download, Plus, Trash2, Undo2, X } from "lucide-react";
import { useEffect, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { Badge, Bar, Button, cn, Confirm, Dialog, Empty, ErrorNote, Field, IconButton, Input, Loading, PageHead, Panel, qualityColor, Select, Stat, Tabs, TypeTag, TYPE_COLOR } from "@/components/ui";
import { api, useOperations, useRefreshWork } from "@/lib/api";
import { remember, useCurrentDataset } from "@/lib/current";
import { ago, cell, day, num, pct, plural } from "@/lib/format";
import type { Column, Dataset, Filter, FilterOp, Operation, RowsPage } from "@/lib/types";

const OPS: Record<FilterOp, string> = { eq: "is", ne: "is not", gt: "is more than", gte: "is at least", lt: "is less than", lte: "is at most", contains: "contains", in: "is one of", missing: "is missing", present: "is present" };
const opsFor = (t: Column["type"]): FilterOp[] => t === "numeric" ? ["gte", "lte", "gt", "lt", "eq", "missing", "present"] : t === "datetime" ? ["gte", "lte", "missing", "present"] : t === "categorical" || t === "boolean" ? ["eq", "ne", "missing", "present"] : ["contains", "eq", "missing", "present"];

export default function Explorer() {
  const { data: d, id, error, isPending, refetch } = useCurrentDataset();
  const [params, setParams] = useSearchParams();
  const tab = params.get("tab") ?? "table";
  const nav = useNavigate();
  const qc = useQueryClient();
  const refresh = useRefreshWork();
  const [removing, setRemoving] = useState(false);
  const [err, setErr] = useState<unknown>(null);
  const ops = useOperations(id);
  if (isPending) return <Loading label="Opening the dataset" />;
  if (error || !d) return <ErrorNote error={error} retry={() => void refetch()} />;
  const recs = d.profile.recommendations;
  const latest = d.version > 1 ? d.versions.filter((v) => v.number < d.version).at(-1) : undefined;
  return (
    <>
      <PageHead title={d.name} sub={d.description || `Imported from ${d.source.toUpperCase()}`}>
        {latest && <Button size="sm" busy={ops.isPending} onClick={() => ops.mutate({ version: latest.number })}><Undo2 className="size-4" />Undo last change</Button>}
        <a href={`/api/datasets/${id}/export`} className="inline-flex h-8 items-center gap-2 rounded-lg border border-line-strong bg-raised px-3 text-[13px] hover:border-dim"><Download className="size-4" />Export CSV</a>
        <IconButton label="Delete dataset" onClick={() => setRemoving(true)}><Trash2 className="size-4" /></IconButton>
      </PageHead>
      <Panel className="mb-6"><div className="grid gap-x-10 gap-y-6 lg:grid-cols-[auto_1fr]">
        <div><p className="text-[13px] text-dim">Data quality</p><p className="text-4xl font-semibold tracking-tight" style={{ color: qualityColor(d.quality) }}>{d.quality}<span className="text-base font-normal text-dim"> / 100, {d.grade.toLowerCase()}</span></p>
          <div className="mt-4 grid grid-cols-2 gap-x-8 gap-y-4 sm:grid-cols-4 lg:grid-cols-2"><Stat label="Rows" value={num(d.rows)} /><Stat label="Columns" value={d.columns} /><Stat label="Missing cells" value={num(d.profile.missing_cells)} note={pct(d.profile.missing_cells / (d.rows * d.columns))} /><Stat label="Duplicates" value={num(d.profile.duplicates)} /></div></div>
        <ul className="grid content-center gap-x-8 gap-y-4 sm:grid-cols-2">{d.profile.quality.components.map((c) => <li key={c.name}><div className="mb-1.5 flex justify-between"><span>{c.name} <span className="text-[13px] text-dim">counts for {pct(c.weight, 0)}</span></span><span className="num">{c.score.toFixed(0)}</span></div><Bar value={c.score / 100} color={qualityColor(c.score)} /><p className="mt-1 text-[13px] text-dim">{c.detail}</p></li>)}</ul>
      </div></Panel>
      <ErrorNote error={ops.error} className="mb-4" />
      <Tabs value={tab} onChange={(v) => setParams({ tab: v }, { replace: true })} items={[{ value: "table", label: "Table" }, { value: "columns", label: "Columns" }, { value: "clean", label: <>Clean{recs.length > 0 && <span className="num ml-1.5 text-dim">{recs.length}</span>}</> }, { value: "history", label: "History" }]}>
        {tab === "table" && <Table d={d} />}
        {tab === "columns" && <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">{d.profile.columns.map((c) => <ColumnCard key={c.name} c={c} rows={d.rows} />)}</div>}
        {tab === "clean" && <Clean d={d} />}
        {tab === "history" && <History d={d} />}
      </Tabs>
      <ErrorNote error={err} className="mt-4" />
      <Confirm open={removing} onOpenChange={setRemoving} title={`Delete ${d.name}?`} body="This also deletes its experiments, trained models and analyst conversation. It can't be undone." action="Delete dataset"
        onConfirm={() => api(`/datasets/${id}`, { method: "DELETE" }).then(() => { remember(null); nav("/app"); qc.removeQueries({ queryKey: ["dataset", id] }); void refresh(); }).catch((e) => { setRemoving(false); setErr(e); })} />
    </>
  );
}

function Table({ d }: { d: Dataset }) {
  const [filters, setFilters] = useState<Filter[]>([]);
  const [sort, setSort] = useState<{ c: string; desc: boolean } | null>(null);
  const [page, setPage] = useState(1);
  const ops = useOperations(d.id);
  useEffect(() => { setPage(1); setFilters((f) => f.filter((x) => d.profile.columns.some((c) => c.name === x.column))); setSort((s) => s && d.profile.columns.some((c) => c.name === s.c) ? s : null); }, [d.version, d.profile.columns]);
  const q = useQuery({
    queryKey: ["rows", d.id, d.version, filters, sort, page], placeholderData: keepPreviousData,
    queryFn: () => api<RowsPage>(`/datasets/${d.id}/rows`, { json: { filters, sort: sort?.c ?? null, descending: sort?.desc ?? false, page, page_size: 50 } }),
  });
  const pages = q.data ? Math.max(1, Math.ceil(q.data.matched / 50)) : 1;
  const type = Object.fromEntries(d.profile.columns.map((c) => [c.name, c.type]));
  return (
    <div>
      <div className="mb-3 flex flex-wrap items-center gap-2">
        {filters.map((f, i) => <Badge key={i} tone="info" className="h-8 pr-1 text-[13px]">{f.column} {OPS[f.op]} {cell(f.value)}<button aria-label={`Remove filter on ${f.column}`} className="grid size-6 place-items-center rounded hover:bg-raised" onClick={() => { setFilters(filters.filter((_, j) => j !== i)); setPage(1); }}><X className="size-3.5" /></button></Badge>)}
        <AddFilter columns={d.profile.columns} onAdd={(f) => { setFilters([...filters, f]); setPage(1); }} />
        {filters.length > 0 && q.data && <Button size="sm" busy={ops.isPending} disabled={q.data.matched < 2} onClick={() => ops.mutate({ operations: [{ op: "filter", filters }] }, { onSuccess: () => setFilters([]) })}>Keep only these rows</Button>}
      </div>
      <ErrorNote error={q.error ?? ops.error} className="mb-3" />
      {q.data && (q.data.matched === 0 ? <Empty title="No rows match">Loosen or remove a filter to see data again.</Empty> : (
        <div className={cn("overflow-hidden rounded-xl border border-line bg-panel transition-opacity", q.isPlaceholderData && "opacity-60")}>
          <div className="max-h-[62vh] overflow-auto"><table className="w-full border-collapse text-[13px]"><thead><tr>
            <th className="sticky top-0 left-0 z-20 border-b border-line bg-raised px-3 py-2 text-right font-normal text-dim">Row</th>
            {q.data.columns.map((c) => <th key={c} scope="col" aria-sort={sort?.c === c ? (sort.desc ? "descending" : "ascending") : "none"} className="sticky top-0 z-10 border-b border-line bg-raised p-0 text-left font-medium"><button className="flex w-full items-center gap-2 px-3 py-2 whitespace-nowrap" onClick={() => { setSort(sort?.c !== c ? { c, desc: false } : sort.desc ? null : { c, desc: true }); setPage(1); }}><i className="size-2 shrink-0 rounded-[2px]" style={{ background: TYPE_COLOR[type[c] ?? "text"] }} />{c}{sort?.c === c && (sort.desc ? <ArrowDown className="size-3.5" /> : <ArrowUp className="size-3.5" />)}</button></th>)}</tr></thead>
            <tbody>{q.data.rows.map((r) => <tr key={r.i} className="hover:bg-raised/50"><td className="num sticky left-0 border-b border-line bg-panel px-3 py-1.5 text-right text-dim">{r.i}</td>{r.v.map((v, j) => <td key={j} className={cn("max-w-72 truncate border-b border-line px-3 py-1.5", typeof v === "number" && "num text-right")}>{v === null ? <span className="text-warn/80">missing</span> : cell(v)}</td>)}</tr>)}</tbody></table></div>
          <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-2.5 text-[13px] text-dim"><span>{filters.length ? `${num(q.data.matched)} of ${num(q.data.total)} rows match` : plural(q.data.total, "row")}</span><span className="flex items-center gap-1"><IconButton label="Previous page" disabled={page <= 1} onClick={() => setPage(page - 1)}><ChevronLeft className="size-4" /></IconButton>Page {page} of {num(pages)}<IconButton label="Next page" disabled={page >= pages} onClick={() => setPage(page + 1)}><ChevronRight className="size-4" /></IconButton></span></div>
        </div>))}
      {q.isPending && <Loading label="Reading rows" />}
    </div>
  );
}
function AddFilter({ columns, onAdd }: { columns: Column[]; onAdd: (f: Filter) => void }) {
  const [open, setOpen] = useState(false);
  const [name, setName] = useState(columns[0]!.name);
  const col = columns.find((c) => c.name === name) ?? columns[0]!;
  const [op, setOp] = useState<FilterOp>("eq");
  const [value, setValue] = useState("");
  const allowed = opsFor(col.type);
  const real = allowed.includes(op) ? op : allowed[0]!;
  const bare = real === "missing" || real === "present";
  const choices = (col.type === "categorical" || col.type === "boolean") && col.unique <= 12 ? col.stats.top!.map((t) => t.value) : null;
  const v = choices && !choices.includes(value) ? choices[0]! : value;
  return <>
    <Button size="sm" onClick={() => setOpen(true)}><Plus className="size-4" />Filter</Button>
    <Dialog open={open} onOpenChange={setOpen} title="Filter rows"><form className="space-y-4" onSubmit={(e) => { e.preventDefault(); onAdd({ column: col.name, op: real, ...(bare ? {} : { value: v }) }); setOpen(false); setValue(""); }}>
      <Field label="Column"><Select value={col.name} onChange={(e) => { setName(e.target.value); setValue(""); }}>{columns.map((c) => <option key={c.name}>{c.name}</option>)}</Select></Field>
      <Field label="Condition"><Select value={real} onChange={(e) => setOp(e.target.value as FilterOp)}>{allowed.map((o) => <option key={o} value={o}>{OPS[o]}</option>)}</Select></Field>
      {!bare && <Field label="Value">{choices ? <Select value={v} onChange={(e) => setValue(e.target.value)}>{choices.map((c) => <option key={c}>{c}</option>)}</Select> : <Input required autoFocus type={col.type === "numeric" ? "number" : col.type === "datetime" ? "date" : "text"} step="any" value={value} onChange={(e) => setValue(e.target.value)} />}</Field>}
      <Button type="submit" variant="primary" className="w-full">Add filter</Button></form></Dialog></>;
}

function ColumnCard({ c, rows }: { c: Column; rows: number }) {
  const s = c.stats, counts = s.histogram?.counts, top = Math.max(...(counts ?? [1]), 1);
  return (
    <article className="rounded-xl border border-line bg-panel p-4">
      <div className="mb-3 flex items-baseline justify-between gap-3"><h3 className="truncate font-semibold" title={c.name}>{c.name}</h3><TypeTag type={c.type} /></div>
      {counts ? <div className="flex h-16 items-end gap-px" aria-hidden>{counts.map((n, i) => <i key={i} className="flex-1 rounded-t-[2px]" style={{ height: `${Math.max(2, (n / top) * 100)}%`, background: TYPE_COLOR[c.type] }} />)}</div>
        : s.top ? <ul className="min-h-16 space-y-1.5">{s.top.slice(0, 3).map((t) => <li key={t.value} className="grid grid-cols-[1fr_80px_40px] items-center gap-2 text-[13px]"><span className="truncate">{t.value}</span><Bar value={t.count / rows} color={TYPE_COLOR[c.type]} /><span className="num text-right text-xs text-dim">{pct(t.count / rows, 0)}</span></li>)}</ul>
          : <p className="h-16 overflow-hidden text-[13px] text-dim">{s.examples?.join(", ")}</p>}
      <dl className="mt-3 grid grid-cols-3 gap-2 border-t border-line pt-3 text-[13px] [&_dd]:truncate [&_dt]:text-xs [&_dt]:text-dim">
        {c.type === "numeric" ? <><div><dt>Median</dt><dd className="num">{num(s.median)}</dd></div><div><dt>Mean</dt><dd className="num">{num(s.mean)}</dd></div><div><dt>Std dev</dt><dd className="num">{num(s.std)}</dd></div><div><dt>Lowest</dt><dd className="num">{num(s.min)}</dd></div><div><dt>Highest</dt><dd className="num">{num(s.max)}</dd></div><div><dt>Outliers</dt><dd className="num">{num(s.outliers)}</dd></div></>
          : c.type === "datetime" ? <><div><dt>First</dt><dd>{day(s.min!)}</dd></div><div><dt>Last</dt><dd>{day(s.max!)}</dd></div><div><dt>Span</dt><dd>{num(s.span_days)} days</dd></div></> : <div><dt>Distinct</dt><dd className="num">{num(c.unique)}</dd></div>}
        {c.missing > 0 && <div><dt>Missing</dt><dd className="num text-warn">{c.missing_pct.toFixed(1)}%</dd></div>}
      </dl>
    </article>
  );
}

const FN = { year: "Year of", month: "Month of", weekday: "Weekday of", is_weekend: "Is a weekend?", log1p: "Log of", quartile: "Quartile of", add: "Add", subtract: "Subtract", multiply: "Multiply", divide: "Divide" };
function Clean({ d }: { d: Dataset }) {
  const ops = useOperations(d.id);
  const recs = d.profile.recommendations;
  const high = recs.filter((r) => r.severity === "high");
  const run = (o: Operation[]) => ops.mutate({ operations: o });
  return (
    <div className="grid items-start gap-6 xl:grid-cols-[1.5fr_1fr]">
      <Panel title="Suggested fixes" hint="Each one creates a new version, so nothing is lost." actions={high.length > 0 && <Button size="sm" variant="primary" busy={ops.isPending} onClick={() => run(high.map((r) => r.operation))}>Apply {plural(high.length, "clear fix", "clear fixes")}</Button>}>
        <ErrorNote error={ops.error} className="mb-3" />
        {recs.length ? <ul className="divide-y divide-line">{recs.map((r) => <li key={r.id} className="flex items-start justify-between gap-4 py-3.5"><div className="min-w-0"><div className="flex flex-wrap items-center gap-2"><span className="font-medium">{r.title}</span>{r.severity === "high" && <Badge tone="warn">Fix first</Badge>}</div><p className="mt-0.5 max-w-[62ch] text-[13px] text-dim">{r.why}</p></div><Button size="sm" disabled={ops.isPending} onClick={() => run([r.operation])}>Apply</Button></li>)}</ul> : <p className="text-dim">Nothing needs fixing in this version.</p>}
      </Panel>
      <div className="space-y-6"><EditColumn d={d} run={run} busy={ops.isPending} /><Derive d={d} run={run} busy={ops.isPending} /></div>
    </div>
  );
}
type EditProps = { d: Dataset; run: (o: Operation[]) => void; busy: boolean };
function EditColumn({ d, run, busy }: EditProps) {
  const [column, setColumn] = useState(d.profile.columns[0]!.name);
  const [act, setAct] = useState("rename");
  const [text, setText] = useState("");
  const c = d.profile.columns.find((x) => x.name === column) ?? d.profile.columns[0]!;
  const acts: [string, string, Operation][] = [
    ["rename", "Rename", { op: "rename", name: text }], ["drop_column", "Remove column", { op: "drop_column" }],
    ...(c.missing ? [["drop_missing", `Remove ${num(c.missing)} rows where it's missing`, { op: "drop_missing" }], ...(c.type === "numeric" ? [["median", "Fill gaps with the median", { op: "fill_missing", strategy: "median" }], ["mean", "Fill gaps with the mean", { op: "fill_missing", strategy: "mean" }]] : []), ["mode", "Fill gaps with the most common value", { op: "fill_missing", strategy: "mode" }], ["value", "Fill gaps with a value", { op: "fill_missing", strategy: "value", value: text }]] as [string, string, Operation][] : []),
    ...(c.type === "numeric" ? [["clip", "Cap outliers (1.5 × IQR)", { op: "clip_outliers", k: 1.5 }]] as [string, string, Operation][] : []),
    ["text", "Convert to text", { op: "cast", to: "text" }], ["numeric", "Convert to number", { op: "cast", to: "numeric" }], ["datetime", "Convert to date", { op: "cast", to: "datetime" }],
  ];
  const cur = acts.find((a) => a[0] === act) ?? acts[0]!;
  const wants = cur[0] === "rename" || cur[0] === "value";
  return <Panel title="Edit a column"><form className="space-y-3" onSubmit={(e) => { e.preventDefault(); run([{ ...cur[2], column: c.name }]); setText(""); }}>
    <Select aria-label="Column" value={c.name} onChange={(e) => setColumn(e.target.value)}>{d.profile.columns.map((x) => <option key={x.name}>{x.name}</option>)}</Select>
    <Select aria-label="Change" value={cur[0]} onChange={(e) => setAct(e.target.value)}>{acts.map((a) => <option key={a[0]} value={a[0]}>{a[1]}</option>)}</Select>
    {wants && <Input required aria-label={cur[0] === "rename" ? "New name" : "Value"} placeholder={cur[0] === "rename" ? "New name" : "Value"} value={text} onChange={(e) => setText(e.target.value)} />}
    <Button type="submit" busy={busy}>Apply</Button></form></Panel>;
}
function Derive({ d, run, busy }: EditProps) {
  const [fn, setFn] = useState<keyof typeof FN>("divide");
  const nums = d.profile.columns.filter((c) => c.type === "numeric").map((c) => c.name), dates = d.profile.columns.filter((c) => c.type === "datetime").map((c) => c.name);
  const isDate = ["year", "month", "weekday", "is_weekend"].includes(fn), two = ["add", "subtract", "multiply", "divide"].includes(fn);
  const pool = isDate ? dates : nums;
  const [a, setA] = useState(""), [b, setB] = useState(""), [name, setName] = useState("");
  const x = pool.includes(a) ? a : pool[0], y = nums.includes(b) ? b : nums[1] ?? nums[0];
  return <Panel title="Create a feature" hint="Build a new column from existing ones."><form className="space-y-3" onSubmit={(e) => { e.preventDefault(); run([{ op: "derive", fn, column: x, ...(two ? { other: y } : {}), name }]); setName(""); }}>
    <Select aria-label="Formula" value={fn} onChange={(e) => setFn(e.target.value as keyof typeof FN)}>{Object.entries(FN).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</Select>
    {pool.length ? <div className="grid grid-cols-2 gap-2"><Select wrap={two ? "" : "col-span-2"} aria-label="First column" value={x} onChange={(e) => setA(e.target.value)}>{pool.map((c) => <option key={c}>{c}</option>)}</Select>{two && <Select aria-label="Second column" value={y} onChange={(e) => setB(e.target.value)}>{nums.map((c) => <option key={c}>{c}</option>)}</Select>}</div> : <p className="text-[13px] text-dim">This needs a {isDate ? "date" : "number"} column.</p>}
    <Input required aria-label="New column name" placeholder="New column name" value={name} onChange={(e) => setName(e.target.value)} /><Button type="submit" busy={busy} disabled={!pool.length}>Create column</Button></form></Panel>;
}
function History({ d }: { d: Dataset }) {
  const ops = useOperations(d.id);
  return <ol className="max-w-3xl border-l border-line-strong">{[...d.versions].reverse().map((v) => (
    <li key={v.number} className="relative flex items-center justify-between gap-4 py-3 pl-6"><i className={cn("absolute top-5 -left-[5px] size-2.5 rounded-full", v.number === d.version ? "bg-c1" : "bg-line-strong")} />
      <div className="min-w-0"><p className={v.number > d.version ? "text-dim line-through" : ""}>{v.operation}</p><p className="text-[13px] text-dim">Version {v.number}: {num(v.rows)} rows, {v.columns} columns, quality {v.quality}. {ago(v.created_at)}</p></div>
      {v.number === d.version ? <Badge tone="info">Current</Badge> : <Button size="sm" disabled={ops.isPending} onClick={() => ops.mutate({ version: v.number })}>Switch to this</Button>}</li>))}</ol>;
}
