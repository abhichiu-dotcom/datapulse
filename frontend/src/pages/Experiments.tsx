import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { Button, cn, Empty, ErrorNote, Loading, PageHead, Panel, Select } from "@/components/ui";
import { useDatasets, useExperiments } from "@/lib/api";
import { ago, METRIC, metricLabel, metricValue, MODEL, num, plural } from "@/lib/format";
import type { ExperimentBrief, RunBrief } from "@/lib/types";
import { StatusBadge, taskLabel } from "./Overview";

type Row = { e: ExperimentBrief; r: RunBrief };
export default function Experiments() {
  const [ds, setDs] = useState("");
  const [sel, setSel] = useState<Set<string>>(new Set());
  const q = useExperiments(ds || undefined);
  const datasets = useDatasets();
  const picked = useMemo(() => (q.data ?? []).flatMap((e) => e.runs.map((r) => ({ e, r }))).filter((x) => sel.has(x.r.id)), [q.data, sel]);
  const flip = (id: string) => { const n = new Set(sel); if (n.has(id)) n.delete(id); else if (n.size < 6) n.add(id); setSel(n); };
  return (
    <>
      <PageHead title="Experiments" sub="Every run is kept with its settings, seed, data version and scores."><Select aria-label="Dataset" wrap="w-56" value={ds} onChange={(e) => setDs(e.target.value)}><option value="">All datasets</option>{datasets.data?.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}</Select></PageHead>
      {q.isPending ? <Loading /> : q.error ? <ErrorNote error={q.error} retry={() => void q.refetch()} /> : !q.data.length ? <Empty title="No experiments yet" action={datasets.data?.[0] && <Link className="text-link hover:underline" to={`/app/d/${datasets.data[0].id}/studio`}>Open ML Studio</Link>}>Train a model and it will be saved here with everything needed to repeat it.</Empty> : <>
        {picked.length > 0 && <Compare rows={picked} onClear={() => setSel(new Set())} />}
        <p className="mb-3 text-[13px] text-dim">Tick models to compare them side by side, up to six.</p>
        <div className="space-y-3">{q.data.map((e) => (
          <article key={e.id} className="rounded-xl border border-line bg-panel">
            <header className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 px-5 py-3.5"><div className="min-w-0"><Link to={`/app/experiments/${e.id}`} className="text-[15px] font-semibold hover:text-link">{e.name}</Link><p className="text-[13px] text-dim">{taskLabel(e.task)} on {e.dataset_name}, version {e.dataset_version}. {ago(e.created_at)}</p></div><StatusBadge e={e} /></header>
            {e.error && <p className="border-t border-line px-5 py-3 text-bad">{e.error}</p>}
            {e.runs.length > 0 && <ul className="border-t border-line px-3 py-1.5">{e.runs.map((r) => <li key={r.id}><label className="grid cursor-pointer grid-cols-[18px_1fr_auto] items-center gap-3 rounded-md px-2 py-1.5 hover:bg-raised"><input type="checkbox" className="size-4 accent-[#2f6fe0]" checked={sel.has(r.id)} disabled={!sel.has(r.id) && sel.size >= 6} onChange={() => flip(r.id)} /><span className={cn("truncate", r.model === "baseline" && "text-dim")}>{MODEL[r.model]}{r.model === e.best && e.runs.length > 1 && <span className="ml-2 text-[13px] text-link">best</span>}</span><span className="text-[13px] text-dim">{metricLabel(e.primary)} <span className="num ml-1 text-ink">{metricValue(e.primary!, r.score)}</span></span></label></li>)}</ul>}
          </article>))}</div></>}
    </>
  );
}

function Compare({ rows, onClear }: { rows: Row[]; onClear: () => void }) {
  const kinds = new Set(rows.map((x) => `${x.e.kind}:${x.e.target ?? ""}`)), versions = new Set(rows.map((x) => `${x.e.dataset_id}:${x.e.dataset_version}`));
  const metrics = Object.keys(METRIC).filter((m) => rows.some((x) => typeof x.r.metrics[m] === "number"));
  const params = [...new Set(rows.flatMap((x) => Object.keys(x.r.params)))];
  const same = kinds.size === 1;
  const best = (m: string) => { const v = rows.map((x) => x.r.metrics[m]).filter((x): x is number => typeof x === "number"); return METRIC[m]!.low ? Math.min(...v) : Math.max(...v); };
  return (
    <Panel className="mb-6" title={`Comparing ${plural(rows.length, "model")}`} actions={<Button size="sm" onClick={onClear}>Clear</Button>}
      hint={!same ? "These models answer different questions, so their scores can't be ranked against each other." : versions.size > 1 ? "They were trained on different versions of the data, so small gaps may come from the data." : "Scores are from the held-out rows. The best in each line is underlined."}>
      <div className="overflow-x-auto"><table className="w-full text-[13px]"><thead><tr><td />{rows.map((x) => <th key={x.r.id} className="min-w-36 px-3 pb-3 text-left align-bottom font-medium"><Link className="hover:text-link" to={`/app/experiments/${x.e.id}?run=${x.r.id}`}>{MODEL[x.r.model]}</Link><span className="block font-normal text-dim">{x.e.name}</span></th>)}</tr></thead>
        <tbody>{metrics.map((m) => <tr key={m} className="border-t border-line"><th scope="row" className="py-2 pr-4 text-left font-normal whitespace-nowrap text-soft">{metricLabel(m)}</th>{rows.map((x) => { const v = x.r.metrics[m]; return <td key={x.r.id} className={cn("num px-3 py-2", same && rows.length > 1 && !["k", "inertia", "flagged", "share", "coverage", "max_score"].includes(m) && v === best(m) ? "font-medium text-ink underline decoration-c1 decoration-2 underline-offset-4" : "text-soft")}>{metricValue(m, v)}</td>; })}</tr>)}
          {params.map((p) => <tr key={p} className="border-t border-line"><th scope="row" className="py-2 pr-4 text-left font-normal text-dim">{p.replaceAll("_", " ")}</th>{rows.map((x) => <td key={x.r.id} className="num px-3 py-2 text-dim">{num(x.r.params[p])}</td>)}</tr>)}</tbody></table></div>
    </Panel>
  );
}
