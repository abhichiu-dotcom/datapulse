import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { AlertTriangle, Info, Trash2 } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router-dom";
import { ActualPredicted, BacktestChart, ClusterMap, Confusion, CountHistogram, CurveChart, EffectChart, FoldStrip, ForecastChart, Importance, SimpleLine, TreeRules } from "@/components/charts";
import { Badge, Bar, Button, cn, Confirm, ErrorNote, Field, Help, IconButton, Input, Loading, PageHead, Panel, Select, Slider, Stat, Tabs } from "@/components/ui";
import { active, api, useExperiment, useRefreshWork } from "@/lib/api";
import { ago, cell, METRIC, metricLabel, metricValue, MODEL, num, pct, plural } from "@/lib/format";
import type { Diagnostics, Experiment, Prediction, PredictionForm, Run, Scalar } from "@/lib/types";
import { StatusBadge, taskLabel } from "./Overview";

export default function ExperimentPage() {
  const { id } = useParams();
  const q = useExperiment(id!);
  const nav = useNavigate();
  const qc = useQueryClient();
  const refresh = useRefreshWork();
  const [removing, setRemoving] = useState(false);
  const del = useMutation({ mutationFn: () => api(`/experiments/${id}`, { method: "DELETE" }), onSuccess: () => { nav("/app/experiments"); qc.removeQueries({ queryKey: ["experiment", id] }); void refresh(); } });
  const status = q.data?.status;
  useEffect(() => { if (status === "done" || status === "failed") void qc.invalidateQueries({ queryKey: ["experiments"] }); }, [status, qc]);
  if (q.isPending) return <Loading />;
  if (q.error) return <ErrorNote error={q.error} retry={() => void q.refetch()} />;
  const e = q.data;
  return (
    <>
      <PageHead title={e.name} sub={<>{taskLabel(e.task)} on <Link className="text-link hover:underline" to={`/app/d/${e.dataset_id}/explore`}>{e.dataset_name}</Link>, version {e.dataset_version}. Started {ago(e.created_at)}.</>}><StatusBadge e={e} /><IconButton label={active(e) ? "Cancel and delete" : "Delete experiment"} onClick={() => setRemoving(true)}><Trash2 className="size-4" /></IconButton></PageHead>
      {active(e) && <Panel><div role="status" className="py-6"><div className="mb-3 flex justify-between"><span>{e.stage}</span><span className="num text-dim">{e.progress}%</span></div><Bar value={e.progress / 100} className="h-2 [&>span]:transition-[width] [&>span]:duration-500" /><p className="mt-4 text-[13px] text-dim">You can leave this page. Training carries on.</p></div></Panel>}
      {e.status === "failed" && <ErrorNote error={e.error ?? "Training failed."} />}
      {e.status === "done" && <Results e={e} />}
      <Confirm open={removing} onOpenChange={setRemoving} busy={del.isPending} title={`Delete ${e.name}?`} body="Its scores and trained models are deleted for good." action="Delete experiment" onConfirm={() => del.mutate()} />
    </>
  );
}

function Warnings({ items, info }: { items: string[]; info: boolean }) {
  return items.length > 0 && <ul className="mb-6 space-y-2 rounded-xl border border-line bg-panel px-5 py-4">{items.map((w) => <li key={w} className="flex gap-3 text-soft">{info ? <Info className="mt-1 size-3.5 shrink-0 text-dim" /> : <AlertTriangle className="mt-1 size-3.5 shrink-0 text-warn" />}<span className="max-w-[85ch]">{w}</span></li>)}</ul>;
}
function Results({ e }: { e: Experiment }) {
  return <><Warnings items={e.summary.warnings} info={!["regression", "classification"].includes(e.task)} />{e.task === "clustering" ? <Clusters e={e} /> : e.task === "anomaly" ? <Anomalies e={e} /> : e.task === "forecast" ? <Forecast e={e} /> : <Supervised e={e} />}<Notes e={e} /></>;
}

function Supervised({ e }: { e: Experiment }) {
  const [params, setParams] = useSearchParams();
  const s = e.summary, primary = s.primary;
  const run = e.runs.find((r) => r.id === params.get("run")) ?? e.runs.find((r) => r.model === s.best)!;
  const best = e.runs.find((r) => r.model === s.best)!;
  const wanted = params.get("tab") ?? "performance";
  const tab = run.model === "baseline" && ["features", "predict"].includes(wanted) ? "performance" : wanted;
  const go = (p: Record<string, string>) => setParams({ run: run.id, tab, ...p }, { replace: true });
  const folds = e.runs.flatMap((r) => r.metrics.cv![primary]!.folds), lo = Math.min(...folds), hi = Math.max(...folds);
  const order = [...e.runs].sort((a, b) => (Number(a.model === "baseline") - Number(b.model === "baseline")) || (s.higher_is_better ? -1 : 1) * (a.metrics.cv![primary]!.mean - b.metrics.cv![primary]!.mean));
  const second = s.comparison?.[0];
  return (
    <>
      <Panel flush className="mb-6" title={<>{MODEL[s.best]} came out ahead</>} hint={second ? (second.clear ? `Its lead over ${MODEL[second.other]!.toLowerCase()} is larger than fold-to-fold noise (corrected t-test, p = ${num(second.p, 3)}).` : `Its lead over ${MODEL[second.other]!.toLowerCase()} is within fold-to-fold noise (corrected t-test, p = ${num(second.p, 2)}). Choosing the simpler of the two is reasonable.`) : `Picked by cross-validation on ${num(s.n_train)} rows.`}>
        <div className="overflow-x-auto"><table className="w-full min-w-[720px]"><thead className="text-left text-[13px] text-dim [&_th]:px-5 [&_th]:py-2 [&_th]:font-normal"><tr><th>Model</th><th className="w-[30%]"><span className="inline-flex items-center gap-1.5">{metricLabel(primary)} in each fold <Help text="Each dot is one cross-validation fold. The white line is the average." /></span></th><th>Average</th><th><span className="inline-flex items-center gap-1.5">On held-out rows <Help text="Scored once, on rows no model saw. The range is a 95% bootstrap interval." /></span></th><th>Fit time</th></tr></thead>
          <tbody>{order.map((r) => { const cv = r.metrics.cv![primary]!; const on = r.id === run.id; return (
            <tr key={r.id} onClick={() => go({ run: r.id })} className={cn("cursor-pointer border-t border-line transition-colors hover:bg-raised [&_td]:px-5 [&_td]:py-3", on && "bg-raised")}>
              <td><button className={cn("text-left", on && "font-semibold")} aria-pressed={on}>{MODEL[r.model]}</button>{r.metrics.tuned && <Badge className="ml-2">Tuned</Badge>}</td><td><FoldStrip cv={cv} lo={lo} hi={hi} best={r.model === s.best} /></td>
              <td className="num whitespace-nowrap">{metricValue(primary, cv.mean)} <span className="text-dim">± {metricValue(primary, cv.std)}</span></td><td className="num whitespace-nowrap">{metricValue(primary, r.metrics.test![primary])} {r.metrics.ci && r.model !== "baseline" && <span className="text-dim">({metricValue(primary, r.metrics.ci[0])} to {metricValue(primary, r.metrics.ci[1])})</span>}</td><td className="num text-dim">{r.fit_seconds < 0.1 ? "<0.1" : num(r.fit_seconds, 1)} s</td></tr>); })}</tbody></table></div>
      </Panel>
      <h2 className="mb-3 text-lg font-semibold">{MODEL[run.model]}{run.id === best.id && <Badge tone="info" className="ml-2 align-middle">Best</Badge>}</h2>
      <Tabs value={tab} onChange={(v) => go({ tab: v })} items={[{ value: "performance", label: "Performance" }, ...(run.model === "baseline" ? [] : [{ value: "features", label: "What it learned" }, { value: "predict", label: "Predict" }]), { value: "settings", label: "Settings" }]}>
        {tab === "performance" && <Performance key={run.id} r={run} e={e} />}
        {tab === "features" && <Learned r={run} e={e} />}
        {tab === "predict" && run.can_predict && <Predictor key={run.id} runId={run.id} />}
        {tab === "settings" && <Setup r={run} e={e} />}
      </Tabs>
    </>
  );
}

function Performance({ r, e }: { r: Run; e: Experiment }) {
  const t = r.metrics.test!, d = r.artifacts.diagnostics!, target = e.target!;
  const keys = Object.keys(METRIC).filter((k) => k in t);
  return (
    <div className="space-y-6">
      <Panel title="Scores on held-out rows" hint={`${num(e.summary.n_test)} rows the model never saw.`}><div className="grid grid-cols-2 gap-x-6 gap-y-5 sm:grid-cols-3 lg:grid-cols-5">{keys.map((k) => <Stat key={k} label={metricLabel(k)} value={<span className="num text-xl">{metricValue(k, t[k])}</span>} help={METRIC[k]!.help} />)}</div></Panel>
      {d.actual_vs_predicted && <div className="grid items-start gap-6 xl:grid-cols-2">
        <Panel title="Predicted against actual" hint={`The 90% range of ± ${num(d.interval!.half_width)} held for ${pct(d.interval!.holdout_coverage)} of held-out rows.`}><ActualPredicted rows={d.actual_vs_predicted} half={d.interval!.half_width} target={target} /></Panel>
        <Panel title="Size of the misses" hint="Actual minus predicted. A centred, even shape means no steady bias."><CountHistogram counts={d.residuals!.counts} edges={d.residuals!.edges} x="Actual minus predicted" height={320} /></Panel></div>}
      {d.thresholds && <Threshold d={d} positive={e.summary.positive!} target={target} />}
      {d.confusion && !d.thresholds && <div className="grid items-start gap-6 xl:grid-cols-2"><Panel title="Confusion matrix"><Confusion {...d.confusion} /></Panel>{!!d.roc?.length && <Panel title="ROC curve, one class against the rest"><CurveChart diagonal series={d.roc.map((x) => ({ label: `${x.label} (${x.auc.toFixed(3)})`, points: x.points }))} x="False alarm rate" y="Share found" /></Panel>}</div>}
      {d.pr && <div className="grid items-start gap-6 xl:grid-cols-2"><Panel title="Precision and recall" hint={`Guessing would sit on the dashed line at ${pct(d.pr.prevalence)}.`}><CurveChart series={[{ label: "Model", points: d.pr.points }]} base={d.pr.prevalence} x="Recall" y="Precision" /></Panel>
        <Panel title="Can you trust the probabilities?" hint="If it says 30%, about 30% should turn out true. Points on the dashed line mean honest probabilities."><CurveChart diagonal series={[{ label: "Model", points: d.calibration!.map((c) => ({ x: c.predicted, y: c.observed })) }]} x="Predicted probability" y="Observed share" /></Panel></div>}
    </div>
  );
}
function Threshold({ d, positive, target }: { d: Diagnostics; positive: string; target: string }) {
  const [t, setT] = useState(0.5);
  const at = d.thresholds!.reduce((a, b) => (Math.abs(b.t - t) < Math.abs(a.t - t) ? b : a));
  const f1 = (x: typeof at) => (2 * x.tp) / Math.max(1, 2 * x.tp + x.fp + x.fn);
  const bestF1 = useMemo(() => d.thresholds!.reduce((a, b) => (f1(b) > f1(a) ? b : a)), [d]);
  const prec = at.tp + at.fp ? at.tp / (at.tp + at.fp) : null, rec = at.tp / (at.tp + at.fn), other = d.confusion!.labels[0]!;
  return (
    <Panel title="Choose a cut-off" hint={`Rows scoring above the cut-off are called ${target} = ${positive}. Lower it to find more of them, at the price of more false alarms. Tuning it here uses the held-out rows, so expect slightly weaker results on new data.`}>
      <div className="mb-6 flex flex-wrap items-center gap-x-5 gap-y-2"><div className="min-w-52 flex-1"><Slider label="Cut-off" min={0.01} max={0.99} step={0.01} value={t} onChange={setT} /></div><span className="num text-xl">{at.t.toFixed(2)}</span><Button size="sm" onClick={() => setT(bestF1.t)}>Use the best F1 ({bestF1.t.toFixed(2)})</Button></div>
      <div className="grid items-start gap-8 xl:grid-cols-[auto_1fr]"><div><Confusion labels={d.confusion!.labels} matrix={[[at.tn, at.fp], [at.fn, at.tp]]} /><dl className="mt-5 space-y-2 [&>div]:flex [&>div]:justify-between [&>div]:gap-6 [&_dt]:text-soft"><div><dt>Rows with {target} = {positive} that it finds</dt><dd className="num">{pct(rec)}</dd></div><div><dt>Right when it says {target} = {positive}</dt><dd className="num">{prec === null ? "–" : pct(prec)}</dd></div><div><dt>False alarms</dt><dd className="num">{num(at.fp)} of {num(at.fp + at.tn)} rows with {target} = {other}</dd></div></dl></div>
        <div className="min-w-0"><h3 className="mb-1 text-[13px] text-soft">ROC curve. Area {d.roc![0]!.auc.toFixed(3)}; the dot is your cut-off.</h3><CurveChart diagonal height={320} series={[{ label: "Model", points: d.roc![0]!.points }]} marker={{ x: at.fp / (at.fp + at.tn), y: rec }} x="False alarm rate" y="Share found" /></div></div>
    </Panel>
  );
}
function Learned({ r, e }: { r: Run; e: Experiment }) {
  const y = e.summary.kind === "binary" ? `chance of ${e.summary.positive}` : `predicted ${e.target}`;
  const a = r.artifacts;
  return <div className="space-y-6">
    <Panel title="Which columns it relies on" hint={`How much ${metricLabel(e.summary.primary)} worsens on held-out rows when one column is shuffled. Thin lines show the spread over six shuffles. Columns that carry the same information share credit.`}><Importance items={a.importance!} metric={metricLabel(e.summary.primary)} /></Panel>
    {!!a.effects?.length && <Panel title="How the top columns change the prediction" hint={`Average ${y} as one column moves and the rest stay put. This describes the model and doesn't show cause and effect.`}><div className="grid gap-x-8 gap-y-6 md:grid-cols-2">{a.effects.map((x) => <EffectChart key={x.feature} e={x} y={y} />)}</div></Panel>}
    {a.rules && <Panel title="The tree itself"><TreeRules nodes={a.rules} target={e.summary.positive ?? e.target!} isProb={e.summary.kind === "binary"} /></Panel>}</div>;
}
function Setup({ r, e }: { r: Run; e: Experiment }) {
  const c = e.config as Record<string, unknown>, env = c.environment as Record<string, string>;
  const rows: [string, string][] = [...Object.entries(r.params).map(([k, v]) => [k.replaceAll("_", " "), num(v)] as [string, string]), ["held-out share", pct(c.test_size as number, 0)], ["folds", String(c.cv_folds)], ["split", c.time_column ? `time order, by ${c.time_column as string}` : e.task === "classification" ? "random, same class mix in each part" : "random"], ["seed", String(c.seed)], ["class weighting", c.balance ? "on" : "off"], ["settings search", c.tune ? "on" : "off"], ["scikit-learn", env.scikit_learn!], ["data fingerprint", env.data_sha256!.slice(0, 16)]];
  return <Panel title="Everything needed to repeat this run"><dl className="grid gap-x-10 sm:grid-cols-2">{rows.map(([k, v]) => <div key={k} className="flex justify-between gap-4 border-b border-line py-2"><dt className="text-dim">{k}</dt><dd className="num">{v}</dd></div>)}</dl><p className="mt-4 text-soft"><span className="text-dim">Columns used:</span> {(c.features as string[]).join(", ")}</p></Panel>;
}

function Predictor({ runId }: { runId: string }) {
  const q = useQuery({ queryKey: ["form", runId], queryFn: () => api<PredictionForm>(`/runs/${runId}/form`), staleTime: Infinity });
  if (q.isPending) return <Loading />;
  if (q.error) return <ErrorNote error={q.error} />;
  return <PredictForm runId={runId} f={q.data} />;
}
function PredictForm({ runId, f }: { runId: string; f: PredictionForm }) {
  const start = useMemo(() => Object.fromEntries(f.fields.map((x) => [x.name, x.default])), [f]);
  const [v, setV] = useState<Record<string, Scalar>>(start);
  const [live, setLive] = useState(v);
  useEffect(() => { const h = setTimeout(() => setLive(v), 250); return () => clearTimeout(h); }, [v]);
  const q = useQuery({ queryKey: ["predict", runId, live], queryFn: () => api<{ predictions: Prediction[] }>(`/runs/${runId}/predict`, { json: { rows: [live] } }), placeholderData: (p) => p });
  const p = q.data?.predictions[0];
  const top = Math.max(...(p?.contributions?.map((c) => Math.abs(c.effect)) ?? [1]), 1e-9), binary = f.kind === "binary";
  return (
    <div className="grid items-start gap-6 xl:grid-cols-2">
      <Panel title="Describe one row" hint="It starts from a typical row. Blank fields are filled the way the model learned to." actions={<Button size="sm" onClick={() => setV(start)}>Reset</Button>}><div className="grid gap-4 sm:grid-cols-2">{f.fields.map((x) => (
        <Field key={x.name} label={x.name}>{x.options ? <Select value={String(v[x.name] ?? "")} onChange={(e) => setV({ ...v, [x.name]: e.target.value || null })}><option value="">(missing)</option>{x.options.map((o) => <option key={o}>{o}</option>)}</Select>
          : <Input type={x.type === "datetime" ? "date" : "number"} step={x.integer ? 1 : "any"} className="num" value={String(v[x.name] ?? "").slice(0, x.type === "datetime" ? 10 : undefined)} onChange={(e) => setV({ ...v, [x.name]: e.target.value === "" ? null : x.type === "datetime" ? e.target.value : Number(e.target.value) })} />}</Field>))}</div></Panel>
      <Panel title={binary ? `Chance that ${f.target} is ${f.positive}` : `Predicted ${f.target}`}><div aria-live="polite"><ErrorNote error={q.error} />{p && <>
        <p className="text-5xl font-semibold tracking-tight">{binary ? pct(p.probabilities![1]!.p) : typeof p.prediction === "number" ? num(p.prediction) : p.prediction}</p>
        {p.low !== undefined && <p className="mt-2 text-soft">90% range: <span className="num">{num(p.low)}</span> to <span className="num">{num(p.high)}</span></p>}
        {binary && <><Bar value={p.probabilities![1]!.p} className="mt-4 h-2.5" /><p className="mt-2 text-[13px] text-dim">This is the model's estimated probability. Check how honest its probabilities are under Performance.</p></>}
        {!binary && p.probabilities && <ul className="mt-4 space-y-2">{p.probabilities.map((x) => <li key={x.label} className="grid grid-cols-[110px_1fr_52px] items-center gap-3"><span className="truncate">{x.label}</span><Bar value={x.p} /><span className="num text-right text-dim">{pct(x.p, 0)}</span></li>)}</ul>}
        {p.notes.length > 0 && <ul className="mt-5 space-y-1.5">{p.notes.map((n) => <li key={n} className="flex gap-2 text-[13px] text-soft"><AlertTriangle className="mt-0.5 size-3.5 shrink-0 text-warn" />{n}</li>)}</ul>}
        {p.contributions && <><h3 className="mt-7 mb-1 font-semibold">Why it isn't the typical prediction</h3><p className="mb-3 text-[13px] text-dim">The change you'd see by setting one field back to its typical value. Fields at their typical value have no effect.</p>
          {p.contributions.some((c) => Math.abs(c.effect) > 1e-9) ? <ul className="space-y-2">{p.contributions.filter((c) => Math.abs(c.effect) > 1e-9).slice(0, 8).map((c) => <li key={c.feature} className="grid grid-cols-[minmax(90px,150px)_1fr_64px] items-center gap-3 text-[13px]"><span className="truncate" title={`${c.feature}, typically ${cell(c.typical)}`}>{c.feature}</span><span className="relative h-3 border-x border-transparent before:absolute before:inset-y-0 before:left-1/2 before:w-px before:bg-line-strong"><i className="absolute inset-y-0 rounded-[2px]" style={{ width: `${(Math.abs(c.effect) / top) * 50}%`, [c.effect >= 0 ? "left" : "right"]: "50%", background: c.effect >= 0 ? "var(--color-c1)" : "var(--color-c4)" }} /></span><span className="num text-right">{c.effect > 0 ? "+" : "−"}{binary ? `${Math.abs(c.effect * 100).toFixed(1)} pt` : num(Math.abs(c.effect))}</span></li>)}</ul> : <p className="text-soft">Every field is at its typical value. Change one to see its effect.</p>}</>}
      </>}</div></Panel>
    </div>
  );
}

function Clusters({ e }: { e: Experiment }) {
  const a = e.runs[0]!.artifacts;
  return <div className="space-y-6"><div className="grid items-start gap-6 xl:grid-cols-[1.4fr_1fr]"><Panel title={`${plural(a.k!, "group")} found`} hint="All columns squeezed into two dimensions, so some overlap here may not exist in the full data."><ClusterMap points={a.points!} explained={a.explained!} k={a.k!} /></Panel>
    <Panel title="Choosing the number of groups" hint={`Higher is clearer. The peak is at ${a.auto_k}.`}><SimpleLine data={a.scan!} xKey="k" yKey="silhouette" x="Groups" y="Silhouette" mark={a.k} /><SimpleLine data={a.scan!} xKey="k" yKey="inertia" x="Groups" y="Inertia" mark={a.k} /></Panel></div>
    <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">{a.groups!.map((g) => <Panel key={g.id} title={`Group ${g.id + 1}`} hint={`${num(g.size)} rows, ${pct(g.share, 0)} of the data`}><ul className="space-y-2.5">{g.traits.slice(0, 5).map((t) => <li key={t.feature} className="flex justify-between gap-4"><span className="min-w-0 truncate text-soft">{t.feature}</span><span className="text-right"><span className="num">{t.share !== undefined ? `${pct(t.share, 0)} ${cell(t.value)}` : num(t.value)}</span><span className="block text-xs text-dim">overall {t.share !== undefined ? pct(t.overall_share!, 0) : num(t.overall)}</span></span></li>)}</ul></Panel>)}</div></div>;
}
function Anomalies({ e }: { e: Experiment }) {
  const a = e.runs[0]!.artifacts, f = e.config.features!;
  return <div className="space-y-6"><Panel title={`${num(e.runs[0]!.metrics.flagged)} rows flagged`} hint="Higher scores are easier to separate from the rest. Amber bars are past the cut-off."><CountHistogram counts={a.histogram!.counts} edges={a.histogram!.edges} threshold={a.threshold} x="Isolation score" /></Panel>
    <Panel flush title="Most unusual first" hint={`Row numbers match version ${e.dataset_version} in the Explorer.`}><div className="overflow-x-auto"><table className="w-full text-[13px]"><thead className="text-left text-dim [&_th]:px-4 [&_th]:py-2 [&_th]:font-normal [&_th]:whitespace-nowrap"><tr><th>Row</th><th>Score</th><th>Why it stands out</th>{f.map((c) => <th key={c}>{c}</th>)}</tr></thead><tbody>{a.rows!.map((r) => <tr key={r.row} className="border-t border-line [&_td]:px-4 [&_td]:py-2.5"><td className="num">{r.row + 1}</td><td className="num">{r.score.toFixed(3)}</td><td className="min-w-72">{r.reasons.length ? r.reasons.slice(0, 2).map((x) => <span key={x.feature} className="block"><b className="font-medium">{x.feature}</b> <span className="text-dim">{x.text}</span></span>) : <span className="text-dim">Ordinary values in a rare combination</span>}</td>{f.map((c) => <td key={c} className={cn("num whitespace-nowrap", r.reasons.some((x) => x.feature === c) ? "text-warn" : "text-soft")}>{cell(r.values[c])}</td>)}</tr>)}</tbody></table></div></Panel></div>;
}
function Forecast({ e }: { e: Experiment }) {
  const [id, setId] = useState(e.runs.find((r) => r.model === e.summary.best)!.id);
  const r = e.runs.find((x) => x.id === id)!, a = r.artifacts;
  return <div className="space-y-6"><Panel title={`${MODEL[r.model]}: next ${plural(e.summary.horizon!, "step")}`} hint={`In backtests, the 90% range contained the truth ${pct(r.metrics.coverage as number)} of the time.`} actions={<Select aria-label="Method" wrap="w-48" value={id} onChange={(x) => setId(x.target.value)}>{e.runs.map((x) => <option key={x.id} value={x.id}>{MODEL[x.model]}{x.model === e.summary.best ? " (best)" : ""}</option>)}</Select>}><ForecastChart a={a} value={e.target!} /></Panel>
    <Panel flush title="How the methods compared" hint={`Average over ${e.summary.origins} past starting points.`}><div className="overflow-x-auto"><table className="w-full"><thead className="text-left text-[13px] text-dim [&_th]:px-5 [&_th]:py-2 [&_th]:font-normal"><tr><th>Method</th>{["mase", "mae", "rmse", "smape", "coverage"].map((m) => <th key={m}><span className="inline-flex items-center gap-1.5">{metricLabel(m)}<Help text={METRIC[m]!.help} /></span></th>)}</tr></thead><tbody>{e.runs.map((x) => <tr key={x.id} className={cn("border-t border-line [&_td]:px-5 [&_td]:py-3", x.id === id && "bg-raised")}><td><button onClick={() => setId(x.id)} className="hover:text-link">{MODEL[x.model]}</button></td>{["mase", "mae", "rmse", "smape", "coverage"].map((m) => <td key={m} className="num">{metricValue(m, x.metrics[m] as number)}</td>)}</tr>)}</tbody></table></div></Panel>
    <div className="grid items-start gap-6 xl:grid-cols-2"><Panel title="Latest backtest" hint="The method was given only the data before this period."><BacktestChart rows={a.backtest!} /></Panel><Panel title="Error by distance" hint="How misses change as it looks further ahead."><SimpleLine data={a.error_by_step!} xKey="step" yKey="mae" x="Steps ahead" y="Average miss" /></Panel></div></div>;
}
function Notes({ e }: { e: Experiment }) {
  const [text, setText] = useState(e.notes);
  const refresh = useRefreshWork();
  const save = useMutation({ mutationFn: () => api(`/experiments/${e.id}`, { method: "PATCH", json: { notes: text } }), onSuccess: () => void refresh() });
  return <Panel className="mt-6" title="Notes"><textarea aria-label="Notes" rows={3} maxLength={5000} value={text} onChange={(x) => { setText(x.target.value); save.reset(); }} placeholder="What did you learn? What will you try next?" className="w-full rounded-lg border border-line-strong bg-ground p-3 placeholder:text-dim" /><div className="mt-2 flex items-center gap-3"><Button size="sm" busy={save.isPending} disabled={text === e.notes || save.isSuccess} onClick={() => save.mutate()}>Save notes</Button>{save.isSuccess && <span className="text-[13px] text-good">Saved</span>}<ErrorNote error={save.error} /></div></Panel>;
}
