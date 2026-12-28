import { useQuery } from "@tanstack/react-query";
import { AlertTriangle, ChevronDown } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { Badge, Bar, Button, cn, Empty, ErrorNote, Field, Help, Input, Loading, PageHead, Panel, Select, Skeleton, Slider, Switch, Tabs, TypeTag } from "@/components/ui";
import { api, useModels, useSession, useTrain } from "@/lib/api";
import { useCurrentDataset } from "@/lib/current";
import { num, pct, plural } from "@/lib/format";
import type { Column, Dataset, ModelSpec, Suggestions } from "@/lib/types";

export default function Studio() {
  const { data: d, error, isPending, refetch } = useCurrentDataset();
  const [params, setParams] = useSearchParams();
  const nav = useNavigate();
  const train = useTrain((e) => nav(`/app/experiments/${e.id}`));
  const task = params.get("task") ?? "predict";
  if (isPending) return <Loading />;
  if (error || !d) return <ErrorNote error={error} retry={() => void refetch()} />;
  const start = (body: Record<string, unknown>) => train.mutate({ dataset_id: d.id, ...body });
  const p = { d, start, busy: train.isPending };
  return (
    <>
      <PageHead title="ML Studio" sub={`${d.name}, version ${d.version}`} />
      <Tabs value={task} onChange={(v) => { train.reset(); setParams({ task: v }, { replace: true }); }} items={[{ value: "predict", label: "Predict a column" }, { value: "groups", label: "Find groups" }, { value: "unusual", label: "Find unusual rows" }, { value: "forecast", label: "Forecast" }]}>
        <ErrorNote error={train.error} className="mb-5" />
        {task === "predict" && <Predict key={d.id} {...p} />}
        {task === "groups" && <Unsupervised key={`g${d.id}`} {...p} kind="clustering" />}
        {task === "unusual" && <Unsupervised key={`u${d.id}`} {...p} kind="anomaly" />}
        {task === "forecast" && <Forecast key={`f${d.id}`} {...p} />}
      </Tabs>
    </>
  );
}
type Props = { d: Dataset; start: (b: Record<string, unknown>) => void; busy: boolean };
const usable = (d: Dataset) => d.profile.columns.filter((c) => ["numeric", "categorical", "boolean", "datetime"].includes(c.type));

function guessTarget(cols: Column[]): string {
  const words = /churn|target|label|outcome|price|sales|revenue|rentals|survived|default|class|score/i;
  return (cols.find((c) => words.test(c.name)) ?? cols.findLast((c) => c.type === "boolean") ?? cols.at(-1))!.name;
}

function Predict({ d, start, busy }: Props) {
  const cols = d.profile.columns.filter((c) => c.type === "numeric" || c.type === "boolean" || (c.type === "categorical" && c.unique <= 20));
  const defaults = useSession().data!.settings;
  const [chosen, setTarget] = useState(() => (cols.length ? guessTarget(cols) : ""));
  const target = cols.some((c) => c.name === chosen) ? chosen : cols.at(-1)?.name ?? "";
  const s = useQuery({ queryKey: ["analysis", d.id, d.version, "suggest", target], queryFn: () => api<Suggestions>(`/datasets/${d.id}/feature-suggestions?target=${encodeURIComponent(target)}`), enabled: !!target, staleTime: Infinity });
  const specs = useModels();
  const [picked, setPicked] = useState<Set<string>>(new Set());
  const [models, setModels] = useState<Record<string, Record<string, number>>>({});
  const [open, setOpen] = useState<string | null>(null);
  const [test, setTest] = useState(defaults.default_test_size);
  const [folds, setFolds] = useState(defaults.default_cv_folds);
  const [seed, setSeed] = useState(String(defaults.default_seed));
  const [time, setTime] = useState("");
  const [tune, setTune] = useState(false);
  const [balance, setBalance] = useState(false);
  const [positive, setPositive] = useState("");
  const [name, setName] = useState("");
  const task = s.data?.task;
  const offered = useMemo(() => (specs.data ?? []).filter((m) => task && m.tasks.includes(task)), [specs.data, task]);
  useEffect(() => { if (s.data) { setPicked(new Set(s.data.items.filter((i) => i.suggested).map((i) => i.feature))); setPositive(s.data.positive ?? ""); } }, [s.data]);
  useEffect(() => { if (offered.length) setModels(Object.fromEntries(offered.filter((m) => m.key !== "tree").map((m) => [m.key, {}]))); }, [offered]);
  if (!cols.length) return <Empty title="Nothing to predict yet">Prediction needs a number, a yes/no column or a category with 20 values or fewer.</Empty>;
  const dates = d.profile.columns.filter((c) => c.type === "datetime");
  const toggle = (f: string) => { const n = new Set(picked); if (n.has(f)) n.delete(f); else n.add(f); setPicked(n); };
  const chosenModels = offered.filter((m) => models[m.key]);
  const fits = chosenModels.length * (folds + 1) * (tune ? 7 : 1);
  return (
    <form className="grid items-start gap-6 xl:grid-cols-[1fr_360px]" onSubmit={(e) => { e.preventDefault(); start({ task, target, name: name || undefined, features: [...picked], models: chosenModels.map((m) => ({ key: m.key, params: models[m.key] })), test_size: test, cv_folds: folds, seed: Number(seed) || 0, time_column: time || null, tune, balance: balance && task === "classification", positive: positive || null }); }}>
      <div className="min-w-0 space-y-6">
        <Panel title="What do you want to predict?"><div className="grid gap-4 sm:grid-cols-2">
          <Field label="Target column"><Select value={target} onChange={(e) => setTarget(e.target.value)}>{cols.map((c) => <option key={c.name}>{c.name}</option>)}</Select></Field>
          {s.data?.kind === "binary" ? <Field label="Outcome you care about" help="Precision, recall and probabilities refer to this value."><Select value={positive} onChange={(e) => setPositive(e.target.value)}>{s.data.classes.map((c) => <option key={c}>{c}</option>)}</Select></Field>
            : s.data && <p className="self-end pb-2 text-dim">{task === "regression" ? "A number, so this is regression." : `${s.data.classes.length} categories, so this is classification.`}</p>}
        </div></Panel>
        <Panel title="Which columns may it use?" hint="Ranked by mutual information with the target, measured on training rows only.">
          <ErrorNote error={s.error} />{s.isPending && !s.error && <div className="space-y-2">{[1, 2, 3, 4].map((i) => <Skeleton key={i} className="h-11" />)}</div>}
          {s.data && <><div className="mb-2 flex gap-3 text-[13px]"><button type="button" className="text-link hover:underline" onClick={() => setPicked(new Set(s.data.items.filter((i) => i.suggested).map((i) => i.feature)))}>Use suggestions</button><button type="button" className="text-link hover:underline" onClick={() => setPicked(new Set(s.data.items.filter((i) => !i.leak_risk).map((i) => i.feature)))}>Select all</button><button type="button" className="text-link hover:underline" onClick={() => setPicked(new Set())}>Clear</button></div>
            <ul className="divide-y divide-line">{s.data.items.map((i) => <li key={i.feature}><label className="grid cursor-pointer grid-cols-[18px_1fr_90px] items-center gap-3 rounded-md px-1 py-2.5 hover:bg-raised sm:grid-cols-[18px_1fr_90px_120px]"><input type="checkbox" className="size-4 accent-[#2f6fe0]" checked={picked.has(i.feature)} onChange={() => toggle(i.feature)} />
              <span className="min-w-0"><span className="block truncate">{i.feature} {i.leak_risk && <Badge tone="warn" className="ml-1"><AlertTriangle className="size-3" />Possible leak</Badge>}</span><span className="block truncate text-[13px] text-dim">{i.reason}</span></span><span className="hidden sm:block"><TypeTag type={i.type} /></span><Bar value={i.relevance} color={i.suggested ? undefined : "#6d7482"} /></label></li>)}</ul>
            {s.data.skipped.length > 0 && <p className="mt-3 text-[13px] text-dim">Left out: {s.data.skipped.map((k) => `${k.feature} (${k.reason.toLowerCase()})`).join(", ")}.</p>}</>}
        </Panel>
        <Panel title="Which models should compete?" hint="A baseline that only guesses is always included.">
          <div className="space-y-2">{offered.map((m) => <ModelRow key={m.key} m={m} on={!!models[m.key]} params={models[m.key] ?? {}} open={open === m.key} onOpen={() => setOpen(open === m.key ? null : m.key)}
            onToggle={() => { const n = { ...models }; if (n[m.key]) delete n[m.key]; else n[m.key] = {}; setModels(n); }} onParams={(p) => setModels({ ...models, [m.key]: p })} />)}</div>
        </Panel>
      </div>
      <Panel title="How to test them" className="xl:sticky xl:top-7"><div className="space-y-5">
        <div><div className="mb-1 flex justify-between text-[13px]"><span className="flex items-center gap-1.5 text-soft">Rows held back for the final test <Help text="Models never see these rows until the very end." /></span><span className="num">{pct(test, 0)}</span></div><Slider label="Hold-out share" min={0.1} max={0.4} step={0.05} value={test} onChange={(v) => setTest(Number(v.toFixed(2)))} /></div>
        <div><div className="mb-1 flex justify-between text-[13px]"><span className="flex items-center gap-1.5 text-soft">Cross-validation folds <Help text="The training rows are split this many ways, and each part takes a turn as the test." /></span><span className="num">{folds}</span></div><Slider label="Folds" min={3} max={10} step={1} value={folds} onChange={setFolds} /></div>
        {dates.length > 0 && <Field label="Split" help="Use time order when you'll predict the future from the past."><Select value={time} onChange={(e) => setTime(e.target.value)}><option value="">At random</option>{dates.map((c) => <option key={c.name} value={c.name}>In time order, by {c.name}</option>)}</Select></Field>}
        <Switch checked={tune} onChange={setTune} label="Search for better settings" help="Tries 11 combinations per model. Slower." />
        {task === "classification" && <Switch checked={balance} onChange={setBalance} label="Give small classes more weight" help="Finds more rare cases, but probabilities stop being realistic." />}
        <div className="grid grid-cols-[1fr_96px] gap-3"><Field label="Name (optional)"><Input value={name} maxLength={200} onChange={(e) => setName(e.target.value)} placeholder={`Predict ${target}`} /></Field><Field label="Seed" help="The same seed gives the same split and the same results."><Input inputMode="numeric" pattern="\d*" value={seed} onChange={(e) => setSeed(e.target.value)} className="num" /></Field></div>
        <Button type="submit" variant="primary" size="lg" className="w-full" busy={busy} disabled={!s.data || !picked.size || !chosenModels.length}>Train {plural(chosenModels.length, "model")}</Button>
        <p className="text-[13px] text-dim">{!picked.size ? "Pick at least one column to learn from." : !chosenModels.length ? "Pick at least one model." : `${plural(picked.size, "column")}, about ${num(Math.round(d.rows * (1 - test)))} training rows, roughly ${fits} fits.`}</p>
      </div></Panel>
    </form>
  );
}

function ModelRow({ m, on, params, open, onOpen, onToggle, onParams }: { m: ModelSpec; on: boolean; params: Record<string, number>; open: boolean; onOpen: () => void; onToggle: () => void; onParams: (p: Record<string, number>) => void }) {
  return (
    <div className={cn("rounded-lg border transition-colors", on ? "border-c1/50 bg-c1/6" : "border-line")}>
      <div className="flex items-center gap-3 px-4 py-3"><label className="flex min-w-0 flex-1 cursor-pointer items-center gap-3"><input type="checkbox" className="size-4 shrink-0 accent-[#2f6fe0]" checked={on} onChange={onToggle} /><span className="min-w-0"><span className="block font-medium">{m.label}</span><span className="block text-[13px] text-dim">{m.blurb}</span></span></label>
        <button type="button" disabled={!on} aria-expanded={open && on} onClick={onOpen} className="flex items-center gap-1 rounded-md px-2 py-1 text-[13px] text-soft hover:text-ink disabled:opacity-35">Settings<ChevronDown className={cn("size-4 transition-transform", open && on && "rotate-180")} /></button></div>
      {open && on && <div className="grid gap-4 border-t border-line px-4 py-4 sm:grid-cols-2">{m.params.map((p) => <Field key={p.key} label={p.label} help={p.help}><Input type="number" className="num" min={p.min} max={p.max} step={p.kind === "int" ? 1 : "any"} value={params[p.key] ?? p.default} onChange={(e) => { const v = e.target.valueAsNumber; const n = { ...params }; if (Number.isNaN(v)) delete n[p.key]; else n[p.key] = v; onParams(n); }} /></Field>)}</div>}
    </div>
  );
}

function Unsupervised({ d, start, busy, kind }: Props & { kind: "clustering" | "anomaly" }) {
  const cols = usable(d).filter((c) => c.type !== "datetime");
  const [picked, setPicked] = useState(() => new Set(cols.filter((c) => c.type === "numeric").map((c) => c.name)));
  const [k, setK] = useState("");
  const [share, setShare] = useState(0.02);
  const live = cols.filter((c) => picked.has(c.name)).map((c) => c.name);
  const group = kind === "clustering";
  return (
    <form className="grid items-start gap-6 xl:grid-cols-[1fr_360px]" onSubmit={(e) => { e.preventDefault(); start({ task: kind, features: live, ...(group ? { k: k ? Number(k) : null } : { contamination: share }) }); }}>
      <Panel title={group ? "What makes rows similar?" : "What should count as unusual?"} hint={group ? "Pick the traits to group by. Leave out outcomes you want to compare between groups later." : "Rows are judged on the combination of these columns."}>
        <ul className="grid gap-x-6 sm:grid-cols-2">{cols.map((c) => <li key={c.name}><label className="flex cursor-pointer items-center gap-3 rounded-md px-1 py-2.5 hover:bg-raised"><input type="checkbox" className="size-4 accent-[#2f6fe0]" checked={picked.has(c.name)} onChange={() => { const n = new Set(picked); if (n.has(c.name)) n.delete(c.name); else n.add(c.name); setPicked(n); }} /><span className="min-w-0 flex-1 truncate">{c.name}</span><TypeTag type={c.type} /></label></li>)}</ul></Panel>
      <Panel title={group ? "K-means" : "Isolation forest"}><div className="space-y-5">
        {group ? <Field label="Number of groups" help="Automatic tries 2 to 8 and keeps the clearest separation."><Select value={k} onChange={(e) => setK(e.target.value)}><option value="">Automatic</option>{[2, 3, 4, 5, 6, 7, 8].map((n) => <option key={n}>{n}</option>)}</Select></Field>
          : <div><div className="mb-1 flex justify-between text-[13px]"><span className="text-soft">Share of rows to flag</span><span className="num">{pct(share, 1)}</span></div><Slider label="Share of rows to flag" min={0.005} max={0.1} step={0.005} value={share} onChange={setShare} /><p className="mt-1 text-[13px] text-dim">About {num(Math.round(d.rows * share))} rows.</p></div>}
        <Button type="submit" variant="primary" size="lg" className="w-full" busy={busy} disabled={live.length < 2}>{group ? "Find groups" : "Find unusual rows"}</Button>{live.length < 2 && <p className="text-[13px] text-dim">Pick at least two columns.</p>}
      </div></Panel>
    </form>
  );
}

function Forecast({ d, start, busy }: Props) {
  const dates = d.profile.columns.filter((c) => c.type === "datetime"), nums = d.profile.columns.filter((c) => c.type === "numeric");
  const [date, setDate] = useState(dates[0]?.name ?? ""), [value, setValue] = useState(nums.find((c) => /rentals|sales|revenue|count|total|amount/i.test(c.name))?.name ?? nums[0]?.name ?? "");
  const [freq, setFreq] = useState(""), [agg, setAgg] = useState("mean"), [h, setH] = useState(30);
  if (!dates.length || !nums.length) return <Empty title="Forecasting needs dates and numbers">This dataset has no {dates.length ? "number" : "date"} column. The City bike rentals sample is a good one to try.</Empty>;
  return (
    <form className="max-w-2xl" onSubmit={(e) => { e.preventDefault(); start({ task: "forecast", date, value, freq: freq || null, agg, horizon: h }); }}>
      <Panel title="What should be forecast?" hint="Three methods compete on up to eight past dates, as if each date were today. The most accurate one makes the forecast."><div className="grid gap-4 sm:grid-cols-2">
        <Field label="Date column"><Select value={date} onChange={(e) => setDate(e.target.value)}>{dates.map((c) => <option key={c.name}>{c.name}</option>)}</Select></Field><Field label="Value"><Select value={value} onChange={(e) => setValue(e.target.value)}>{nums.map((c) => <option key={c.name}>{c.name}</option>)}</Select></Field>
        <Field label="Time step"><Select value={freq} onChange={(e) => setFreq(e.target.value)}><option value="">Automatic</option><option value="D">Daily</option><option value="W">Weekly</option><option value="MS">Monthly</option></Select></Field><Field label="When a step has several rows"><Select value={agg} onChange={(e) => setAgg(e.target.value)}><option value="mean">Average them</option><option value="sum">Add them up</option></Select></Field>
        <Field label="Steps ahead"><Input type="number" min={1} max={365} value={h} onChange={(e) => setH(e.target.valueAsNumber || 1)} className="num" /></Field></div>
        <Button type="submit" variant="primary" size="lg" className="mt-6" busy={busy}>Create forecast</Button></Panel>
    </form>
  );
}
