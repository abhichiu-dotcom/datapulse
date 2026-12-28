import { ArrowRight, Plus } from "lucide-react";
import { Link, useOutletContext } from "react-router-dom";
import { ImportPanel } from "@/components/Import";
import { useGuide } from "@/components/Guide";
import { Pulse } from "@/components/Pulse";
import { Badge, Button, ErrorNote, Loading, PageHead, Panel, qualityColor, Stat } from "@/components/ui";
import { useOverview, useSession } from "@/lib/api";
import { ago, metricLabel, metricValue, MODEL, num, plural } from "@/lib/format";
import type { DatasetBrief, ExperimentBrief } from "@/lib/types";

export function StatusBadge({ e }: { e: Pick<ExperimentBrief, "status" | "progress"> }) {
  if (e.status === "done") return <Badge tone="good">Done</Badge>;
  if (e.status === "failed") return <Badge tone="bad">Failed</Badge>;
  return <Badge tone="info">{e.status === "queued" ? "Queued" : `Training ${e.progress}%`}</Badge>;
}
const TASKS = { regression: "Regression", classification: "Classification", clustering: "Clustering", anomaly: "Anomalies", forecast: "Forecast" };
export const taskLabel = (t: ExperimentBrief["task"]) => TASKS[t];

export default function Overview() {
  const { add } = useOutletContext<{ add: () => void }>();
  const guide = useGuide();
  const q = useOverview();
  const name = useSession().data?.settings.display_name;
  if (q.isPending) return <Loading />;
  if (q.error) return <ErrorNote error={q.error} retry={() => void q.refetch()} />;
  const { datasets, experiments, totals } = q.data;
  if (!datasets.length)
    return <div className="mx-auto max-w-2xl"><PageHead title={name ? `Welcome, ${name}` : "Add your first dataset"} sub="Files are parsed on the server and only visible to this browser's workspace." />
      <Panel><ImportPanel /></Panel>{!guide.state.on && <p className="mt-5 text-dim">Prefer to be shown around? <button className="text-link hover:underline" onClick={guide.start}>Take the guided demo</button>.</p>}</div>;
  return (
    <>
      <PageHead title={name ? `Welcome back, ${name}` : "Overview"}><Button onClick={guide.start}>Guided demo</Button><Button variant="primary" onClick={add}><Plus className="size-4" />Add a dataset</Button></PageHead>
      <Panel className="mb-6"><div className="grid grid-cols-2 gap-6 md:grid-cols-4">
        <Stat label="Datasets" value={num(totals.datasets)} note={plural(totals.rows, "row")} /><Stat label="Average quality" value={totals.quality ?? "–"} note="out of 100" />
        <Stat label="Experiments" value={num(totals.experiments)} /><Stat label="Models trained" value={num(totals.models)} note="not counting baselines" /></div></Panel>
      <div className="grid gap-6 xl:grid-cols-[1.25fr_1fr]">
        <section><h2 className="mb-3 text-[15px] font-semibold">Datasets</h2><div className="space-y-3">{datasets.map((d) => <DatasetCard key={d.id} d={d} />)}</div></section>
        <section><div className="mb-3 flex justify-between"><h2 className="text-[15px] font-semibold">Recent experiments</h2>{experiments.length > 0 && <Link to="/app/experiments" className="text-[13px] text-link hover:underline">See all</Link>}</div>
          {experiments.length ? <ul className="divide-y divide-line rounded-xl border border-line bg-panel">{experiments.map((e) => <li key={e.id}><Link to={`/app/experiments/${e.id}`} className="grid grid-cols-[1fr_auto] gap-x-4 px-5 py-3.5 transition-colors first:rounded-t-xl hover:bg-raised"><span className="truncate font-medium">{e.name}</span>{e.status === "done" ? <span className="num text-right">{metricValue(e.primary!, e.score)}</span> : <StatusBadge e={e} />}<span className="truncate text-[13px] text-dim">{e.best ? MODEL[e.best] : taskLabel(e.task)}, {ago(e.created_at)}</span><span className="text-right text-[13px] text-dim">{e.status === "done" && metricLabel(e.primary)}</span></Link></li>)}</ul>
            : <div className="rounded-xl border border-dashed border-line-strong p-6 text-dim">Nothing trained yet. <Link className="text-link hover:underline" to={`/app/d/${datasets[0]!.id}/studio`}>Open ML Studio</Link> to train your first model.</div>}</section>
      </div>
    </>
  );
}
function DatasetCard({ d }: { d: DatasetBrief }) {
  return (
    <Link to={`/app/d/${d.id}/explore`} className="group block rounded-xl border border-line bg-panel p-5 transition-colors hover:border-line-strong">
      <div className="flex items-start justify-between gap-4"><div className="min-w-0"><h3 className="truncate text-[16px] font-semibold">{d.name}</h3><p className="text-[13px] text-dim">{num(d.rows)} rows, {d.columns} columns{d.version > 1 && `, version ${d.version}`}. Updated {ago(d.updated_at)}</p></div>
        <span className="flex items-center gap-2 text-right"><span className="num text-lg" style={{ color: qualityColor(d.quality) }}>{d.quality}</span><ArrowRight className="size-4 text-dim transition-transform group-hover:translate-x-0.5" /></span></div>
      <Pulse columns={d.pulse} height={40} className="mt-4" />
    </Link>
  );
}
