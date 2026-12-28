import { useQueryClient } from "@tanstack/react-query";
import { BarChart3, Bot, FlaskConical, History, LayoutGrid, Menu, Plus, Settings2, Table2, X } from "lucide-react";
import { Suspense, useEffect, useState } from "react";
import { Link, NavLink, Outlet, useLocation, useNavigate, useParams } from "react-router-dom";
import { useDatasets, useSession } from "@/lib/api";
import { remember, remembered } from "@/lib/current";
import { GuidePanel } from "./Guide";
import { ImportDialog } from "./Import";
import { Button, cn, ErrorNote, Loading, Select } from "./ui";

export function Logo({ className }: { className?: string }) {
  return <span className={cn("inline-flex items-center gap-2 text-[16px] font-semibold tracking-tight", className)}><svg viewBox="0 0 24 24" className="size-6" aria-hidden><g strokeWidth="2.6" strokeLinecap="round"><path d="M3 10v4" stroke="var(--color-c2)" /><path d="M9 6v12" stroke="var(--color-c1)" /><path d="M15 9v6" stroke="var(--color-c1)" /><path d="M21 4v16" stroke="var(--color-c3)" /></g></svg>DataPulse</span>;
}
const VIEWS = [
  { to: "explore", label: "Explorer", icon: Table2 }, { to: "visualize", label: "Visualize", icon: BarChart3 },
  { to: "studio", label: "ML Studio", icon: FlaskConical }, { to: "analyst", label: "AI Analyst", icon: Bot },
];

export default function Shell() {
  const session = useSession();
  const [menu, setMenu] = useState(false);
  const [adding, setAdding] = useState(false);
  const loc = useLocation();
  useEffect(() => { setMenu(false); window.scrollTo(0, 0); }, [loc.pathname]);
  useEffect(() => { document.documentElement.classList.toggle("reduce-motion", !!session.data?.settings.reduce_motion); }, [session.data]);
  if (session.isPending) return <div className="mx-auto max-w-xl p-10"><Loading label="Opening your workspace" /></div>;
  if (session.error) return <div className="mx-auto max-w-xl p-10"><Logo className="mb-6" /><ErrorNote error={session.error} retry={() => void session.refetch()} /></div>;
  return (
    <div className="min-h-dvh lg:pl-60">
      <a href="#main" className="sr-only focus:not-sr-only focus:fixed focus:top-3 focus:left-3 focus:z-60 focus:rounded-lg focus:bg-raised focus:px-4 focus:py-2">Skip to content</a>
      <header className="sticky top-0 z-30 flex h-14 items-center justify-between border-b border-line bg-ground px-4 lg:hidden"><Link to="/app"><Logo /></Link><button aria-label={menu ? "Close menu" : "Open menu"} aria-expanded={menu} onClick={() => setMenu(!menu)} className="grid size-10 place-items-center rounded-lg hover:bg-raised">{menu ? <X className="size-5" /> : <Menu className="size-5" />}</button></header>
      <Sidebar open={menu} onAdd={() => setAdding(true)} name={session.data.settings.display_name} />
      {menu && <button aria-label="Close menu" className="fixed inset-0 z-30 bg-black/60 lg:hidden" onClick={() => setMenu(false)} />}
      <main id="main" className="mx-auto max-w-[1320px] px-4 pt-7 pb-28 sm:px-8"><Suspense fallback={<Loading />}><Outlet context={{ add: () => setAdding(true) }} /></Suspense></main>
      <ImportDialog open={adding} onOpenChange={setAdding} />
      <GuidePanel />
    </div>
  );
}

function Sidebar({ open, onAdd, name }: { open: boolean; onAdd: () => void; name: string }) {
  const { id } = useParams();
  const loc = useLocation();
  const nav = useNavigate();
  const qc = useQueryClient();
  const datasets = useDatasets();
  const list = datasets.data ?? [];
  const cur = list.find((d) => d.id === (id && loc.pathname.includes("/d/") ? id : remembered())) ?? list[0];
  useEffect(() => { if (datasets.data && !datasets.data.length) remember(null); }, [datasets.data]);
  const item = "flex h-9 items-center gap-3 rounded-lg px-3 text-dim transition-colors hover:bg-raised hover:text-ink";
  const on = ({ isActive }: { isActive: boolean }) => cn(item, isActive && "bg-raised text-ink");
  return (
    <nav aria-label="Main" className={cn("fixed inset-y-0 left-0 z-40 flex w-60 flex-col border-r border-line bg-panel px-3 py-4 transition-transform lg:translate-x-0", open ? "translate-x-0" : "-translate-x-full max-lg:invisible")}>
      <Link to="/" className="mb-6 px-3"><Logo /></Link>
      <NavLink to="/app" end className={on}><LayoutGrid className="size-4" />Overview</NavLink>
      <NavLink to="/app/experiments" className={on}><History className="size-4" />Experiments</NavLink>
      <div className="mt-6 mb-2 flex items-center justify-between px-3 text-xs text-dim">Dataset<button onClick={onAdd} className="inline-flex items-center gap-1 rounded text-link hover:underline"><Plus className="size-3.5" />Add</button></div>
      {cur ? <>
        <Select aria-label="Current dataset" className="mb-2 h-10 bg-raised font-medium" value={cur.id} onChange={(e) => { const to = e.target.value; remember(to); void qc.invalidateQueries({ queryKey: ["datasets"] }); nav(`/app/d/${to}/${VIEWS.find((v) => loc.pathname.endsWith(`/${v.to}`))?.to ?? "explore"}`); }}>{list.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}</Select>
        {VIEWS.map((v) => <NavLink key={v.to} to={`/app/d/${cur.id}/${v.to}`} className={on}><v.icon className="size-4" />{v.label}</NavLink>)}
      </> : <div className="px-3 text-[13px] text-dim">{datasets.isPending ? "Loading…" : <><p className="mb-3">Add a dataset to explore, chart and model it.</p><Button size="sm" onClick={onAdd}>Add a dataset</Button></>}</div>}
      <NavLink to="/app/settings" className={(s) => cn(on(s), "mt-auto")}><Settings2 className="size-4" /><span className="truncate">{name ? `${name} · Settings` : "Settings"}</span></NavLink>
    </nav>
  );
}
