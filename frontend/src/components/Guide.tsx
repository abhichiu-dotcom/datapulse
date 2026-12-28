import { Check, Minus, X } from "lucide-react";
import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { api, useDataset, useExperiments, useImport, useOperations, useTrain } from "@/lib/api";
import type { Message, Suggestions } from "@/lib/types";
import { Button, cn, ErrorNote, IconButton } from "./ui";
import { useMutation, useQueryClient } from "@tanstack/react-query";

interface GuideState { on: boolean; dataset: string | null; step: number; seen: string[] }
const OFF: GuideState = { on: false, dataset: null, step: 0, seen: [] };
const KEY = "datapulse.guide";
const Ctx = createContext<{ state: GuideState; set: (p: Partial<GuideState>) => void; start: () => void }>({ state: OFF, set: () => {}, start: () => {} });
export const useGuide = () => useContext(Ctx);

export function GuideProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<GuideState>(() => { try { return JSON.parse(sessionStorage.getItem(KEY) ?? "") as GuideState; } catch { return OFF; } });
  useEffect(() => { try { sessionStorage.setItem(KEY, JSON.stringify(state)); } catch { /* storage is optional */ } }, [state]);
  return <Ctx.Provider value={{ state, set: (p) => setState((s) => ({ ...s, ...p })), start: () => setState({ ...OFF, on: true }) }}>{children}</Ctx.Provider>;
}

/** A walkthrough that performs each step for real and ticks it off from real state. */
export function GuidePanel() {
  const { state, set } = useGuide();
  const nav = useNavigate();
  const { pathname } = useLocation();
  const qc = useQueryClient();
  const id = state.dataset ?? "";
  const ds = useDataset(state.on && state.dataset ? id : undefined);
  const exps = useExperiments(state.on && state.dataset ? id : undefined);
  const exp = state.dataset ? exps.data?.find((e) => e.task === "classification") : undefined;
  const load = useImport((d) => { set({ dataset: d.id, step: 1 }); nav(`/app/d/${d.id}/explore`); });
  const clean = useOperations(id);
  const train = useTrain((e) => nav(`/app/experiments/${e.id}`));
  const plan = useMutation({
    mutationFn: async () => {
      const s = await api<Suggestions>(`/datasets/${id}/feature-suggestions?target=churned`);
      return train.mutateAsync({ dataset_id: id, task: "classification", target: "churned", name: "Who cancels?", features: s.items.filter((i) => i.suggested).map((i) => i.feature), models: ["logistic", "tree", "forest", "boosting"].map((key) => ({ key })) });
    },
  });
  const ask = useMutation({
    mutationFn: () => api<Message[]>(`/datasets/${id}/analyst`, { json: { question: "Explain these results in simple terms." } }),
    onSuccess: () => { void qc.invalidateQueries({ queryKey: ["messages", id] }); set({ seen: [...state.seen, "ask"] }); nav(`/app/d/${id}/analyst`); },
  });
  const [small, setSmall] = useState(false);
  if (!state.on) return null;

  const see = (key: string, to: string) => () => { set({ seen: [...new Set([...state.seen, key])] }); nav(to); };
  const urgent = ds.data?.profile.recommendations.filter((r) => r.severity === "high" || r.id === "clip_outliers:monthly_fee").map((r) => r.operation) ?? [];
  const best = exp?.runs.find((r) => r.model === exp.best);
  const steps = [
    { title: "Load a messy dataset", body: "2,400 subscribers of a fictional streaming service. Some cancelled. It has duplicates, gaps and typos, like real data.", action: "Load it", done: !!state.dataset, run: () => load.mutate("retention"), busy: load.isPending, error: load.error },
    { title: "Fix what matters", body: "This removes duplicate rows, merges spellings such as “BASIC” and “Basic”, and caps nine fees with a misplaced decimal point. You can undo every step.", action: "Apply the fixes", done: (ds.data?.versions.length ?? 0) > 1, run: () => { nav(`/app/d/${id}/explore`); clean.mutate({ operations: urgent }); }, busy: clean.isPending || !ds.data, error: clean.error },
    { title: "See what's connected", body: "Every pair of columns gets a suitable significance test, then a correction for testing so many at once.", action: "Show the patterns", done: state.seen.includes("patterns"), run: see("patterns", `/app/d/${id}/visualize?view=patterns`) },
    { title: "Train four models", body: "All four predict who cancels, using the same folds. A fifth just guesses, to show what they have to beat.", action: "Start training", done: exp?.status === "done", run: () => plan.mutate(), busy: plan.isPending || (!!exp && exp.status !== "done" && exp.status !== "failed"), error: plan.error ?? (exp?.status === "failed" ? exp.error : null) },
    { title: "Read the results", body: "The winner is picked by cross-validation, then scored once on rows it never saw. Try the cut-off slider to trade missed cancellations for false alarms.", action: "Open the results", done: state.seen.includes("results"), run: see("results", `/app/experiments/${exp?.id}?tab=performance`) },
    { title: "Predict one person", body: "Change a subscriber's details and watch the estimate move. It also shows what pushed it up or down.", action: "Open the predictor", done: state.seen.includes("predict"), run: see("predict", `/app/experiments/${exp?.id}?tab=predict&run=${best?.id}`) },
    { title: "Ask in plain words", body: "The analyst answers from computed results and shows its evidence.", action: "Ask it to explain", done: state.seen.includes("ask"), run: () => ask.mutate(), busy: ask.isPending, error: ask.error },
  ];
  const at = steps.findIndex((s) => !s.done);
  const cur = steps[at === -1 ? steps.length - 1 : at]!;
  if (small) return <Button variant="primary" className="fixed right-4 bottom-4 z-40 shadow-2xl" onClick={() => setSmall(false)}>{at === -1 ? "Demo finished" : `Demo: step ${at + 1} of ${steps.length}`}</Button>;
  return (
    <aside aria-label="Guided demo" className="fixed right-4 bottom-4 z-40 w-[min(360px,calc(100vw-2rem))] rounded-2xl border border-line-strong bg-raised p-5 shadow-2xl">
      <div className="mb-3 flex items-center justify-between"><ol className="flex gap-1.5" aria-label={`Step ${at === -1 ? steps.length : at + 1} of ${steps.length}`}>{steps.map((s, i) => <li key={s.title} title={s.title} className={cn("grid size-5 place-items-center rounded-full border text-[11px]", s.done ? "border-good/60 text-good" : i === at ? "border-c1 text-ink" : "border-line-strong text-dim")}>{s.done ? <Check className="size-3" /> : i + 1}</li>)}</ol>
        <span className="-mr-2 flex"><IconButton label="Minimise the guide" onClick={() => setSmall(true)}><Minus className="size-4" /></IconButton><IconButton label="Close the guide" onClick={() => set(OFF)}><X className="size-4" /></IconButton></span></div>
      {at === -1
        ? <><h2 className="font-semibold">That's the whole workflow</h2><p className="mt-1 text-soft">You cleaned a dataset, tested its patterns, trained and checked models, made a prediction and got an explanation. Next, try it on your own data.</p><Button variant="primary" className="mt-4" onClick={() => { set(OFF); nav("/app"); }}>Go to the overview</Button></>
        : <><h2 className="font-semibold">{cur.title}</h2><p className="mt-1 text-soft">{cur.body}</p><ErrorNote className="mt-3" error={cur.error} />
          <div className="mt-4 flex items-center gap-3"><Button variant="primary" busy={cur.busy} onClick={cur.run}>{cur.busy && at === 3 ? `Training ${exp?.progress ?? 0}%` : cur.action}</Button>{at === 3 && exp && !pathname.includes(exp.id) && <Button variant="ghost" onClick={() => nav(`/app/experiments/${exp.id}`)}>Watch it</Button>}</div></>}
    </aside>
  );
}
