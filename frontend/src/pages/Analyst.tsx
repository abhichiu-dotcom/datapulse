import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowUp, ChevronDown, Trash2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Markdown } from "@/components/Markdown";
import { Badge, Button, cn, ErrorNote, IconButton, Loading, PageHead, Tip } from "@/components/ui";
import { api, useSession } from "@/lib/api";
import { useCurrentDataset } from "@/lib/current";
import type { Message } from "@/lib/types";

const ASKS = ["What are the most important patterns in this dataset?", "Which variables are most strongly correlated?", "Are there any unusual observations?", "What factors appear to influence the target variable?", "Which machine learning model should I try?", "Explain these results in simple terms.", "What additional analysis should I perform?"];
const TOOL: Record<string, string> = { dataset_overview: "Dataset summary", column_details: "Column statistics", top_relationships: "Significance tests", strongest_correlations: "Correlations", unusual_rows: "Isolation forest", compare_groups: "Group comparison", target_drivers: "Feature ranking", model_results: "Saved experiments", recommend_models: "Model guidance" };

export default function Analyst() {
  const { data: d, id, error, isPending } = useCurrentDataset();
  const qc = useQueryClient();
  const session = useSession().data!;
  const [text, setText] = useState("");
  const end = useRef<HTMLDivElement>(null);
  const q = useQuery({ queryKey: ["messages", id], queryFn: () => api<Message[]>(`/datasets/${id}/analyst`) });
  const ask = useMutation({
    mutationFn: (question: string) => api<Message[]>(`/datasets/${id}/analyst`, { json: { question } }),
    onSuccess: (m) => qc.setQueryData<Message[]>(["messages", id], (old) => [...(old ?? []), ...m]), onError: (_, question) => setText(question),
  });
  const clear = useMutation({ mutationFn: () => api(`/datasets/${id}/analyst`, { method: "DELETE" }), onSuccess: () => qc.setQueryData(["messages", id], []) });
  const count = q.data?.length ?? 0;
  useEffect(() => { if (count || ask.isPending) end.current?.scrollIntoView({ block: "end", behavior: "smooth" }); }, [count, ask.isPending]);
  if (isPending || q.isPending) return <Loading />;
  if (error || q.error || !d) return <ErrorNote error={error ?? q.error} />;
  const llm = session.llm.configured && session.settings.use_llm;
  const send = (s: string) => { const t = s.trim(); if (t.length > 1 && !ask.isPending) { setText(""); ask.mutate(t); } };
  return (
    <div className="mx-auto max-w-3xl">
      <PageHead title="AI Analyst" sub={`Answers come from computed results on ${d.name}, version ${d.version}.`}>
        <Tip text={llm ? "Questions and computed summaries are sent to this model. Your file is not, though summaries can include column names, category labels and a few unusual values." : "No AI model is connected, so a built-in rules engine matches your question to an analysis. The README explains how to connect a model."}><span tabIndex={0}><Badge tone={llm ? "info" : "neutral"}>{llm ? session.llm.model : "Built-in engine"}</Badge></span></Tip>
        {count > 0 && <IconButton label="Clear conversation" onClick={() => clear.mutate()}><Trash2 className="size-4" /></IconButton>}</PageHead>
      {count === 0 && !ask.isPending && <div className="mb-6"><p className="mb-3 text-soft">Ask about the data in your own words, or start with one of these.</p><ul className="divide-y divide-line rounded-xl border border-line bg-panel">{ASKS.map((a) => <li key={a}><button onClick={() => send(a)} className="w-full px-5 py-3 text-left transition-colors hover:bg-raised">{a}</button></li>)}</ul></div>}
      <div className="space-y-7" aria-live="polite">{q.data!.map((m) => m.role === "user" ? <Mine key={m.id} text={m.content} /> : <Answer key={m.id} m={m} />)}
        {ask.isPending && <><Mine text={ask.variables} /><p className="animate-[shimmer_1.6s_ease-in-out_infinite] text-dim">Running the numbers…</p></>}<ErrorNote error={ask.error} /></div>
      <div ref={end} className="h-24" />
      <form onSubmit={(e) => { e.preventDefault(); send(text); }} className="sticky bottom-4">
        {count > 0 && <div className="mb-2 flex gap-2 overflow-x-auto pb-1">{ASKS.filter((a) => !q.data!.some((m) => m.content === a)).slice(0, 4).map((a) => <button key={a} type="button" onClick={() => send(a)} className="shrink-0 rounded-lg border border-line-strong bg-panel px-3 py-1.5 text-[13px] text-soft hover:text-ink">{a}</button>)}</div>}
        <div className="flex items-end gap-2 rounded-2xl border border-line-strong bg-raised p-2 shadow-xl focus-within:border-c1"><textarea aria-label="Your question" rows={1} maxLength={1000} value={text} onChange={(e) => setText(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); send(text); } }} placeholder={`Ask about ${d.name}`} className="max-h-40 min-h-9 flex-1 resize-none bg-transparent px-3 py-2 outline-none placeholder:text-dim" /><Button type="submit" variant="primary" aria-label="Send" disabled={text.trim().length < 2 || ask.isPending} className="size-9 px-0"><ArrowUp className="size-4" /></Button></div>
      </form>
    </div>
  );
}
const Mine = ({ text }: { text: string }) => <div className="ml-auto w-fit max-w-[85%] rounded-2xl rounded-br-md bg-raised px-4 py-2.5">{text}</div>;
function Answer({ m }: { m: Message }) {
  const [open, setOpen] = useState(false);
  const { evidence = [], unsupported = [], engine, fallback, model } = m.meta;
  return (
    <article><Markdown text={m.content} />
      {unsupported.length > 0 && <p className="mt-3 rounded-lg border border-warn/40 px-3 py-2 text-[13px] text-warn">Check before using: {unsupported.join(", ")} couldn't be matched to a computed result.</p>}
      <div className="mt-3 text-[13px] text-dim">{evidence.length > 0 && <button aria-expanded={open} onClick={() => setOpen(!open)} className="inline-flex items-center gap-1 rounded text-link hover:underline">Evidence: {[...new Set(evidence.map((e) => TOOL[e.tool] ?? e.tool))].join(", ")}<ChevronDown className={cn("size-3.5 transition-transform", open && "rotate-180")} /></button>}
        {fallback ? <span className="block">The AI model didn't respond, so the built-in engine answered.</span> : engine === "llm" && <span className="block">Written by {model}.</span>}</div>
      {open && evidence.map((e, i) => <details key={i} open={evidence.length === 1} className="mt-2 rounded-lg border border-line bg-panel"><summary className="px-3 py-2 text-[13px]">{TOOL[e.tool] ?? e.tool}{Object.keys(e.args).length > 0 && <span className="num ml-2 text-dim">{Object.entries(e.args).map(([k, v]) => `${k}: ${v}`).join(", ")}</span>}</summary><pre className="num max-h-72 overflow-auto border-t border-line p-3 text-xs text-soft">{JSON.stringify(e.result, (_, v) => (typeof v === "number" ? Number(v.toPrecision(6)) : v), 2)}</pre></details>)}
    </article>
  );
}
