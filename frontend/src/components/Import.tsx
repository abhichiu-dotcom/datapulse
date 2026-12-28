import { FileUp } from "lucide-react";
import { useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { useDemos, useImport, useSession } from "@/lib/api";
import { num } from "@/lib/format";
import { cn, Dialog, ErrorNote } from "./ui";

export function ImportPanel({ onDone }: { onDone?: () => void }) {
  const nav = useNavigate();
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const demos = useDemos();
  const limits = useSession().data?.limits;
  const load = useImport((d) => { onDone?.(); nav(`/app/d/${d.id}/explore`); });
  const isFile = load.variables instanceof File;
  const take = (f?: File | null) => { if (f && !load.isPending) load.mutate(f); };
  return (
    <div className="space-y-4">
      <button type="button" disabled={load.isPending} onClick={() => input.current?.click()} onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); setOver(false); take(e.dataTransfer.files[0]); }}
        className={cn("flex w-full flex-col items-center gap-1 rounded-xl border border-dashed px-6 py-9 text-center transition-colors", over ? "border-c1 bg-c1/10" : "border-line-strong hover:border-dim")}>
        <FileUp className="mb-1 size-6 text-link" />
        <span className="font-semibold">{load.isPending && isFile ? `Reading ${(load.variables as File).name}…` : "Drop a file here, or choose one"}</span>
        <span className="text-[13px] text-dim">CSV, TSV, JSON or Excel{limits && `, up to ${limits.max_upload_mb} MB and ${num(limits.max_rows)} rows`}</span>
      </button>
      <input ref={input} type="file" accept=".csv,.tsv,.json,.xlsx" className="sr-only" tabIndex={-1} aria-label="Dataset file" onChange={(e) => { take(e.target.files?.[0]); e.target.value = ""; }} />
      <ErrorNote error={load.error} />
      <div><h3 className="mb-2 text-[13px] text-dim">No file handy? Start with sample data</h3>
        <div className="grid gap-2 sm:grid-cols-2">{demos.data?.map((d) => (
          <button key={d.key} type="button" disabled={load.isPending} onClick={() => load.mutate(d.key)} className="rounded-xl border border-line bg-ground/50 p-4 text-left transition-colors hover:border-line-strong hover:bg-raised disabled:opacity-60">
            <span className="block font-semibold">{load.isPending && load.variables === d.key ? "Loading…" : d.name}</span><span className="mt-1 block text-[13px] text-dim">{d.description}</span><span className="mt-2 block text-[13px] text-soft">{d.good_for}</span>
          </button>))}</div></div>
    </div>
  );
}
export function ImportDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (o: boolean) => void }) {
  return <Dialog wide open={open} onOpenChange={onOpenChange} title="Add a dataset"><ImportPanel onDone={() => onOpenChange(false)} /></Dialog>;
}
