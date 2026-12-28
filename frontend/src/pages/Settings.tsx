import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Badge, Button, ErrorNote, Field, Input, PageHead, Panel, Slider, Switch } from "@/components/ui";
import { api, useSession } from "@/lib/api";
import { num, pct } from "@/lib/format";
import type { Session, Settings } from "@/lib/types";

export default function SettingsPage() {
  const s = useSession().data!;
  const qc = useQueryClient();
  const [v, setV] = useState<Settings>(s.settings);
  const save = useMutation({ mutationFn: () => api<Session>("/settings", { method: "PUT", json: v }), onSuccess: (r) => qc.setQueryData(["session"], r) });
  const set = (p: Partial<Settings>) => { setV({ ...v, ...p }); save.reset(); };
  const dirty = JSON.stringify(v) !== JSON.stringify(s.settings);
  return (
    <form className="mx-auto max-w-2xl" onSubmit={(e) => { e.preventDefault(); save.mutate(); }}>
      <PageHead title="Settings" /><div className="space-y-6">
        <Panel title="Profile"><div className="grid gap-4 sm:grid-cols-2"><Field label="Name"><Input value={v.display_name} maxLength={80} autoComplete="name" onChange={(e) => set({ display_name: e.target.value })} /></Field><Field label="Role"><Input value={v.role} maxLength={80} placeholder="Data analyst" onChange={(e) => set({ role: e.target.value })} /></Field></div></Panel>
        <Panel title="Experiment defaults" hint="ML Studio starts from these. You can change them for each experiment."><div className="space-y-5">
          <div><div className="mb-1 flex justify-between text-[13px]"><span className="text-soft">Rows held back for the final test</span><span className="num">{pct(v.default_test_size, 0)}</span></div><Slider label="Default hold-out share" min={0.1} max={0.4} step={0.05} value={v.default_test_size} onChange={(x) => set({ default_test_size: Number(x.toFixed(2)) })} /></div>
          <div><div className="mb-1 flex justify-between text-[13px]"><span className="text-soft">Cross-validation folds</span><span className="num">{v.default_cv_folds}</span></div><Slider label="Default folds" min={3} max={10} step={1} value={v.default_cv_folds} onChange={(x) => set({ default_cv_folds: x })} /></div>
          <Field label="Random seed" className="max-w-40"><Input type="number" min={0} max={2147483647} className="num" value={v.default_seed} onChange={(e) => set({ default_seed: e.target.valueAsNumber || 0 })} /></Field></div></Panel>
        <Panel title="AI Analyst" actions={<Badge tone={s.llm.configured ? "good" : "neutral"}>{s.llm.configured ? `${s.llm.model} connected` : "No model connected"}</Badge>}>
          {s.llm.configured ? <Switch checked={v.use_llm} onChange={(x) => set({ use_llm: x })} label="Use the AI model" help="Sends your question and computed summaries to the provider. When off, the built-in engine answers and nothing leaves the server." /> : <p className="max-w-[62ch] text-soft">The built-in engine is answering. To connect a model, set the provider and key as environment variables on the server, as the README explains. Keys never reach the browser.</p>}</Panel>
        <Panel title="Display"><Switch checked={v.reduce_motion} onChange={(x) => set({ reduce_motion: x })} label="Reduce motion" help="Turns off animations here, whatever your system setting." /></Panel>
        <Panel title="This workspace"><p className="max-w-[62ch] text-soft">Your workspace belongs to this browser through a private cookie. There's no account or password, so clearing cookies means losing access to it. Files can be up to {s.limits.max_upload_mb} MB, {num(s.limits.max_rows)} rows and {num(s.limits.max_columns)} columns.</p></Panel>
      </div>
      <div className="sticky bottom-4 mt-6 flex items-center gap-3"><Button type="submit" variant="primary" busy={save.isPending} disabled={!dirty}>Save settings</Button>{save.isSuccess && <span className="text-good">Saved</span>}<ErrorNote error={save.error} /></div>
    </form>
  );
}
