import { useQuery } from "@tanstack/react-query";
import { ArrowRight } from "lucide-react";
import { motion, useReducedMotion } from "motion/react";
import { useNavigate } from "react-router-dom";
import { useGuide } from "@/components/Guide";
import { Pulse } from "@/components/Pulse";
import { Logo } from "@/components/Shell";
import { Bar, Button, LinkButton, qualityColor, Skeleton } from "@/components/ui";
import { api } from "@/lib/api";
import { num } from "@/lib/format";
import type { Showcase } from "@/lib/types";

const CHECKS = [
  ["Clean without fear", "Each fix is a new version with a plain description. Compare scores, step back, or export at any point."],
  ["Patterns that survive testing", "Every pair of columns gets a test that suits its types, then a correction for running so many at once."],
  ["Models scored on rows they never saw", "Filling gaps, scaling and encoding are learned inside each fold. The held-out rows never help pick the winner."],
  ["Predictions with a margin", "Number predictions carry a 90% range, and you can see how often that range held on unseen data."],
  ["Answers with receipts", "The analyst can only quote computed results. It shows them, and flags any figure it can't trace."],
];

export default function Landing() {
  const still = useReducedMotion();
  const nav = useNavigate();
  const guide = useGuide();
  const demo = useQuery({ queryKey: ["showcase"], queryFn: () => api<Showcase>("/showcase"), staleTime: Infinity });
  const s = demo.data;
  const tour = () => { guide.start(); nav("/app"); };
  return (
    <div className="mx-auto max-w-[1180px] px-5 sm:px-8">
      <header className="flex h-20 items-center justify-between"><Logo /><LinkButton to="/app" variant="ghost">Open the app</LinkButton></header>
      <main>
        <section className="pt-12 pb-14 sm:pt-20">
          <h1 className="max-w-[17ch] text-[clamp(2.5rem,6.4vw,4.75rem)] leading-[1.02] font-semibold tracking-[-0.035em]">See what your data says, and how sure to be.</h1>
          <p className="mt-6 max-w-[56ch] text-lg text-soft">Upload a spreadsheet. DataPulse cleans it, tests its patterns, trains models and tells you how far to trust each result.</p>
          <div className="mt-8 flex flex-wrap gap-3"><Button variant="primary" size="lg" onClick={tour}>Take the guided demo <ArrowRight className="size-4" /></Button><LinkButton to="/app" size="lg">Use your own data</LinkButton></div>
        </section>
        <motion.section aria-label="Demo dataset at a glance" initial={still ? false : { opacity: 0, y: 18 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5, ease: "easeOut" }} className="rounded-2xl border border-line bg-panel">
          {s ? <>
            <div className="border-b border-line p-5 sm:p-7"><div className="mb-5 flex flex-wrap items-baseline justify-between gap-2"><h2 className="text-[15px] font-semibold">{s.name}</h2><p className="text-[13px] text-dim">{num(s.rows)} rows, {s.columns.length} columns. Synthetic sample data, analysed live.</p></div>
              <Pulse interactive height={120} columns={s.columns.map((c) => ({ name: c.name, type: c.type, missing_pct: c.missing_pct, counts: c.stats.histogram?.counts ?? c.stats.top?.map((t) => t.count) ?? [1] }))} /></div>
            <div className="grid md:grid-cols-[260px_1fr]">
              <div className="border-b border-line p-5 sm:p-7 md:border-r md:border-b-0"><p className="text-[13px] text-dim">Data quality</p><p className="mt-1 text-5xl font-semibold tracking-tight">{s.quality.score}<span className="text-lg text-dim"> / 100</span></p>
                <ul className="mt-5 space-y-3">{s.quality.components.map((c) => <li key={c.name}><div className="mb-1 flex justify-between text-[13px]"><span className="text-soft">{c.name}</span><span className="num text-dim">{c.score.toFixed(0)}</span></div><Bar value={c.score / 100} color={qualityColor(c.score)} /></li>)}</ul></div>
              <div className="p-5 sm:p-7"><p className="text-[13px] text-dim">{s.tested} pairs tested, {s.significant} held up after correction. The strongest:</p>
                <ul className="mt-4 divide-y divide-line">{s.relationships.map((r) => <li key={r.a + r.b} className="grid grid-cols-[1fr_90px] items-center gap-4 py-3 sm:grid-cols-[1fr_140px_44px]"><span className="min-w-0"><span className="block truncate">{r.a} <span className="text-dim">and</span> {r.b}</span><span className="text-[13px] text-dim">{r.test}, {r.strength}</span></span><Bar value={r.effect} /><span className="num hidden text-right text-dim sm:block">{r.effect.toFixed(2)}</span></li>)}</ul></div>
            </div></>
            : demo.error ? <p className="p-7 text-dim">The live sample couldn't load. The server may still be starting.</p> : <div className="space-y-4 p-7"><Skeleton className="h-28" /><Skeleton className="h-48" /></div>}
        </motion.section>
        <section className="grid gap-x-16 gap-y-10 py-20 lg:grid-cols-[1fr_1.7fr]">
          <h2 className="max-w-[16ch] text-3xl leading-tight font-semibold tracking-[-0.02em]">Built to catch the mistakes that make results look good</h2>
          <dl className="divide-y divide-line border-y border-line">{CHECKS.map(([t, d]) => <div key={t} className="grid gap-1 py-5 sm:grid-cols-[220px_1fr] sm:gap-8"><dt className="font-semibold">{t}</dt><dd className="text-soft">{d}</dd></div>)}</dl>
        </section>
        <section className="mb-20 flex flex-wrap items-center justify-between gap-6 rounded-2xl border border-line bg-panel p-7 sm:p-10"><div><h2 className="text-2xl font-semibold tracking-tight">Seven steps, from messy file to prediction</h2><p className="mt-1 text-soft">The guided demo runs the real thing on sample data.</p></div><Button variant="primary" size="lg" onClick={tour}>Start the demo</Button></section>
      </main>
      <footer className="flex flex-wrap justify-between gap-3 border-t border-line py-8 text-[13px] text-dim"><span>Sample datasets are synthetic. This is a public demo, so don't upload private data.</span><a className="text-link hover:underline" href="https://github.com/abhichiu-dotcom/datapulse">Source code on GitHub</a></footer>
    </div>
  );
}
