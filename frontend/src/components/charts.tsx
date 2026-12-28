import { useState, type ReactNode } from "react";
import {
  Area, Bar as RBar, CartesianGrid, Cell, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Scatter, Tooltip, XAxis, YAxis,
} from "recharts";
import { day, METRIC, num, pct, short } from "@/lib/format";
import type { Artifacts, Box, ChartData, Correlations, CvMetric, RuleNode, XY } from "@/lib/types";
import { cn } from "./ui";

export const SERIES = ["var(--color-c1)", "var(--color-c2)", "var(--color-c3)", "var(--color-c4)", "var(--color-c5)"];
export const seriesColor = (i: number, name?: string) => (name === "Other" ? "#6d7482" : SERIES[i] ?? "#6d7482");
const AXIS = { stroke: "var(--color-line-strong)", tick: { fill: "var(--color-dim)", fontSize: 12 }, tickLine: false } as const;
const grid = <CartesianGrid stroke="var(--color-line)" vertical={false} />;
const MARGIN = { top: 8, right: 16, bottom: 22, left: 6 };
const axisLabel = (value: string) => ({ value, position: "insideBottom" as const, offset: -14, fill: "var(--color-dim)", fontSize: 12 });
const yLabel = (value: string) => ({ value, angle: -90, position: "insideLeft" as const, offset: 4, fill: "var(--color-dim)", fontSize: 12, style: { textAnchor: "middle" as const } });

export function Frame({ height = 300, label, children }: { height?: number; label: string; children: ReactNode }) {
  return <figure aria-label={label} className="m-0 min-w-0"><ResponsiveContainer width="100%" height={height}>{children as never}</ResponsiveContainer></figure>;
}
export function TipBox({ title, rows }: { title?: ReactNode; rows: { label: string; value: ReactNode; color?: string }[] }) {
  return (
    <div className="rounded-lg border border-line-strong bg-raised px-3 py-2 text-[13px] shadow-xl">
      {title && <div className="mb-1 text-dim">{title}</div>}
      {rows.map((r, i) => <div key={i} className="flex items-center gap-2">{r.color && <i className="size-2 rounded-[2px]" style={{ background: r.color }} />}<span className="text-soft">{r.label}</span><span className="num ml-auto pl-4 text-ink">{r.value}</span></div>)}
    </div>
  );
}
// Recharts hands tooltips loosely typed payloads; this narrows them in one place.
type Tipped = { active?: boolean; payload?: readonly { payload?: unknown }[] };
const tip = <R,>(fn: (row: R) => ReactNode) => (p: unknown) => {
  const { active, payload } = p as Tipped;
  const row = payload?.find((x) => x.payload)?.payload as R | undefined;
  return active && row ? fn(row) : null;
};
export function Legend({ items }: { items: { label: string; color: string; line?: boolean }[] }) {
  return <ul className="mb-3 flex flex-wrap gap-x-4 gap-y-1 text-[13px] text-soft">{items.map((i) => <li key={i.label} className="flex items-center gap-1.5"><i className={cn("w-3 rounded-[2px]", i.line ? "h-0.5" : "h-2.5")} style={{ background: i.color }} />{i.label}</li>)}</ul>;
}
const legendFor = (names: string[]) => names.length > 1 && <Legend items={names.map((s, i) => ({ label: s, color: seriesColor(i, s) }))} />;

export function ExploreChart({ d, height = 380 }: { d: ChartData; height?: number }) {
  const s = d.series ?? [];
  if (d.kind === "histogram") {
    const rows = d.bins!.map((b, i) => ({ ...b, mid: (b.x0! + b.x1!) / 2, density: d.density?.[Math.round((i / Math.max(1, d.bins!.length - 1)) * (d.density.length - 1))]?.y }));
    return (
      <>{legendFor(s)}
        <Frame height={height} label={`Histogram of ${d.x}`}><ComposedChart data={rows} margin={MARGIN} barCategoryGap={1}>{grid}
          <XAxis dataKey="mid" {...AXIS} tickFormatter={short} label={axisLabel(d.x)} minTickGap={28} /><YAxis {...AXIS} axisLine={false} width={56} tickFormatter={short} label={yLabel("Rows")} />
          <Tooltip cursor={{ fill: "#ffffff0a" }} content={tip<Record<string, number>>((r) => <TipBox title={`${num(r.x0)} to ${num(r.x1)}`} rows={s.map((k, i) => ({ label: s.length > 1 ? k : "Rows", value: num(r[k]), color: seriesColor(i, k) }))} />)} />
          {s.map((k, i) => <RBar key={k} dataKey={k} stackId="a" fill={seriesColor(i, k)} stroke="var(--color-panel)" strokeWidth={1} isAnimationActive={false} />)}
          {s.length === 1 && d.density && <Line dataKey="density" type="monotone" stroke="var(--color-ink)" strokeWidth={1.5} strokeOpacity={0.7} dot={false} isAnimationActive={false} />}
        </ComposedChart></Frame></>
    );
  }
  if (d.kind === "scatter") {
    const names = s.length ? s : [""];
    return (
      <>{legendFor(s)}
        <Frame height={height} label={`Scatter plot of ${d.y} against ${d.x}`}><ComposedChart margin={MARGIN}><CartesianGrid stroke="var(--color-line)" />
          <XAxis dataKey="x" type="number" domain={["auto", "auto"]} {...AXIS} tickFormatter={short} label={axisLabel(d.x)} /><YAxis dataKey="y" type="number" domain={["auto", "auto"]} {...AXIS} axisLine={false} width={60} tickFormatter={short} label={yLabel(d.y!)} />
          <Tooltip cursor={false} content={tip<{ x: number; y: number; c?: string; lo?: number }>((r) => <TipBox title={r.lo !== undefined ? "Trend line" : r.c} rows={[{ label: d.x, value: num(r.x) }, { label: d.y!, value: num(r.y) }]} />)} />
          {names.map((k, i) => <Scatter key={k} data={d.points!.filter((p) => !k || p.c === k)} fill={seriesColor(i, k)} fillOpacity={0.55} isAnimationActive={false} shape={(p: { cx?: number; cy?: number }) => <circle cx={p.cx} cy={p.cy} r={3.2} fill={seriesColor(i, k)} fillOpacity={0.55} />} />)}
          {d.fit && <Line data={d.fit.line} dataKey="y" stroke="var(--color-ink)" strokeWidth={2} dot={false} isAnimationActive={false} />}
        </ComposedChart></Frame></>
    );
  }
  if (d.kind === "box") return <BoxPlot boxes={d.boxes!} label={d.y!} height={height} />;
  if (d.kind === "bar") {
    const rows = d.bars!;
    const multi = s.length > 1 || s[0] !== "value";
    const name = d.agg === "count" ? "Rows" : `${d.agg} of ${d.y}`;
    return (
      <>{multi && legendFor(s)}
        <Frame height={height} label={`${name} by ${d.x}`}><ComposedChart data={rows} margin={MARGIN} barGap={2}>{grid}
          <XAxis dataKey="group" {...AXIS} label={axisLabel(d.x)} interval="preserveStartEnd" /><YAxis {...AXIS} axisLine={false} width={60} tickFormatter={short} label={yLabel(name)} />
          <Tooltip cursor={{ fill: "#ffffff0a" }} content={tip<Record<string, number>>((r) => <TipBox title={String(r.group)} rows={s.map((k, i) => ({ label: multi ? k : name, value: num(r[k]), color: seriesColor(i, k) }))} />)} />
          {s.map((k, i) => <RBar key={k} dataKey={k} fill={seriesColor(i, k)} radius={[4, 4, 0, 0]} maxBarSize={56} isAnimationActive={false} />)}
        </ComposedChart></Frame></>
    );
  }
  const name = d.agg === "count" ? "Rows" : `${d.agg} of ${d.y}`;
  return (
    <>{legendFor(s)}
      <Frame height={height} label={`${name} over time`}><ComposedChart data={d.points as Record<string, never>[]} margin={MARGIN}>{grid}
        <XAxis dataKey="t" {...AXIS} tickFormatter={(t) => day(t, d.freq !== "D")} minTickGap={50} label={axisLabel(d.x)} /><YAxis {...AXIS} axisLine={false} width={60} tickFormatter={short} label={yLabel(name)} domain={["auto", "auto"]} />
        <Tooltip cursor={{ stroke: "var(--color-dim)" }} content={tip<Record<string, number>>((r) => <TipBox title={day(r.t!)} rows={s.map((k, i) => ({ label: k === "value" ? name : k, value: num(r[k]), color: seriesColor(i, k) }))} />)} />
        {s.map((k, i) => <Line key={k} dataKey={k} stroke={seriesColor(i, k)} strokeWidth={2} dot={false} isAnimationActive={false} />)}
      </ComposedChart></Frame></>
  );
}

export function BoxPlot({ boxes, label }: { boxes: Box[]; label: string; height?: number }) {
  const all = boxes.flatMap((b) => [b.low, b.high, ...b.outliers]);
  const lo = Math.min(...all), hi = Math.max(...all), x = (v: number) => ((v - lo) / (hi - lo || 1)) * 100;
  const [on, setOn] = useState<number | null>(null);
  return (
    <figure className="m-0" aria-label={`Box plot of ${label}`}>
      <div className="space-y-1">{boxes.map((b, i) => (
        <div key={b.group} tabIndex={0} onFocus={() => setOn(i)} onBlur={() => setOn(null)} onMouseEnter={() => setOn(i)} onMouseLeave={() => setOn(null)} className="relative grid grid-cols-[minmax(70px,130px)_1fr] items-center gap-4 rounded-md py-1.5 hover:bg-raised/60">
          <div className="min-w-0 pl-1"><div className="truncate">{b.group}</div><div className="text-xs text-dim">{num(b.n)} rows</div></div>
          <div className="relative mr-2 h-8">
            <i className="absolute top-1/2 h-px bg-dim" style={{ left: `${x(b.low)}%`, width: `${x(b.high) - x(b.low)}%` }} />
            {[b.low, b.high].map((v, j) => <i key={j} className="absolute top-[11px] h-2.5 w-px bg-dim" style={{ left: `${x(v)}%` }} />)}
            <i className="absolute top-1 h-6 min-w-0.5 rounded-[3px] border border-c1 bg-c1/25" style={{ left: `${x(b.q1)}%`, width: `${x(b.q3) - x(b.q1)}%` }} />
            <i className="absolute top-1 h-6 w-0.5 bg-ink" style={{ left: `${x(b.median)}%` }} />
            {b.outliers.map((v, j) => <i key={j} className="absolute top-[13px] size-1.5 -translate-x-1/2 rounded-full bg-c1/60" style={{ left: `${x(v)}%` }} />)}
          </div>
          {on === i && <div className="pointer-events-none absolute -top-2 right-2 z-10 -translate-y-full"><TipBox title={b.group} rows={[{ label: "Upper whisker", value: num(b.high) }, { label: "75th percentile", value: num(b.q3) }, { label: "Median", value: num(b.median) }, { label: "25th percentile", value: num(b.q1) }, { label: "Lower whisker", value: num(b.low) }, { label: "Outliers", value: num(b.outlier_count) }]} /></div>}
        </div>))}</div>
      <div className="num mt-2 mr-2 ml-[calc(min(130px,30%)+1rem)] flex justify-between border-t border-line pt-1.5 text-xs text-dim">{[0, 0.25, 0.5, 0.75, 1].map((f) => <span key={f}>{short(lo + f * (hi - lo))}</span>)}</div>
      <figcaption className="mt-1 text-center text-xs text-dim">{label}</figcaption>
    </figure>
  );
}

/** Diverging: blue for positive, rose for negative, panel grey at zero. */
export function corrColor(r: number | null) {
  if (r === null) return "transparent";
  return `color-mix(in oklab, ${r >= 0 ? "var(--color-c1)" : "var(--color-c5)"} ${Math.round(Math.abs(r) * 92)}%, var(--color-raised))`;
}
export function Heatmap({ c, onPick }: { c: Correlations; onPick?: (a: string, b: string) => void }) {
  const [hover, setHover] = useState<[number, number] | null>(null);
  const pair = hover && c.pairs.find((p) => (p.a === c.columns[hover[0]] && p.b === c.columns[hover[1]]) || (p.b === c.columns[hover[0]] && p.a === c.columns[hover[1]]));
  return (
    <div>
      <div className="overflow-x-auto pb-1">
        <table className="border-separate border-spacing-0.5 text-xs">
          <thead><tr><td />{c.columns.map((n, j) => <th key={n} scope="col" className={cn("h-24 min-w-11 align-bottom font-normal", hover?.[1] === j ? "text-ink" : "text-dim")}><span className="inline-block max-h-24 max-w-24 rotate-180 truncate [writing-mode:vertical-rl]" title={n}>{n}</span></th>)}</tr></thead>
          <tbody>{c.columns.map((row, i) => <tr key={row}><th scope="row" className={cn("max-w-36 truncate pr-2 text-right font-normal", hover?.[0] === i ? "text-ink" : "text-dim")} title={row}>{row}</th>
            {c.columns.map((col, j) => { const r = c.matrix[i]![j]!; return <td key={col} className="p-0"><button type="button" disabled={i === j} onClick={() => onPick?.(row, col)} onMouseEnter={() => setHover([i, j])} onFocus={() => setHover([i, j])} onMouseLeave={() => setHover(null)} aria-label={`${row} and ${col}: ${num(r, 2)}`} className={cn("num grid h-10 w-full min-w-11 place-items-center rounded-[4px]", i === j ? "text-dim" : "text-white hover:outline hover:outline-ink")} style={{ background: i === j ? "var(--color-raised)" : corrColor(r) }}>{r === null ? "–" : (Math.abs(r) < 0.005 ? 0 : r).toFixed(2)}</button></td>; })}</tr>)}</tbody>
        </table>
      </div>
      <div className="mt-3 flex flex-wrap items-center justify-between gap-3 text-[13px] text-dim">
        <span>{pair ? <><span className="text-ink">{pair.a} and {pair.b}</span>: r = {num(pair.r, 2)} over {num(pair.n)} rows{pair.significant ? "" : ", not significant"}</> : "Pick a cell to plot the pair."}</span>
        <span className="flex items-center gap-2">−1<i className="h-2 w-28 rounded-full" style={{ background: `linear-gradient(90deg, ${corrColor(-1)}, var(--color-raised), ${corrColor(1)})` }} />+1</span>
      </div>
    </div>
  );
}

export function CurveChart({ series, x, y, diagonal, base, marker, height = 280 }: { series: { label: string; points: XY[] }[]; x: string; y: string; diagonal?: boolean; base?: number; marker?: XY; height?: number }) {
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  return (
    <>{series.length > 1 && <Legend items={series.map((s, i) => ({ label: s.label, color: seriesColor(i), line: true }))} />}
      <Frame height={height} label={`${y} against ${x}`}><ComposedChart margin={MARGIN}><CartesianGrid stroke="var(--color-line)" />
        <XAxis dataKey="x" type="number" domain={[0, 1]} ticks={ticks} {...AXIS} label={axisLabel(x)} /><YAxis type="number" domain={[0, 1]} ticks={ticks} {...AXIS} axisLine={false} width={50} label={yLabel(y)} />
        <Tooltip cursor={false} content={tip<XY>((r) => <TipBox rows={[{ label: x, value: num(r.x, 2) }, { label: y, value: num(r.y, 2) }]} />)} />
        {diagonal && <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="var(--color-dim)" strokeDasharray="4 4" />}
        {base !== undefined && <ReferenceLine y={base} stroke="var(--color-dim)" strokeDasharray="4 4" />}
        {series.map((s, i) => <Line key={s.label} data={s.points} dataKey="y" stroke={seriesColor(i)} strokeWidth={2} dot={s.points.length < 12 ? { r: 4, fill: seriesColor(i), stroke: "var(--color-panel)", strokeWidth: 2 } : false} isAnimationActive={false} />)}
        {marker && <Scatter data={[marker]} dataKey="y" isAnimationActive={false} shape={(p: { cx?: number; cy?: number }) => <circle cx={p.cx} cy={p.cy} r={6} fill="var(--color-ink)" stroke="var(--color-panel)" strokeWidth={2} />} />}
      </ComposedChart></Frame></>
  );
}

export function ActualPredicted({ rows, half, target }: { rows: { actual: number; predicted: number }[]; half: number; target: string }) {
  const v = rows.flatMap((r) => [r.actual, r.predicted]);
  const lo = Math.min(...v), hi = Math.max(...v);
  return (
    <><Legend items={[{ label: "One held-out row", color: SERIES[0]! }, { label: "Perfect prediction", color: "var(--color-ink)", line: true }, { label: "90% range", color: "#4c8df633" }]} />
      <Frame height={320} label={`Predicted against actual ${target}`}><ComposedChart margin={MARGIN}><CartesianGrid stroke="var(--color-line)" />
        <XAxis dataKey="predicted" type="number" domain={[lo, hi]} tickFormatter={short} {...AXIS} label={axisLabel(`Predicted ${target}`)} /><YAxis dataKey="actual" type="number" domain={[lo, hi]} allowDataOverflow tickFormatter={short} {...AXIS} axisLine={false} width={60} label={yLabel(`Actual ${target}`)} />
        <Tooltip cursor={false} content={tip<{ actual: number; predicted: number; band?: number[] }>((r) => r.band ? null : <TipBox rows={[{ label: "Actual", value: num(r.actual) }, { label: "Predicted", value: num(r.predicted) }, { label: "Miss", value: num(r.actual - r.predicted) }]} />)} />
        <Area data={[lo, hi].map((p) => ({ predicted: p, band: [p - half, p + half] }))} dataKey="band" fill="var(--color-c1)" fillOpacity={0.13} stroke="none" isAnimationActive={false} activeDot={false} />
        <Scatter data={rows} dataKey="actual" isAnimationActive={false} shape={(p: { cx?: number; cy?: number }) => <circle cx={p.cx} cy={p.cy} r={3.4} fill={SERIES[0]} fillOpacity={0.6} />} />
        <ReferenceLine segment={[{ x: lo, y: lo }, { x: hi, y: hi }]} stroke="var(--color-ink)" />
      </ComposedChart></Frame></>
  );
}

export function CountHistogram({ counts, edges, x, threshold, height = 240 }: { counts: number[]; edges: number[]; x: string; threshold?: number; height?: number }) {
  const rows = counts.map((c, i) => ({ mid: (edges[i]! + edges[i + 1]!) / 2, lo: edges[i]!, hi: edges[i + 1]!, c }));
  return (
    <Frame height={height} label={`Distribution of ${x}`}><ComposedChart data={rows} margin={MARGIN} barCategoryGap={1}>{grid}
      <XAxis dataKey="mid" type="number" domain={[edges[0]!, edges.at(-1)!]} tickFormatter={short} {...AXIS} label={axisLabel(x)} /><YAxis {...AXIS} axisLine={false} width={50} tickFormatter={short} label={yLabel("Rows")} />
      <Tooltip cursor={{ fill: "#ffffff0a" }} content={tip<{ lo: number; hi: number; c: number }>((r) => <TipBox title={`${num(r.lo)} to ${num(r.hi)}`} rows={[{ label: "Rows", value: num(r.c) }]} />)} />
      <RBar dataKey="c" isAnimationActive={false} barSize={Math.max(4, 420 / rows.length)}>{rows.map((r, i) => <Cell key={i} fill={threshold !== undefined && r.mid >= threshold ? "var(--color-c4)" : SERIES[0]} />)}</RBar>
      <ReferenceLine x={threshold ?? 0} stroke="var(--color-dim)" strokeDasharray="4 4" />
    </ComposedChart></Frame>
  );
}

export function Confusion({ labels, matrix }: { labels: string[]; matrix: number[][] }) {
  return (
    <div className="overflow-x-auto"><table className="border-separate border-spacing-1 text-[13px]">
      <thead><tr><td /><th colSpan={labels.length} className="pb-1 text-xs font-normal text-dim">Predicted</th></tr><tr><th className="pr-2 text-right text-xs font-normal text-dim">Actual</th>{labels.map((l) => <th key={l} scope="col" className="max-w-28 truncate px-1 font-normal text-soft">{l}</th>)}</tr></thead>
      <tbody>{matrix.map((row, i) => { const total = row.reduce((a, b) => a + b, 0) || 1; return <tr key={i}><th scope="row" className="max-w-28 truncate pr-2 text-right font-normal text-soft">{labels[i]}</th>{row.map((v, j) => <td key={j} className="p-0"><div className="grid h-16 min-w-20 place-content-center rounded-md text-center" style={{ background: `color-mix(in oklab, ${i === j ? "var(--color-c1)" : "var(--color-c4)"} ${Math.round((v / total) * 62)}%, var(--color-raised))` }}><span className="num text-[15px] text-ink">{num(v)}</span><span className="text-xs text-soft">{pct(v / total, 0)}</span></div></td>)}</tr>; })}</tbody>
    </table><p className="mt-2 text-[13px] text-dim">Percentages are shares of each actual class. Blue is correct, amber is a mistake.</p></div>
  );
}

export function Importance({ items, metric }: { items: { feature: string; importance: number; std: number }[]; metric: string }) {
  const top = Math.max(...items.map((i) => i.importance + i.std), 1e-9);
  const low = METRIC[metric]?.low;
  return <ul className="space-y-2.5">{items.slice(0, 15).map((i) => (
    <li key={i.feature} className="grid grid-cols-[minmax(80px,170px)_1fr_64px] items-center gap-3"><span className="truncate" title={i.feature}>{i.feature}</span>
      <span className="relative h-3"><span className="absolute inset-y-0 left-0 rounded-r-[3px] bg-c1" style={{ width: `${(Math.max(0, i.importance) / top) * 100}%` }} /><i className="absolute top-1/2 h-px bg-ink/70" style={{ left: `${(Math.max(0, i.importance - i.std) / top) * 100}%`, width: `${((Math.min(i.std, Math.max(0, i.importance)) + i.std) / top) * 100}%` }} /></span>
      <span className="num text-right text-xs text-dim" title={`${low ? "Rise" : "Drop"} in ${metric} when shuffled`}>{num(i.importance)}</span></li>))}</ul>;
}

export function EffectChart({ e, y }: { e: NonNullable<Artifacts["effects"]>[number]; y: string }) {
  const numeric = e.type === "numeric";
  return (
    <div className="min-w-0"><h3 className="mb-2 truncate text-[13px] font-medium">{e.feature}</h3>
      <Frame height={190} label={`Average ${y} as ${e.feature} changes`}><ComposedChart data={e.points as { x: number; y: number }[]} margin={{ top: 8, right: 12, bottom: 4, left: 0 }}>{grid}
        <XAxis dataKey="x" type={numeric ? "number" : "category"} domain={numeric ? ["dataMin", "dataMax"] : undefined} tickFormatter={numeric ? short : undefined} {...AXIS} /><YAxis {...AXIS} axisLine={false} width={46} tickFormatter={short} domain={numeric ? ["auto", "auto"] : [0, "auto"]} />
        <Tooltip cursor={{ stroke: "var(--color-dim)", fill: "#ffffff0a" }} content={tip<{ x: number | string; y: number }>((r) => <TipBox title={`${e.feature}: ${num(r.x)}`} rows={[{ label: y, value: num(r.y) }]} />)} />
        {numeric ? <Line dataKey="y" stroke={SERIES[0]} strokeWidth={2} dot={false} isAnimationActive={false} /> : <RBar dataKey="y" fill={SERIES[0]} radius={[4, 4, 0, 0]} maxBarSize={44} isAnimationActive={false} />}
      </ComposedChart></Frame></div>
  );
}

/** Every fold as a dot on one shared scale, so overlap between models is visible. */
export function FoldStrip({ cv, lo, hi, best }: { cv: CvMetric; lo: number; hi: number; best: boolean }) {
  const x = (v: number) => 4 + ((v - lo) / (hi - lo || 1)) * 92;
  return <svg viewBox="0 0 100 16" preserveAspectRatio="none" className="h-4 w-full overflow-visible" role="img" aria-label={`Fold scores: ${cv.folds.map((f) => num(f)).join(", ")}`}>
    <line x1={0} x2={100} y1={8} y2={8} stroke="var(--color-line)" vectorEffect="non-scaling-stroke" />
    {cv.folds.map((f, i) => <line key={i} x1={x(f)} x2={x(f)} y1={8} y2={8.01} stroke={best ? "var(--color-c1)" : "#6d7482"} strokeOpacity={0.65} strokeWidth={7} strokeLinecap="round" vectorEffect="non-scaling-stroke" />)}
    <line x1={x(cv.mean)} x2={x(cv.mean)} y1={1} y2={15} stroke="var(--color-ink)" strokeWidth={2} vectorEffect="non-scaling-stroke" />
  </svg>;
}

export function ForecastChart({ a, value, height = 360 }: { a: Artifacts; value: string; height?: number }) {
  const last = a.history!.at(-1)!;
  const rows = [...a.history!.slice(0, -1).map((h) => ({ t: h.t, y: h.y })), { t: last.t, y: last.y, f: last.y, band: [last.y, last.y] }, ...a.forecast!.map((f) => ({ t: f.t, f: f.y, band: [f.lo, f.hi] }))];
  return (
    <><Legend items={[{ label: "Observed", color: SERIES[0]!, line: true }, { label: "Forecast", color: SERIES[2]!, line: true }, { label: "90% range", color: "#9a6bf044" }]} />
      <Frame height={height} label={`Forecast of ${value}`}><ComposedChart data={rows} margin={MARGIN}>{grid}
        <XAxis dataKey="t" {...AXIS} tickFormatter={(t) => day(t, false)} minTickGap={48} /><YAxis {...AXIS} axisLine={false} width={60} tickFormatter={short} label={yLabel(value)} />
        <Tooltip cursor={{ stroke: "var(--color-dim)" }} content={tip<{ t: string; y?: number; f?: number; band?: number[] }>((r) => <TipBox title={day(r.t)} rows={r.y !== undefined ? [{ label: "Observed", value: num(r.y), color: SERIES[0] }] : [{ label: "Forecast", value: num(r.f), color: SERIES[2] }, { label: "90% range", value: `${num(r.band![0])} to ${num(r.band![1])}` }]} />)} />
        <Area dataKey="band" fill="var(--color-c3)" fillOpacity={0.22} stroke="none" isAnimationActive={false} activeDot={false} />
        <Line dataKey="y" stroke={SERIES[0]} strokeWidth={2} dot={false} isAnimationActive={false} /><Line dataKey="f" stroke={SERIES[2]} strokeWidth={2} dot={false} isAnimationActive={false} />
      </ComposedChart></Frame></>
  );
}
export function BacktestChart({ rows }: { rows: { t: string; actual: number; predicted: number }[] }) {
  return (
    <><Legend items={[{ label: "What happened", color: SERIES[0]!, line: true }, { label: "What the model said beforehand", color: SERIES[2]!, line: true }]} />
      <Frame height={260} label="Latest backtest"><ComposedChart data={rows} margin={MARGIN}>{grid}
        <XAxis dataKey="t" {...AXIS} tickFormatter={(t) => day(t, false)} minTickGap={40} /><YAxis {...AXIS} axisLine={false} width={56} tickFormatter={short} />
        <Tooltip cursor={{ stroke: "var(--color-dim)" }} content={tip<{ t: string; actual: number; predicted: number }>((r) => <TipBox title={day(r.t)} rows={[{ label: "Actual", value: num(r.actual), color: SERIES[0] }, { label: "Predicted", value: num(r.predicted), color: SERIES[2] }]} />)} />
        <Line dataKey="actual" stroke={SERIES[0]} strokeWidth={2} dot={false} isAnimationActive={false} /><Line dataKey="predicted" stroke={SERIES[2]} strokeWidth={2} dot={false} isAnimationActive={false} />
      </ComposedChart></Frame></>
  );
}

export function SimpleLine({ data, xKey, yKey, x, y, mark }: { data: object[]; xKey: string; yKey: string; x: string; y: string; mark?: number }) {
  return <Frame height={220} label={`${y} by ${x}`}><ComposedChart data={data as never[]} margin={MARGIN}>{grid}<XAxis dataKey={xKey} {...AXIS} label={axisLabel(x)} minTickGap={16} /><YAxis {...AXIS} axisLine={false} width={56} tickFormatter={short} label={yLabel(y)} domain={["auto", "auto"]} />
    <Tooltip cursor={{ stroke: "var(--color-dim)" }} content={tip<Record<string, number>>((r) => <TipBox title={`${x} ${r[xKey]}`} rows={[{ label: y, value: num(r[yKey]) }]} />)} />{mark !== undefined && <ReferenceLine x={mark} stroke="var(--color-dim)" strokeDasharray="4 4" />}<Line dataKey={yKey} stroke={SERIES[0]} strokeWidth={2} dot={{ r: 3.5, fill: "var(--color-c1)" }} isAnimationActive={false} /></ComposedChart></Frame>;
}
export function ClusterMap({ points, explained, k }: { points: { x: number; y: number; g: number }[]; explained: number[]; k: number }) {
  const [only, setOnly] = useState<number | null>(null);
  const color = (g: number) => (only !== null ? (g === only ? SERIES[0]! : "#3a404b") : seriesColor(g));
  return (
    <><div className="mb-3 flex flex-wrap gap-1.5">{Array.from({ length: k }, (_, g) => <button key={g} type="button" aria-pressed={only === g} onClick={() => setOnly(only === g ? null : g)} className={cn("inline-flex h-7 items-center gap-1.5 rounded-md border px-2.5 text-[13px]", only === g ? "border-c1 text-ink" : "border-line text-soft hover:border-line-strong")}><i className="size-2 rounded-full" style={{ background: only === null ? seriesColor(g) : only === g ? SERIES[0] : "#6d7482" }} />Group {g + 1}</button>)}</div>
      <Frame height={340} label="Groups in two dimensions"><ComposedChart margin={MARGIN}><CartesianGrid stroke="var(--color-line)" /><XAxis dataKey="x" type="number" {...AXIS} tick={false} label={axisLabel(`Component 1 (${pct(explained[0]!, 0)} of variation)`)} /><YAxis dataKey="y" type="number" {...AXIS} tick={false} axisLine={false} width={30} label={yLabel(`Component 2 (${pct(explained[1]!, 0)})`)} />
        <Tooltip cursor={false} content={tip<{ g: number }>((r) => <TipBox rows={[{ label: `Group ${r.g + 1}`, value: "" }]} />)} />
        <Scatter data={[...points].sort((a, b) => Number(a.g === only) - Number(b.g === only))} isAnimationActive={false} shape={(p: { cx?: number; cy?: number; payload?: { g: number } }) => <circle cx={p.cx} cy={p.cy} r={3.4} fill={color(p.payload!.g)} fillOpacity={0.7} />} />
      </ComposedChart></Frame></>
  );
}

export function TreeRules({ nodes, target, isProb }: { nodes: RuleNode[]; target: string; isProb: boolean }) {
  const kids = (id: number) => nodes.filter((n) => n.parent === id);
  const shown = (v: number | string) => (typeof v === "string" ? v : isProb ? pct(v, 0) : num(v));
  const walk = (n: RuleNode): ReactNode => (
    <li key={n.id} className="relative pl-5 before:absolute before:top-3.5 before:left-0 before:h-px before:w-3.5 before:bg-line-strong">
      <div className="flex flex-wrap items-baseline gap-x-2 py-1">{n.side && <span className="w-7 text-xs text-dim">{n.side}</span>}<span className="num font-medium text-ink">{shown(n.value)}</span><span className="text-xs text-dim">{num(n.n)} rows</span>{n.question && <span className="text-soft">then ask: {n.question}?</span>}</div>
      {kids(n.id).length > 0 && <ul className="border-l border-line-strong">{kids(n.id).map(walk)}</ul>}
    </li>);
  return <div><p className="mb-2 text-[13px] text-dim">The first three levels. Each line shows {isProb ? `the share of ${target}` : `the ${target} prediction`} for the training rows that reach it.</p><ul className="-ml-5">{nodes[0] && walk(nodes[0])}</ul></div>;
}
