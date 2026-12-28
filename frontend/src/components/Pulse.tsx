import { useMemo, useState } from "react";
import type { PulseColumn } from "@/lib/types";
import { cn, TYPE_COLOR, TYPE_LABEL } from "./ui";

/**
 * A dataset's fingerprint. Each column becomes a burst of mirrored bars whose heights are that column's real
 * distribution. Colour is the column type.
 */
export function Pulse({ columns, height = 44, className, interactive }: { columns: PulseColumn[]; height?: number; className?: string; interactive?: boolean }) {
  const [hover, setHover] = useState<number | null>(null);
  const { bars, spans, width } = useMemo(() => {
    let x = 0;
    const bars: { x: number; h: number; c: number }[] = [];
    const spans: { x: number; w: number }[] = [];
    columns.forEach((col, c) => {
      const n = Math.min(col.counts.length, 14);
      const step = col.counts.length / n;
      const v = Array.from({ length: n }, (_, i) => col.counts.slice(Math.floor(i * step), Math.max(Math.floor(i * step) + 1, Math.floor((i + 1) * step))).reduce((a, b) => a + b, 0));
      const top = Math.max(...v, 1);
      const x0 = x;
      v.forEach((k) => { bars.push({ x, h: Math.max(0.06, Math.sqrt(k / top)), c }); x += 4; });
      spans.push({ x: x0 - 1, w: x - x0 });
      x += 5;
    });
    return { bars, spans, width: Math.max(1, x - 5) };
  }, [columns]);
  const col = hover === null ? null : columns[hover];
  return (
    <div className={className}>
      <svg viewBox={`-1 0 ${width + 1} 40`} preserveAspectRatio="none" height={height} className="block w-full" role="img" aria-label={`Shape of ${columns.length} columns: ${columns.map((c) => c.name).join(", ")}`} onMouseLeave={() => setHover(null)}>
        {bars.map((b, i) => <rect key={i} x={b.x} width={2.4} y={20 - b.h * 19} height={b.h * 38} rx={1} fill={TYPE_COLOR[columns[b.c]!.type]} opacity={hover === null || hover === b.c ? 0.95 : 0.25} />)}
        {interactive && spans.map((s, i) => <rect key={i} x={s.x - 2} width={s.w + 4} y={0} height={40} fill="transparent" onMouseEnter={() => setHover(i)} />)}
      </svg>
      {interactive && <p className={cn("mt-2 h-5 text-[13px] text-dim")} aria-hidden>{col ? <><span className="text-ink">{col.name}</span> · {TYPE_LABEL[col.type]}{col.missing_pct > 0 && ` · ${col.missing_pct.toFixed(1)}% missing`}</> : "Each burst is one column's distribution. Hover to see which."}</p>}
    </div>
  );
}
