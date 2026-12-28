import { Fragment, type ReactNode } from "react";

/** The small Markdown subset the analyst uses. Builds React nodes, so answers can never inject HTML. */
function inline(s: string): ReactNode[] {
  return s.split(/(\*\*[^*]+\*\*|`[^`]+`)/g).map((p, i) =>
    p.startsWith("**") && p.endsWith("**") && p.length > 4 ? <strong key={i} className="font-semibold text-ink">{p.slice(2, -2)}</strong>
      : p.startsWith("`") && p.length > 2 ? <code key={i} className="num rounded bg-raised px-1 text-[0.92em]">{p.slice(1, -1)}</code> : <Fragment key={i}>{p}</Fragment>);
}
export function Markdown({ text }: { text: string }) {
  const out: ReactNode[] = [];
  let list: { ordered: boolean; items: string[] } | null = null;
  const flush = () => {
    if (!list) return;
    const items = list.items.map((t, i) => <li key={i} className="pl-1">{inline(t)}</li>);
    out.push(list.ordered ? <ol key={out.length} className="list-decimal space-y-1.5 pl-5 marker:text-dim">{items}</ol> : <ul key={out.length} className="list-disc space-y-1.5 pl-5 marker:text-dim">{items}</ul>);
    list = null;
  };
  for (const line of text.split("\n")) {
    const m = /^\s*(?:([-*])|(\d+)[.)])\s+(.*)$/.exec(line);
    if (m) {
      const ordered = !!m[2];
      if (list && list.ordered !== ordered) flush();
      list ??= { ordered, items: [] };
      list.items.push(m[3]!);
    } else if (line.trim()) {
      flush();
      out.push(<p key={out.length}>{inline(line.replace(/^#+\s*/, ""))}</p>);
    } else if (list && !/^\s*$/.test(line)) flush();
  }
  flush();
  return <div className="max-w-[68ch] space-y-3 text-soft">{out}</div>;
}
