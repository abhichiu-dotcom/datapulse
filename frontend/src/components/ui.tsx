import * as RDialog from "@radix-ui/react-dialog";
import * as RSlider from "@radix-ui/react-slider";
import * as RSwitch from "@radix-ui/react-switch";
import * as RTabs from "@radix-ui/react-tabs";
import * as RTooltip from "@radix-ui/react-tooltip";
import { clsx, type ClassValue } from "clsx";
import { AlertTriangle, ChevronDown, Info, Loader2, X } from "lucide-react";
import { useId, type ButtonHTMLAttributes, type InputHTMLAttributes, type ReactNode, type SelectHTMLAttributes } from "react";
import { Link, type LinkProps } from "react-router-dom";
import { twMerge } from "tailwind-merge";
import type { ColumnType } from "@/lib/types";

export const cn = (...c: ClassValue[]) => twMerge(clsx(c));

const BTN = {
  primary: "bg-[#2f6fe0] text-white hover:bg-[#3b7bec] border-transparent font-semibold",
  outline: "border-line-strong bg-raised text-ink hover:border-dim",
  ghost: "border-transparent text-soft hover:text-ink hover:bg-raised",
  danger: "border-line-strong text-bad hover:bg-bad/10",
};
const btn = (variant: keyof typeof BTN, size: "sm" | "md" | "lg", extra?: string) =>
  cn("inline-flex items-center justify-center gap-2 whitespace-nowrap rounded-lg border transition-colors disabled:opacity-45",
    { sm: "h-8 px-3 text-[13px]", md: "h-9 px-4", lg: "h-11 px-6 text-[15px]" }[size], BTN[variant], extra);

type BtnProps = ButtonHTMLAttributes<HTMLButtonElement> & { variant?: keyof typeof BTN; size?: "sm" | "md" | "lg"; busy?: boolean };
export function Button({ variant = "outline", size = "md", busy, className, children, disabled, ...p }: BtnProps) {
  return <button type="button" {...p} disabled={disabled || busy} aria-busy={busy} className={btn(variant, size, className)}>{busy && <Loader2 className="size-4 animate-spin" />}{children}</button>;
}
export const LinkButton = ({ variant = "outline", size = "md", className, ...p }: LinkProps & { variant?: keyof typeof BTN; size?: "sm" | "md" | "lg" }) =>
  <Link {...p} className={btn(variant, size, className)} />;
export function IconButton({ label, className, children, ...p }: ButtonHTMLAttributes<HTMLButtonElement> & { label: string }) {
  return <Tip text={label}><button type="button" aria-label={label} {...p} className={cn("grid size-8 shrink-0 place-items-center rounded-lg text-dim transition-colors hover:bg-raised hover:text-ink disabled:opacity-40", className)}>{children}</button></Tip>;
}

export function Panel({ title, hint, actions, children, className, flush }: { title?: ReactNode; hint?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string; flush?: boolean }) {
  return (
    <section className={cn("min-w-0 rounded-xl border border-line bg-panel", className)}>
      {(title || actions) && (
        <header className="flex flex-wrap items-start justify-between gap-x-4 gap-y-2 px-5 pt-4 pb-3">
          <div className="min-w-0 flex-1 basis-60"><h2 className="text-[15px] font-semibold">{title}</h2>{hint && <p className="mt-0.5 max-w-[70ch] text-[13px] text-dim">{hint}</p>}</div>
          {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
        </header>
      )}
      <div className={flush ? "" : cn("px-5 pb-5", !title && !actions && "pt-5")}>{children}</div>
    </section>
  );
}

export function PageHead({ title, sub, children }: { title: ReactNode; sub?: ReactNode; children?: ReactNode }) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div className="min-w-0"><h1 className="text-2xl font-semibold tracking-[-0.015em] break-words">{title}</h1>{sub && <p className="mt-1 max-w-[70ch] text-dim">{sub}</p>}</div>
      {children && <div className="flex flex-wrap items-center gap-2">{children}</div>}
    </div>
  );
}

const TONE = { neutral: "border-line-strong text-soft", good: "border-good/40 text-good", warn: "border-warn/40 text-warn", bad: "border-bad/40 text-bad", info: "border-c1/50 text-link" };
export const Badge = ({ tone = "neutral", children, className }: { tone?: keyof typeof TONE; children: ReactNode; className?: string }) =>
  <span className={cn("inline-flex h-[22px] items-center gap-1 whitespace-nowrap rounded-md border px-2 text-xs font-medium", TONE[tone], className)}>{children}</span>;

export const TYPE_COLOR: Record<ColumnType, string> = { numeric: "var(--color-c1)", categorical: "var(--color-c2)", datetime: "var(--color-c3)", boolean: "var(--color-c4)", text: "#6d7482", id: "#6d7482", constant: "#4a505c" };
export const TYPE_LABEL: Record<ColumnType, string> = { numeric: "Number", categorical: "Category", datetime: "Date", boolean: "Yes/no", text: "Text", id: "Identifier", constant: "Constant" };
export const TypeTag = ({ type }: { type: ColumnType }) =>
  <span className="inline-flex items-center gap-1.5 whitespace-nowrap text-xs text-dim"><i className="size-2 rounded-[2px]" style={{ background: TYPE_COLOR[type] }} />{TYPE_LABEL[type]}</span>;

const FIELD = "h-9 w-full min-w-0 rounded-lg border border-line-strong bg-ground px-3 text-ink placeholder:text-dim hover:border-dim disabled:opacity-50";
export const Input = ({ className, ...p }: InputHTMLAttributes<HTMLInputElement>) => <input {...p} className={cn(FIELD, className)} />;
export function Select({ className, children, wrap, ...p }: SelectHTMLAttributes<HTMLSelectElement> & { wrap?: string }) {
  return <span className={cn("relative block min-w-0", wrap)}><select {...p} className={cn(FIELD, "appearance-none truncate pr-8", className)}>{children}</select><ChevronDown className="pointer-events-none absolute top-2.5 right-2.5 size-4 text-dim" /></span>;
}
export function Field({ label, help, children, className }: { label: ReactNode; help?: string; children: ReactNode; className?: string }) {
  return <label className={cn("block min-w-0", className)}><span className="mb-1.5 flex items-center gap-1.5 text-[13px] text-soft">{label}{help && <Help text={help} />}</span>{children}</label>;
}

export function Slider({ value, onChange, min, max, step, label }: { value: number; onChange: (v: number) => void; min: number; max: number; step: number; label: string }) {
  return (
    <RSlider.Root value={[value]} onValueChange={([v]) => onChange(v!)} min={min} max={max} step={step} className="relative flex h-6 w-full touch-none items-center">
      <RSlider.Track className="relative h-1 grow rounded-full bg-line-strong"><RSlider.Range className="absolute h-full rounded-full bg-c1" /></RSlider.Track>
      <RSlider.Thumb aria-label={label} className="block size-4 rounded-full border-2 border-c1 bg-ink" />
    </RSlider.Root>
  );
}
export function Switch({ checked, onChange, label, help }: { checked: boolean; onChange: (v: boolean) => void; label: string; help?: string }) {
  const id = useId();
  return (
    <div className="flex items-start justify-between gap-4">
      <label htmlFor={id} className="min-w-0"><span className="block">{label}</span>{help && <span className="block text-[13px] text-dim">{help}</span>}</label>
      <RSwitch.Root id={id} checked={checked} onCheckedChange={onChange} className="mt-0.5 h-5 w-9 shrink-0 rounded-full bg-line-strong p-0.5 transition-colors data-[state=checked]:bg-[#2f6fe0]">
        <RSwitch.Thumb className="block size-4 rounded-full bg-white transition-transform data-[state=checked]:translate-x-4" />
      </RSwitch.Root>
    </div>
  );
}

export const TipProvider = RTooltip.Provider;
export function Tip({ text, children }: { text: ReactNode; children: ReactNode }) {
  return (
    <RTooltip.Root><RTooltip.Trigger asChild>{children}</RTooltip.Trigger>
      <RTooltip.Portal><RTooltip.Content sideOffset={6} collisionPadding={12} className="z-60 max-w-72 rounded-lg border border-line-strong bg-raised px-3 py-2 text-[13px] text-soft shadow-xl">{text}</RTooltip.Content></RTooltip.Portal>
    </RTooltip.Root>
  );
}
export const Help = ({ text }: { text: string }) => <Tip text={text}><button type="button" aria-label={text} className="inline-grid place-items-center text-dim hover:text-soft"><Info className="size-3.5" /></button></Tip>;

export function Dialog({ open, onOpenChange, title, description, children, wide }: { open: boolean; onOpenChange: (o: boolean) => void; title: string; description?: string; children: ReactNode; wide?: boolean }) {
  return (
    <RDialog.Root open={open} onOpenChange={onOpenChange}>
      <RDialog.Portal>
        <RDialog.Overlay className="fixed inset-0 z-50 bg-black/65" />
        <RDialog.Content className={cn("fixed top-1/2 left-1/2 z-50 max-h-[88dvh] w-[calc(100vw-2rem)] -translate-x-1/2 -translate-y-1/2 overflow-auto rounded-2xl border border-line-strong bg-panel p-6 shadow-2xl", wide ? "max-w-2xl" : "max-w-md")}>
          <div className="mb-4 flex items-start justify-between gap-4">
            <div><RDialog.Title className="text-lg font-semibold">{title}</RDialog.Title><RDialog.Description className={description ? "mt-1 text-dim" : "sr-only"}>{description ?? title}</RDialog.Description></div>
            <RDialog.Close asChild><button aria-label="Close" className="grid size-8 place-items-center rounded-lg text-dim hover:bg-raised hover:text-ink"><X className="size-4" /></button></RDialog.Close>
          </div>
          {children}
        </RDialog.Content>
      </RDialog.Portal>
    </RDialog.Root>
  );
}
export function Confirm({ open, onOpenChange, title, body, action, onConfirm, busy }: { open: boolean; onOpenChange: (o: boolean) => void; title: string; body: string; action: string; onConfirm: () => void; busy?: boolean }) {
  return <Dialog open={open} onOpenChange={onOpenChange} title={title} description={body}><div className="flex justify-end gap-2"><Button onClick={() => onOpenChange(false)}>Cancel</Button><Button variant="danger" busy={busy} onClick={onConfirm}>{action}</Button></div></Dialog>;
}

export function Tabs({ value, onChange, items, children }: { value: string; onChange: (v: string) => void; items: { value: string; label: ReactNode }[]; children?: ReactNode }) {
  return (
    <RTabs.Root value={value} onValueChange={onChange}>
      <RTabs.List className="mb-5 flex gap-5 overflow-x-auto border-b border-line">
        {items.map((i) => <RTabs.Trigger key={i.value} value={i.value} className="-mb-px whitespace-nowrap border-b-2 border-transparent pb-2.5 text-dim transition-colors hover:text-ink data-[state=active]:border-c1 data-[state=active]:text-ink">{i.label}</RTabs.Trigger>)}
      </RTabs.List>
      <RTabs.Content value={value} tabIndex={-1} className="outline-none">{children}</RTabs.Content>
    </RTabs.Root>
  );
}
export function Segmented<V extends string>({ value, onChange, items, label }: { value: V; onChange: (v: V) => void; items: { value: V; label: ReactNode }[]; label: string }) {
  return (
    <div role="group" aria-label={label} className="inline-flex max-w-full flex-wrap rounded-lg border border-line-strong bg-ground p-0.5">
      {items.map((i) => <button key={i.value} type="button" aria-pressed={i.value === value} onClick={() => onChange(i.value)} className={cn("h-7 rounded-md px-3 text-[13px] whitespace-nowrap text-dim transition-colors hover:text-ink", i.value === value && "bg-raised text-ink shadow-[0_0_0_1px_var(--color-line-strong)]")}>{i.label}</button>)}
    </div>
  );
}

export const Skeleton = ({ className }: { className?: string }) => <div aria-hidden className={cn("animate-[shimmer_1.6s_ease-in-out_infinite] rounded-lg bg-raised", className)} />;
export function Loading({ label = "Loading", rows = 3 }: { label?: string; rows?: number }) {
  return <div role="status" className="space-y-3"><span className="text-[13px] text-dim">{label}…</span>{Array.from({ length: rows }, (_, i) => <Skeleton key={i} className="h-16" />)}</div>;
}
export function ErrorNote({ error, retry, className }: { error: unknown; retry?: () => void; className?: string }) {
  if (!error) return null;
  return (
    <div role="alert" className={cn("flex flex-wrap items-center gap-3 rounded-lg border border-bad/40 bg-bad/8 px-4 py-3", className)}>
      <AlertTriangle className="size-4 shrink-0 text-bad" /><span className="min-w-0 flex-1">{error instanceof Error ? error.message : String(error)}</span>
      {retry && <Button size="sm" onClick={retry}>Try again</Button>}
    </div>
  );
}
export function Empty({ title, children, action }: { title: string; children?: ReactNode; action?: ReactNode }) {
  return <div className="flex flex-col items-start gap-1 rounded-xl border border-dashed border-line-strong px-6 py-8"><h3 className="text-[15px] font-semibold">{title}</h3><p className="max-w-[60ch] text-dim">{children}</p>{action && <div className="mt-3 flex flex-wrap gap-2">{action}</div>}</div>;
}
export function Stat({ label, value, note, help }: { label: string; value: ReactNode; note?: ReactNode; help?: string }) {
  return <div className="min-w-0"><div className="flex items-center gap-1.5 text-[13px] text-dim">{label}{help && <Help text={help} />}</div><div className="mt-0.5 truncate text-[22px] leading-tight font-semibold tracking-tight">{value}</div>{note && <div className="mt-0.5 text-[13px] text-dim">{note}</div>}</div>;
}
export const Bar = ({ value, color = "var(--color-c1)", className }: { value: number; color?: string; className?: string }) =>
  <span className={cn("block h-1.5 overflow-hidden rounded-full bg-raised", className)}><span className="block h-full rounded-full" style={{ width: `${Math.max(0, Math.min(1, value)) * 100}%`, background: color }} /></span>;
export const qualityColor = (s: number) => (s >= 90 ? "var(--color-good)" : s >= 75 ? "var(--color-c1)" : s >= 55 ? "var(--color-warn)" : "var(--color-bad)");
