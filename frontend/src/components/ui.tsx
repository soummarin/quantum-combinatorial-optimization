import { useId, useState, type ReactNode } from "react";
import type { Row } from "../lib/api";
import type { Loaded } from "../lib/hooks";

export function PageHeader({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <header className="mb-10 max-w-3xl">
      <h1>{title}</h1>
      {children && <p className="mt-3 text-muted">{children}</p>}
    </header>
  );
}

export function Notice({ children }: { children: ReactNode }) {
  return (
    <p role="alert" className="border-l-4 border-critical bg-wash px-4 py-3">
      {children}
    </p>
  );
}

/** Shows loading and error states, then renders the data. */
export function Await<T>({ of, children }: { of: Loaded<T>; children: (data: T) => ReactNode }) {
  if (of.error) return <Notice>{of.error}</Notice>;
  if (of.data === null) return <p className="py-8 text-muted">Loading…</p>;
  return <>{children(of.data)}</>;
}

export interface Column {
  key: string;
  label: string;
  format?: (value: Row[string], row: Row) => ReactNode;
}

export function DataTable({ rows, columns }: { rows: Row[]; columns: Column[] }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse text-sm">
        <thead>
          <tr className="border-b border-ink text-left">
            {columns.map((c) => (
              <th key={c.key} scope="col" className="py-2 pr-5 align-bottom font-semibold">
                {c.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i} className="border-b border-rule">
              {columns.map((c) => (
                <td key={c.key} className="py-1.5 pr-5">
                  {c.format ? c.format(row[c.key] ?? null, row) : String(row[c.key] ?? "n/a")}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** A chart with its caption and an equivalent table one click away. */
export function Figure(props: {
  title: string;
  note?: string;
  rows: Row[];
  columns: Column[];
  children: ReactNode;
}) {
  const [table, setTable] = useState(false);
  const id = useId();
  return (
    <section className="mb-14" aria-labelledby={id}>
      <div className="mb-4 flex items-start justify-between gap-6">
        <div className="max-w-2xl">
          <h2 id={id}>{props.title}</h2>
          {props.note && <p className="mt-1 text-sm text-muted">{props.note}</p>}
        </div>
        <button type="button" className="button-quiet shrink-0" onClick={() => setTable(!table)}>
          {table ? "Show chart" : "Show table"}
        </button>
      </div>
      {table ? <DataTable rows={props.rows} columns={props.columns} /> : props.children}
    </section>
  );
}

export function Labeled({ label, hint, children }: { label: string; hint?: string; children: ReactNode }) {
  return (
    <label className="block">
      <span className="mb-1 block text-sm font-medium">{label}</span>
      {children}
      {hint && <span className="mt-1 block text-xs text-muted">{hint}</span>}
    </label>
  );
}

export function Select(props: {
  label: string;
  value: string;
  options: [string, string][];
  onChange: (value: string) => void;
}) {
  return (
    <Labeled label={props.label}>
      <select className="field" value={props.value} onChange={(e) => props.onChange(e.target.value)}>
        {props.options.map(([value, label]) => (
          <option key={value} value={value}>
            {label}
          </option>
        ))}
      </select>
    </Labeled>
  );
}

export function NumberField(props: {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  hint?: string;
  onChange: (value: number) => void;
}) {
  return (
    <Labeled label={props.label} hint={props.hint}>
      <input
        className="field"
        type="number"
        required
        min={props.min}
        max={props.max}
        step={props.step ?? 1}
        value={Number.isNaN(props.value) ? "" : props.value}
        onChange={(e) => props.onChange(e.target.valueAsNumber)}
      />
    </Labeled>
  );
}
