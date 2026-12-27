import {
  CartesianGrid,
  ErrorBar,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { Row, Source } from "../lib/api";
import { ratio } from "../lib/format";
import { SourceGlyph } from "./SourceMark";

/** Categorical colors in a fixed, colorblind-checked order. */
export const SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"];
/** One hue, light to dark, for ordered series such as circuit depth. */
export const ORDERED = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"];

export interface LineSeries {
  name: string;
  color: string;
  dashed?: boolean;
  points: { x: number; y: number | null; low?: number; high?: number }[];
}

type Merged = Record<string, number | [number, number] | null>;

/** Line chart with optional confidence whiskers, a legend and a shared tooltip. */
export function Lines(props: {
  series: LineSeries[];
  xLabel: string;
  yLabel: string;
  log?: boolean;
  logX?: boolean;
  domain?: [number | "auto", number | "auto"];
  format?: (value: number) => string;
  formatX?: (value: number) => string;
  height?: number;
}) {
  const format = props.format ?? ratio;
  const xs = [...new Set(props.series.flatMap((s) => s.points.map((p) => p.x)))].sort((a, b) => a - b);
  const data: Merged[] = xs.map((x) => {
    const row: Merged = { x };
    props.series.forEach((s, i) => {
      const point = s.points.find((p) => p.x === x);
      row[`y${i}`] = point?.y ?? null;
      if (point?.y != null && point.low !== undefined && point.high !== undefined) {
        row[`e${i}`] = [point.y - point.low, point.high - point.y];
      }
    });
    return row;
  });
  const axis = { stroke: "#c2c9d4", tick: { fill: "#56637a", fontSize: 13 } };
  return (
    <ResponsiveContainer width="100%" height={props.height ?? 340}>
      <LineChart data={data} margin={{ top: 8, right: 24, bottom: 24, left: 16 }}>
        <CartesianGrid stroke="#e3e8ef" vertical={false} />
        <XAxis
          {...axis}
          dataKey="x"
          type="number"
          scale={props.logX ? "log" : "linear"}
          domain={["dataMin", "dataMax"]}
          ticks={xs.length <= 12 ? xs : undefined}
          tickFormatter={props.formatX}
          padding={{ left: 12, right: 12 }}
          label={{ value: props.xLabel, position: "insideBottom", offset: -14, fill: "#56637a" }}
        />
        <YAxis
          {...axis}
          width={72}
          scale={props.log ? "log" : "auto"}
          domain={props.domain ?? ["auto", "auto"]}
          allowDataOverflow={props.log}
          tickFormatter={(v: number) => (props.log ? v.toExponential(0) : String(Number(v.toFixed(3))))}
          label={{ value: props.yLabel, angle: -90, position: "insideLeft", fill: "#56637a", style: { textAnchor: "middle" } }}
        />
        <Tooltip
          formatter={(value) => format(Number(value))}
          labelFormatter={(x) => `${props.xLabel}: ${props.formatX ? props.formatX(Number(x)) : x}`}
          itemStyle={{ color: "#10203a" }}
        />
        <Legend
          verticalAlign="top"
          align="left"
          wrapperStyle={{ paddingBottom: 12 }}
          formatter={(name) => <span style={{ color: "#10203a" }}>{name}</span>}
        />
        {props.series.map((s, i) => (
          <Line
            key={s.name}
            name={s.name}
            dataKey={`y${i}`}
            stroke={s.color}
            strokeWidth={2}
            strokeDasharray={s.dashed ? "6 4" : undefined}
            dot={s.points.length <= 40 && { r: 4, fill: s.color, stroke: "#fff", strokeWidth: 2, strokeDasharray: "none" }}
            activeDot={{ r: 6 }}
            connectNulls
            isAnimationActive={false}
          >
            {s.points.some((p) => p.low !== undefined) && (
              <ErrorBar isAnimationActive={false} dataKey={`e${i}`} stroke={s.color} width={4} strokeWidth={1.5} />
            )}
          </Line>
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}

/** Group rows into one line per distinct value of `by`. */
export function toSeries(
  rows: Row[],
  by: string,
  x: string,
  y: string,
  colors: string[],
  label: (value: string) => string = (v) => v,
): LineSeries[] {
  const names = [...new Set(rows.map((r) => String(r[by])))];
  return names.map((name, i) => ({
    name: label(name),
    color: colors[i % colors.length] ?? "#10203a",
    points: rows
      .filter((r) => String(r[by]) === name)
      .map((r) => ({
        x: Number(r[x]),
        y: r[y] == null ? null : Number(r[y]),
        ...(r.ci_low != null && r.ci_high != null
          ? { low: Number(r.ci_low), high: Number(r.ci_high) }
          : {}),
      })),
  }));
}

export interface Rung {
  label: string;
  source: Source;
  value: number;
  low: number;
  high: number;
}

/** Methods ranked on one shared scale, marked by provenance, with 95% intervals. */
export function Ladder({ rungs, min, max }: { rungs: Rung[]; min: number; max: number }) {
  const place = (v: number) => `${(100 * (Math.max(v, min) - min)) / (max - min)}%`;
  const ticks = Array.from({ length: 6 }, (_, i) => min + ((max - min) * i) / 5);
  return (
    <div className="grid grid-cols-[minmax(0,5.5rem)_1fr_3rem] gap-x-3 sm:grid-cols-[13rem_1fr_3.5rem] sm:gap-x-4">
      {rungs.map((r) => (
        <div
          key={r.label}
          className="group col-span-3 grid grid-cols-subgrid items-center py-1.5 hover:bg-wash"
          title={`${r.label}: ${ratio(r.value)}, 95% interval ${ratio(r.low)} to ${ratio(r.high)}`}
        >
          <span className="text-right text-sm leading-tight sm:text-base">{r.label}</span>
          <span className="relative block h-5">
            <span className="absolute inset-x-0 top-1/2 h-px bg-rule" />
            <span
              className="absolute top-1/2 h-[3px] -translate-y-1/2 bg-muted/50"
              style={{ left: place(r.low), width: `calc(${place(r.high)} - ${place(r.low)})` }}
            />
            <span
              className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2 rounded-full bg-white p-0.5"
              style={{ left: place(r.value) }}
            >
              <SourceGlyph source={r.source} size={14} />
            </span>
          </span>
          <span className="font-semibold tabular-nums">{ratio(r.value)}</span>
        </div>
      ))}
      <span />
      <span className="relative mt-1 block h-5 text-sm text-muted" aria-hidden="true">
        {ticks.map((t, i) => (
          <span key={t} className={`absolute -translate-x-1/2 tabular-nums ${i % 5 ? "hidden sm:block" : ""}`} style={{ left: place(t) }}>
            {t.toFixed(1)}
          </span>
        ))}
      </span>
      <span />
    </div>
  );
}
