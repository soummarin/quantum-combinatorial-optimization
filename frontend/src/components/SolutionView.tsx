import type { Instance } from "../lib/api";
import { compact } from "../lib/format";
import { SERIES } from "./charts";

type Point = [number, number];
const SIZE = 340;

function circle(n: number): Point[] {
  return Array.from({ length: n }, (_, i) => {
    const angle = (2 * Math.PI * i) / n - Math.PI / 2;
    return [SIZE / 2 + 140 * Math.cos(angle), SIZE / 2 + 140 * Math.sin(angle)];
  });
}

/** Sides A and B become two arcs facing each other, so cut edges visibly cross the gap. */
function split(sides: number[]): Point[] {
  const count = [sides.filter((s) => s === 0).length, sides.filter((s) => s === 1).length];
  const seen = [0, 0];
  return sides.map((s) => {
    const index = seen[s]!++;
    const t = count[s]! > 1 ? index / (count[s]! - 1) - 0.5 : 0;
    const bulge = 55 * (1 - 4 * t * t);
    return [s === 0 ? 100 - bulge : SIZE - 100 + bulge, SIZE / 2 + t * 280];
  });
}

export function MaxCutView({ instance, solution }: { instance: Instance; solution: number[] | null }) {
  const edges = instance.payload.edges as [number, number, number][];
  const points = solution ? split(solution) : circle(instance.size);
  const isCut = (i: number, j: number) => solution !== null && solution[i] !== solution[j];
  const total = edges.reduce((sum, [, , w]) => sum + w, 0);
  const heaviest = Math.max(...edges.map(([, , w]) => w));
  const cut = edges.filter(([i, j]) => isCut(i, j));
  const weight = cut.reduce((sum, [, , w]) => sum + w, 0);
  const members = (side: number) => solution!.flatMap((s, i) => (s === side ? [i] : [])).join(", ");
  return (
    <div>
      <svg viewBox={`0 0 ${SIZE} ${SIZE}`} className="w-full max-w-md" role="img"
        aria-label={solution ? `Cut of weight ${weight} out of ${total}` : "Problem graph"}>
        {[...edges].sort((a, b) => Number(isCut(a[0], a[1])) - Number(isCut(b[0], b[1]))).map(([i, j, w]) => (
          <line
            key={`${i}-${j}`}
            x1={points[i]![0]} y1={points[i]![1]} x2={points[j]![0]} y2={points[j]![1]}
            stroke={isCut(i, j) ? "var(--color-ink)" : "#b4bfce"}
            strokeWidth={0.75 + (1.75 * w) / heaviest}
            strokeDasharray={solution && !isCut(i, j) ? "3 4" : undefined}
          >
            <title>{`Edge ${i} to ${j}, weight ${w}${solution ? (isCut(i, j) ? ", cut" : ", not cut") : ""}`}</title>
          </line>
        ))}
        {points.map(([x, y], i) => (
          <g key={i} style={{ transform: `translate(${x}px, ${y}px)`, transition: "transform 500ms ease-out" }}>
            <circle r="13" fill={solution ? (solution[i] ? SERIES[1] : SERIES[0]) : "var(--color-ink)"} stroke="#fff" strokeWidth="2" />
            <text textAnchor="middle" dy="4" fontSize="12" fontWeight="600" fill="#fff">{i}</text>
          </g>
        ))}
      </svg>
      {solution && (
        <p className="mt-3 max-w-prose">
          The partition puts vertices {members(0)} on the left and {members(1)} on the right. Solid lines
          cross it: {cut.length} of {edges.length} edges, carrying {compact(weight)} of the total
          weight {compact(total)}. Dashed edges stay inside one side and add nothing to the cut.
        </p>
      )}
    </div>
  );
}

function ColoringView({ instance, solution }: { instance: Instance; solution: number[] | null }) {
  const edges = instance.payload.edges as [number, number][];
  const points = circle(instance.size);
  return (
    <div>
      <svg viewBox={`0 0 ${SIZE} ${SIZE}`} className="w-full max-w-md" role="img" aria-label="Graph coloring">
        {edges.map(([i, j]) => (
          <line key={`${i}-${j}`} x1={points[i]![0]} y1={points[i]![1]} x2={points[j]![0]} y2={points[j]![1]} stroke="#8c99ab" strokeWidth="1.5" />
        ))}
        {points.map(([x, y], i) => (
          <g key={i} transform={`translate(${x} ${y})`}>
            <circle r="17" fill={solution ? SERIES[solution[i]!] : "var(--color-ink)"} stroke="#fff" strokeWidth="2" />
            <text textAnchor="middle" dy="4" fontSize="12" fontWeight="600" fill={solution ? "#10203a" : "#fff"}>
              {solution ? `${i}:${solution[i]}` : i}
            </text>
          </g>
        ))}
      </svg>
      {solution && <p className="mt-3">Labels read vertex:color. {new Set(solution).size} colors are used.</p>}
    </div>
  );
}

function TourView({ instance, solution }: { instance: Instance; solution: number[] | null }) {
  const cities = (instance.payload.coordinates as Point[]).map(([x, y]): Point => [20 + 3 * x, 20 + 3 * y]);
  return (
    <div>
      <svg viewBox={`0 0 ${SIZE} ${SIZE}`} className="w-full max-w-md" role="img" aria-label="Cities and tour">
        {solution && (
          <polygon points={solution.map((c) => cities[c]!.join(",")).join(" ")} fill="none" stroke="var(--color-accent)" strokeWidth="2" />
        )}
        {cities.map(([x, y], i) => (
          <g key={i} transform={`translate(${x} ${y})`}>
            <circle r="12" fill="var(--color-ink)" stroke="#fff" strokeWidth="2" />
            <text textAnchor="middle" dy="4" fontSize="12" fontWeight="600" fill="#fff">{i}</text>
          </g>
        ))}
      </svg>
      {solution && <p className="mt-3">Tour: {[...solution, solution[0]].join(", ")}.</p>}
    </div>
  );
}

function ScheduleView({ instance, solution }: { instance: Instance; solution: number[][] | null }) {
  const jobs = instance.payload.jobs as [number, number][][];
  if (!solution) {
    return (
      <ul className="space-y-1">
        {jobs.map((job, j) => (
          <li key={j}>
            Job {j}: {job.map(([m, p]) => `machine ${m} for ${p}`).join(", then ")}
          </li>
        ))}
      </ul>
    );
  }
  const machines = 1 + Math.max(...jobs.flat().map(([m]) => m));
  const makespan = Math.max(...jobs.flatMap((job, j) => job.map(([, p], k) => solution[j]![k]! + p)));
  const unit = (SIZE - 70) / makespan;
  return (
    <svg viewBox={`0 0 ${SIZE} ${machines * 44 + 30}`} className="w-full max-w-md" role="img" aria-label={`Schedule with makespan ${makespan}`}>
      {Array.from({ length: machines }, (_, m) => (
        <text key={m} x="0" y={m * 44 + 27} fontSize="12" fill="#56637a">Machine {m}</text>
      ))}
      {jobs.flatMap((job, j) => job.map(([m, p], k) => (
        <g key={`${j}-${k}`} transform={`translate(${65 + solution[j]![k]! * unit} ${m * 44 + 6})`}>
          <rect width={p * unit - 2} height="34" fill={SERIES[j]} />
          <text x="7" y="21" fontSize="12" fontWeight="600" fill="#10203a">Job {j}</text>
        </g>
      )))}
      {Array.from({ length: makespan + 1 }, (_, t) => (
        <text key={t} x={65 + t * unit} y={machines * 44 + 20} fontSize="11" textAnchor="middle" fill="#56637a">{t}</text>
      ))}
    </svg>
  );
}

export function SolutionView({ instance, solution }: { instance: Instance; solution: unknown[] | null }) {
  switch (instance.kind) {
    case "maxcut":
      return <MaxCutView instance={instance} solution={solution as number[] | null} />;
    case "coloring":
      return <ColoringView instance={instance} solution={solution as number[] | null} />;
    case "tsp":
      return <TourView instance={instance} solution={solution as number[] | null} />;
    case "jobshop":
      return <ScheduleView instance={instance} solution={solution as number[][] | null} />;
  }
}
