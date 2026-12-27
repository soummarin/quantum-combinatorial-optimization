import type { Landscape, RunDetail } from "../lib/api";
import { ALGORITHMS, PROBLEMS, compact, ratio, seconds, words } from "../lib/format";
import { useApi } from "../lib/hooks";
import { Lines } from "./charts";
import { SolutionView } from "./SolutionView";
import { SourceMark } from "./SourceMark";
import { Await, Notice } from "./ui";

function Facts({ run }: { run: RunDetail }) {
  const quantum = run.circuit_depth !== null;
  const facts: [string, React.ReactNode][] = [
    ["Source", <SourceMark key="s" source={run.source} />],
    ["Status", run.status ? words(run.status) : "n/a"],
    ["Objective", `${compact(run.objective)} (optimum ${compact(run.optimum)})`],
    ["Approximation ratio", ratio(run.approximation_ratio)],
    ["Runtime", seconds(run.runtime_s)],
    [run.algorithm === "cp_sat" ? "Branches explored" : "Objective evaluations", compact(run.num_evaluations)],
  ];
  if (quantum) {
    const p = run.parameters as { shots?: number | null; final_shots?: number };
    facts.push(
      ["Expected ratio of one sample", ratio(run.expected_ratio)],
      ["Chance a sample is optimal", run.optimal_probability == null ? "n/a" : `${(100 * run.optimal_probability).toFixed(2)}%`],
      ["Feasible samples", run.sample_feasible_rate == null ? "n/a" : `${(100 * run.sample_feasible_rate).toFixed(1)}%`],
      ["Circuit", `${run.num_qubits} qubits, depth ${run.circuit_depth}, ${run.two_qubit_gates} two-qubit gates`],
      ["Shots", `${p.shots ?? "exact"} per evaluation, ${p.final_shots} final`],
    );
  }
  return (
    <dl className="grid grid-cols-[auto_1fr] gap-x-6 gap-y-1.5">
      {facts.map(([name, value]) => (
        <div key={name} className="col-span-2 grid grid-cols-subgrid border-b border-rule pb-1.5">
          <dt className="text-muted">{name}</dt>
          <dd className="font-medium">{value}</dd>
        </div>
      ))}
    </dl>
  );
}

/** Depth-1 landscape. A single blue ramp: darker is better. */
export function LandscapeMap({ data, angles }: { data: Landscape; angles: number[] | null }) {
  const flat = data.values.flat();
  const low = Math.min(...flat);
  const high = Math.max(...flat);
  const cell = 100 / data.gammas.length;
  const shade = (v: number) => `color-mix(in oklab, #0e3d7e ${(100 * (v - low)) / (high - low)}%, #e4effc)`;
  const inside = angles?.length === 2 && angles[0]! >= 0 && angles[0]! <= Math.PI && angles[1]! >= 0 && angles[1]! <= Math.PI / 2;
  return (
    <figure className="max-w-md">
      <svg viewBox="-9 -2 111 113" role="img" aria-label={`Expected ratio from ${ratio(low)} to ${ratio(high)} over both angles`}>
        {data.values.map((row, i) => row.map((v, j) => (
          <rect key={`${i}-${j}`} x={j * cell} y={100 - (i + 1) * cell} width={cell + 0.15} height={cell + 0.15} fill={shade(v)}>
            <title>{`gamma ${data.gammas[j]!.toFixed(2)}, beta ${data.betas[i]!.toFixed(2)}: ${ratio(v)}`}</title>
          </rect>
        )))}
        {inside && <circle cx={(100 * angles![0]!) / Math.PI} cy={100 - (200 * angles![1]!) / Math.PI} r="2.2" fill="#f47230" stroke="#fff" strokeWidth="0.9" />}
        <g fontSize="4.2" fill="#56637a">
          <text x="50" y="109" textAnchor="middle">gamma, 0 to π</text>
          <text transform="translate(-4 50) rotate(-90)" textAnchor="middle">beta, 0 to π/2</text>
        </g>
      </svg>
      <figcaption className="text-sm text-muted">
        Expected ratio runs from {ratio(low)} (light) to {ratio(high)} (dark).
        {inside && " The orange dot marks the angles this run found."}
      </figcaption>
    </figure>
  );
}

function AngleChart({ angles }: { angles: number[] }) {
  const p = angles.length / 2;
  const points = (values: number[]) => values.map((y, i) => ({ x: i + 1, y }));
  return (
    <Lines height={260} xLabel="Layer" yLabel="Angle" series={[
      { name: "gamma (cost)", color: "#257de0", points: points(angles.slice(0, p)) },
      { name: "beta (mixer)", color: "#f47230", points: points(angles.slice(p)) },
    ]} />
  );
}

export function RunReport({ run }: { run: RunDetail }) {
  const showLandscape = run.angles !== null && run.instance.num_qubits <= 12 && run.parameters.warm_start == null;
  const landscape = useApi<Landscape>(showLandscape ? `/instances/${run.instance_id}/landscape` : null);
  if (run.state === "failed") return <Notice>This run failed: {run.error}</Notice>;
  let best = Infinity;
  const history = (run.history ?? []).map((value, i) => ({ x: i + 1, y: value, best: (best = Math.min(best, value)) }));
  return (
    <div className="space-y-10">
      <p className="text-lg">
        {ALGORITHMS[run.algorithm] ?? run.algorithm} on {PROBLEMS[run.problem]}, {run.instance.size}{" "}
        {run.problem === "jobshop" ? "operations" : run.problem === "tsp" ? "cities" : "vertices"}
      </p>
      <div className="grid gap-10 lg:grid-cols-2">
        {run.solution ? (
          <SolutionView instance={run.instance} solution={run.solution} />
        ) : (
          <Notice>
            No feasible solution was found, so there is nothing to draw. Every sample broke a constraint.
            More shots or a deeper circuit may help.
          </Notice>
        )}
        <Facts run={run} />
      </div>
      {history.length > 1 && (
        <section>
          <h3 className="mb-2">Convergence</h3>
          <Lines height={280} xLabel={run.angles ? "Objective evaluation" : "Progress"} yLabel="Energy (lower is better)" format={compact}
            series={[
              { name: "Best so far", color: "#0e3d7e", points: history.map(({ x, best: y }) => ({ x, y })) },
              ...(run.angles ? [{ name: "Evaluated", color: "#84b9f3", points: history.map(({ x, y }) => ({ x, y })) }] : []),
            ]} />
        </section>
      )}
      {run.angles && (
        <div className="grid gap-10 lg:grid-cols-2">
          <section>
            <h3 className="mb-2">Optimized angles</h3>
            <AngleChart angles={run.angles} />
          </section>
          {showLandscape && (
            <section>
              <h3 className="mb-2">Depth-1 parameter landscape</h3>
              <Await of={landscape}>{(data) => <LandscapeMap data={data} angles={run.angles} />}</Await>
            </section>
          )}
        </div>
      )}
    </div>
  );
}
