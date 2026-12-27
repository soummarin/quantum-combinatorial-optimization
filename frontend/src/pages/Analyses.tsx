import { useState } from "react";
import type { Analysis, Row } from "../lib/api";
import { ALGORITHMS, compact, ratio, seconds, words } from "../lib/format";
import { useApi } from "../lib/hooks";
import { Lines, ORDERED, SERIES, toSeries } from "../components/charts";
import { Await, DataTable, Figure, PageHeader, Select, type Column } from "../components/ui";

const num = (key: string, label: string, format: (v: number) => string = ratio): Column => ({
  key,
  label,
  format: (v) => (v == null ? "n/a" : format(Number(v))),
});
const text = (key: string, label: string): Column => ({ key, label });
const name = (key: string, label: string): Column => ({ key, label, format: (v) => words(String(v)) });
const percent = (v: number) => `${(100 * v).toFixed(v < 0.1 ? 1 : 0)}%`;
const pValue = (v: number) => (v < 0.001 ? "< 0.001" : v.toFixed(3));
const INTERVAL = [num("ci_low", "95% low"), num("ci_high", "95% high")];

export function Compare() {
  const data = useApi<Analysis>("/analysis/comparative");
  const classical = useApi<Analysis>("/analysis/classical");
  return (
    <>
      <PageHeader title="Quantum versus classical">
        All methods solve identical instances with the same objective. Ratios are at most one, and one is optimal.
      </PageHeader>
      <Await of={data}>
        {(d) => {
          const methods = ["QAOA p=5", "QAOA p=1", "Goemans-Williamson", "Greedy"];
          const families = [...new Set(d.by_structure!.map((r) => String(r.family)))];
          return (
            <>
              <section className="mb-14">
                <h2 className="mb-1">Does graph structure change the picture?</h2>
                <p className="mb-4 max-w-2xl text-sm text-muted">Mean ratio of one draw on 12 vertices, by graph family.</p>
                <DataTable
                  rows={families.map((family) => ({
                    family: words(family),
                    ...Object.fromEntries(methods.map((m) => [m, d.by_structure!.find((r) => r.family === family && r.method === m)?.single_draw_ratio ?? null])),
                  }))}
                  columns={[text("family", "Graph family"), ...methods.map((m) => num(m, m))]}
                />
              </section>
              <section className="mb-14">
                <h2 className="mb-1">Paired tests</h2>
                <p className="mb-4 max-w-2xl text-sm text-muted">
                  Wilcoxon signed-rank over {d.tests![0]?.instances} instances, Holm-corrected. A negative difference means QAOA is worse.
                </p>
                <DataTable rows={d.tests!} columns={[
                  text("label", "Comparison"), num("mean_difference", "Mean difference"), ...INTERVAL,
                  text("wins", "QAOA better"), text("losses", "QAOA worse"), num("p_adjusted", "Adjusted p", pValue),
                ]} />
              </section>
            </>
          );
        }}
      </Await>
      <Await of={classical}>
        {(d) => (
          <section>
            <h2 className="mb-1">Classical baselines on all four problems</h2>
            <p className="mb-4 max-w-2xl text-sm text-muted">Larger instances than QAOA can be simulated on here.</p>
            <DataTable rows={d.summary!.map((r) => ({ ...r, problem: words(String(r.problem)), algorithm: ALGORITHMS[String(r.algorithm)] ?? null }))} columns={[
              text("problem", "Problem"), text("algorithm", "Method"), num("feasibility_rate", "Feasible", percent), num("mean_ratio", "Mean ratio"),
              num("optimal_share", "Optimal", percent), num("proven_share", "Proven optimal", percent), num("median_runtime_s", "Median runtime", seconds),
            ]} />
          </section>
        )}
      </Await>
    </>
  );
}

export function Qaoa() {
  const [mode, setMode] = useState("exact");
  const depth = useApi<Analysis>("/analysis/depth");
  const start = useApi<Analysis>("/analysis/initialization");
  const constrained = useApi<Analysis>("/analysis/constrained");
  return (
    <>
      <PageHeader title="QAOA parameters">
        How circuit depth, optimizer, starting angles and warm starts change the expected ratio of one sample.
      </PageHeader>
      <Await of={depth}>
        {(d) => {
          const rows = d.summary!.filter((r) => r.objective_mode === mode);
          return (
            <Figure title="Optimizers from random starts" note="Mean over 12 graphs with 10 vertices and five random starts, 200 evaluations at most." rows={rows}
              columns={[name("optimizer", "Optimizer"), text("qaoa_depth", "Depth"), num("mean", "Expected ratio"), ...INTERVAL,
                num("start_sensitivity", "Spread over starts"), num("mean_evaluations", "Evaluations used", (v) => v.toFixed(0))]}>
              <div className="mb-3 w-52">
                <Select label="Objective" value={mode} onChange={setMode} options={[["exact", "Exact expectation"], ["1024 shots", "1024 shots"]]} />
              </div>
              <Lines series={toSeries(rows, "optimizer", "qaoa_depth", "mean", SERIES, words)} xLabel="Circuit depth p" yLabel="Expected ratio" />
            </Figure>
          );
        }}
      </Await>
      <Await of={start}>
        {(d) => (
          <>
            <Figure title="Starting angles" note="Same graph family, COBYLA with 1024 shots." rows={d.summary!}
              columns={[name("initialization", "Start"), text("qaoa_depth", "Depth"), num("mean", "Expected ratio"), ...INTERVAL, num("start_sensitivity", "Spread over seeds")]}>
              <Lines series={toSeries(d.summary!, "initialization", "qaoa_depth", "mean", SERIES, words)} xLabel="Circuit depth p" yLabel="Expected ratio" />
            </Figure>
            <section className="mb-14">
              <h2 className="mb-1">Warm starts</h2>
              <p className="mb-4 max-w-2xl text-sm text-muted">
                Compare the first two ratios: the classical cut that seeds the circuit, and one sample from the trained circuit.
                Random cut is a control with no useful information.
              </p>
              <DataTable rows={d.warm_start!.map((r) => ({ ...r, warm_start: words(String(r.warm_start)) }))} columns={[
                text("warm_start", "Seed cut"), text("epsilon", "Epsilon"), text("qaoa_depth", "Depth"),
                num("warm_start_ratio", "Seed cut ratio"), num("expected_ratio", "Expected ratio"), num("best_sample_ratio", "Best sample"),
              ]} />
            </section>
          </>
        )}
      </Await>
      <Await of={constrained}>
        {(d) => (
          <section>
            <h2 className="mb-1">Constrained problems</h2>
            <p className="mb-4 max-w-2xl text-sm text-muted">Penalty factor 1, ordinary expectation objective. Samples are never repaired.</p>
            <DataTable rows={d.summary!.filter((r) => r.penalty_factor === 1 && r.cvar_alpha === 1)} columns={[
              text("label", "Problem"), text("num_qubits", "Qubits"), text("qaoa_depth", "Depth"), num("sample_feasible_rate", "Feasible samples", percent),
              num("optimal_probability", "Optimal samples", percent), num("uniform_optimal_probability", "Random bits optimal", (v) => `${(100 * v).toFixed(2)}%`),
              num("optimal_among_feasible", "Optimal among valid tours", percent), num("optimal_among_random_tours", "Random valid tour optimal", percent),
            ]} />
            <p className="mt-3 max-w-2xl text-sm text-muted">
              The last two columns apply to TSP only. When they agree, QAOA has learned to produce valid tours but not short ones.
            </p>
          </section>
        )}
      </Await>
    </>
  );
}

export function Noise() {
  const noise = useApi<Analysis>("/analysis/noise");
  const mitigation = useApi<Analysis>("/analysis/mitigation");
  const [depth, setDepth] = useState("1");
  return (
    <>
      <PageHeader title="Noise">
        Simulated depolarizing and readout noise on 8 vertices. Real processors also relax, drift and suffer crosstalk, so expect them to do worse.
      </PageHeader>
      <Await of={noise}>
        {(d) => {
          const noisy = d.summary!.filter((r) => r.mode === "noisy, trained on device");
          const ideal = d.summary!.filter((r) => r.mode === "ideal");
          const levels = toSeries(noisy, "noise_p2", "qaoa_depth", "mean", ORDERED, (v) => `${(100 * Number(v)).toFixed(1)}% gate error`);
          return (
            <Figure title="Deeper circuits help only while noise is low" note="One line per two-qubit error rate, trained on the noisy simulator." rows={d.summary!}
              columns={[text("mode", "Mode"), num("noise_p2", "Two-qubit error", percent), text("qaoa_depth", "Depth"), num("mean", "Expected ratio"), ...INTERVAL]}>
              <Lines xLabel="Circuit depth p" yLabel="Expected ratio" series={[
                { ...toSeries(ideal, "mode", "qaoa_depth", "mean", ["#56637a"])[0]!, name: "Ideal", dashed: true }, ...levels,
              ]} />
            </Figure>
          );
        }}
      </Await>
      <Await of={mitigation}>
        {(d) => {
          const rows = d.summary!.filter((r) => String(r.qaoa_depth) === depth);
          return (
            <Figure title="Error mitigation at equal shot cost" note="Relative error of the estimated expected cut. Lower is better. Mitigation corrects this estimate, not the sampled solutions." rows={rows}
              columns={[name("method", "Method"), num("noise_p2", "Two-qubit error", percent), num("mean", "Relative error"), ...INTERVAL]}>
              <div className="mb-3 w-52">
                <Select label="Circuit depth" value={depth} onChange={setDepth} options={[["1", "p = 1"], ["3", "p = 3"]]} />
              </div>
              <Lines series={toSeries(rows, "method", "noise_p2", "mean", SERIES, words)} logX formatX={percent} xLabel="Two-qubit error rate" yLabel="Relative error" />
            </Figure>
          );
        }}
      </Await>
    </>
  );
}

export function Scaling() {
  const success = useApi<Analysis>("/analysis/success");
  const classical = useApi<Analysis>("/analysis/scaling_classical");
  const resources = useApi<Analysis>("/analysis/resources");
  return (
    <>
      <PageHeader title="Scaling">What happens as instances grow, on both sides of the comparison.</PageHeader>
      <Await of={success}>
        {(d) => {
          const uniform = d.points!.filter((r) => r.qaoa_depth === 1);
          return (
            <>
              <Figure title="Chance that one sample is optimal" note="Noiseless QAOA at fixed transferred angles, 20 weighted graphs per size." rows={d.points!}
                columns={[text("qaoa_depth", "Depth"), text("size", "Vertices"), num("optimal_probability", "QAOA", (v) => v.toExponential(2)), num("uniform_optimal_probability", "Random guess", (v) => v.toExponential(2))]}>
                <Lines log domain={[1e-6, 1]} xLabel="Vertices" yLabel="Probability" format={(v) => v.toExponential(2)} series={[
                  ...toSeries(d.points!, "qaoa_depth", "size", "optimal_probability", ORDERED, (v) => `p = ${v}`),
                  { name: "Random guess", color: "#56637a", dashed: true, points: uniform.map((r) => ({ x: Number(r.size), y: Number(r.uniform_optimal_probability) })) },
                ]} />
              </Figure>
              <section className="mb-14">
                <h2 className="mb-1">Fitted decay</h2>
                <p className="mb-4 max-w-2xl text-sm text-muted">Probability falls as 2 to the power of minus a times n, on 6 to 18 vertices only. Extrapolating is not justified.</p>
                <DataTable rows={d.fit!} columns={[text("qaoa_depth", "Depth"), num("exponent", "Exponent a"), ...INTERVAL, num("uniform_exponent", "Random guess")]} />
              </section>
            </>
          );
        }}
      </Await>
      <Await of={classical}>
        {(d) => {
          const rows = d.summary!.filter((r) => r.family === "erdos_renyi").map((r): Row => ({ ...r, algorithm: ALGORITHMS[String(r.algorithm)] ?? null }));
          return (
            <Figure title="Classical runtime on Max-Cut" note="Median runtime at density 0.5, one thread. CP-SAT stops at a fixed work limit and stops proving optimality on larger graphs." rows={rows}
              columns={[text("algorithm", "Method"), text("size", "Vertices"), num("median_runtime_s", "Median runtime", seconds), num("ratio_to_best_known", "Ratio to best known"), num("proven_share", "Proven optimal", percent)]}>
              <Lines log domain={[1e-5, 100]} logX series={toSeries(rows, "algorithm", "size", "median_runtime_s", SERIES)} xLabel="Vertices" yLabel="Seconds" format={seconds} />
            </Figure>
          );
        }}
      </Await>
      <Await of={resources}>
        {(d) => (
          <section>
            <h2 className="mb-1">What one QAOA layer costs</h2>
            <p className="mb-4 max-w-2xl text-sm text-muted">Compiled to a heavy-hex device. Position and time encodings make the constrained problems grow fastest.</p>
            <DataTable rows={d.summary!.filter((r) => r.connectivity === "heavy_hex").map((r) => ({ ...r, problem: words(String(r.problem)) }))} columns={[
              text("problem", "Problem"), text("size", "Size"), text("num_qubits", "Qubits"), num("two_qubit_gates", "Two-qubit gates", compact), num("depth", "Circuit depth", compact),
            ]} />
          </section>
        )}
      </Await>
    </>
  );
}

const STRATEGIES: [string, string][] = [
  ["fixed_oracle", "Best fixed in hindsight"],
  ["fixed_tuned", "Fixed, tuned beforehand"],
  ["adaptive", "Adaptive"],
  ["fixed_default", "Fixed default"],
  ["fixed_average", "Average fixed"],
  ["untrained_transfer", "Transferred angles, no training"],
];
const ABLATION: [string, string][] = [
  ["fixed_tuned_no_transfer", "Fixed, tuned beforehand"],
  ["adaptive_no_transfer", "Adaptive"],
  ["fixed_default", "Fixed default"],
];
const strategyName = (key: string) => [...STRATEGIES, ...ABLATION].find(([k]) => k === key)?.[1] ?? key;

export function Adaptive() {
  const data = useApi<Analysis>("/analysis/adaptive");
  const kilo = (v: number) => `${v / 1000}k`;
  const four = (v: number) => v.toFixed(4);
  const columns: Column[] = [{ key: "strategy", label: "Strategy", format: (v) => strategyName(String(v)) }, num("budget", "Layer-shots", kilo), num("mean", "Expected ratio"), ...INTERVAL];
  const testColumns: Column[] = [
    { key: "comparator", label: "Against", format: (v) => strategyName(String(v)) }, num("budget", "Layer-shots", kilo),
    num("mean_difference", "Mean difference", four), num("ci_low", "95% low", four), num("ci_high", "95% high", four),
    text("wins", "Better"), text("losses", "Worse"), text("ties", "Tied"), num("p_adjusted", "Adjusted p", pValue),
  ];
  return (
    <>
      <PageHeader title="Adaptive strategy">
        Successive halving picks depth, starting angles, optimizer and shots during the run. The question is whether that
        beats committing to one configuration at the same quantum budget.
      </PageHeader>
      <Await of={data}>
        {(d) => {
          const pick = (set: [string, string][]) => set.flatMap(([key]) => d.summary!.filter((r) => r.strategy === key));
          const chart = (rows: Row[]) => (
            <Lines logX formatX={kilo} xLabel="Budget in layer-shots" yLabel="Expected ratio" series={toSeries(rows, "strategy", "budget", "mean", SERIES, strategyName)} />
          );
          const tests = (family: string) => (
            <section className="mb-14">
              <h2 className="mb-1">Adaptive against each alternative</h2>
              <p className="mb-4 max-w-2xl text-sm text-muted">Paired over {d.tests![0]?.instances} test instances, Holm-corrected across this table. Positive differences favor the adaptive strategy.</p>
              <DataTable rows={d.tests!.filter((r) => r.family === family)} columns={testColumns} />
            </section>
          );
          return (
            <>
              <Figure title="Expected ratio against budget" note="Held-out test graphs with 10 vertices. A layer-shot is one circuit layer executed once." rows={pick(STRATEGIES)} columns={columns}>
                {chart(pick(STRATEGIES))}
              </Figure>
              {tests("primary")}
              <Figure title="Without transferred angles" note="Exploratory: added after the first results were seen. It shows the case where no related problem has been solved before." rows={pick(ABLATION)} columns={columns}>
                {chart(pick(ABLATION))}
              </Figure>
              {tests("ablation")}
            </>
          );
        }}
      </Await>
    </>
  );
}
