import { useEffect, useRef, useState, type FormEvent } from "react";
import { request, waitForRun, type Instance, type ProblemKind, type RunDetail, type RunSummary } from "../lib/api";
import { ALGORITHMS, PROBLEMS, compact, ratio, seconds } from "../lib/format";
import { RunReport } from "../components/RunReport";
import { SolutionView } from "../components/SolutionView";
import { SourceMark } from "../components/SourceMark";
import { Notice, NumberField, PageHeader, Select } from "../components/ui";

const FAMILIES: [string, string][] = [
  ["erdos_renyi", "Random (Erdős-Rényi)"],
  ["regular", "Regular"],
  ["barabasi_albert", "Scale-free (Barabási-Albert)"],
  ["watts_strogatz", "Small-world (Watts-Strogatz)"],
  ["complete", "Complete"],
];

const SIZE_LIMITS: Record<ProblemKind, [number, number]> = {
  maxcut: [3, 24],
  coloring: [3, 8],
  tsp: [4, 9],
  jobshop: [2, 3],
};

function InstanceForm({ onCreate }: { onCreate: (instance: Instance) => void }) {
  const [kind, setKind] = useState<ProblemKind>("maxcut");
  const [size, setSize] = useState(8);
  const [family, setFamily] = useState("erdos_renyi");
  const [density, setDensity] = useState(0.5);
  const [weighted, setWeighted] = useState(true);
  const [seed, setSeed] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const graph = kind === "maxcut" || kind === "coloring";

  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    const spec =
      kind === "jobshop"
        ? { kind, num_jobs: size, seed }
        : { kind, n: size, seed, ...(graph && { family, density }), ...(kind === "maxcut" && { weighted }) };
    try {
      onCreate(await request<Instance>("/instances", spec));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <form onSubmit={submit} className="space-y-4">
      <h2>Problem</h2>
      <Select label="Problem type" value={kind} options={Object.entries(PROBLEMS)}
        onChange={(v) => {
          const next = v as ProblemKind;
          setKind(next);
          setSize({ maxcut: 8, coloring: 4, tsp: 4, jobshop: 2 }[next]);
        }} />
      <NumberField label={{ maxcut: "Vertices", coloring: "Vertices", tsp: "Cities", jobshop: "Jobs" }[kind]}
        value={size} min={SIZE_LIMITS[kind][0]} max={SIZE_LIMITS[kind][1]} onChange={setSize} />
      {graph && (
        <>
          <Select label="Graph structure" value={family} options={FAMILIES} onChange={setFamily} />
          <NumberField label="Edge density" value={density} min={0.1} max={1} step={0.05} onChange={setDensity} />
        </>
      )}
      {kind === "maxcut" && (
        <label className="flex items-center gap-2">
          <input type="checkbox" checked={weighted} onChange={(e) => setWeighted(e.target.checked)} />
          Random edge weights from 1 to 10
        </label>
      )}
      <NumberField label="Seed" value={seed} min={0} max={99999} onChange={setSeed} hint="The same seed always gives the same instance." />
      {error && <Notice>{error}</Notice>}
      <button className="button w-full" disabled={busy}>{busy ? "Generating…" : "Generate instance"}</button>
    </form>
  );
}

const NOISE: Record<string, { p1: number; p2: number; readout: number } | null> = {
  none: null,
  low: { p1: 0.0001, p2: 0.001, readout: 0.002 },
  medium: { p1: 0.001, p2: 0.01, readout: 0.02 },
  high: { p1: 0.005, p2: 0.05, readout: 0.1 },
};

function AlgorithmForm({ instance, busy, onRun }: {
  instance: Instance;
  busy: boolean;
  onRun: (algorithm: string, parameters: Record<string, unknown>, seed: number) => void;
}) {
  const [algorithm, setAlgorithm] = useState("qaoa");
  const [depth, setDepth] = useState(2);
  const [optimizer, setOptimizer] = useState("COBYLA");
  const [initialization, setInitialization] = useState("ramp");
  const [warmStart, setWarmStart] = useState("none");
  const [noise, setNoise] = useState("none");
  const [evaluations, setEvaluations] = useState(100);
  const [shots, setShots] = useState(1024);
  const [seed, setSeed] = useState(0);
  const special: Record<string, ProblemKind> = { held_karp: "tsp", goemans_williamson: "maxcut" };
  const options = Object.entries(ALGORITHMS).filter(
    ([key]) => key !== "warm_start_qaoa" && (special[key] ?? instance.kind) === instance.kind,
  );

  function submit(event: FormEvent) {
    event.preventDefault();
    const parameters =
      algorithm === "qaoa"
        ? {
            depth, optimizer, initialization, shots, final_shots: shots, max_evaluations: evaluations,
            noise: NOISE[noise], warm_start: warmStart === "none" ? null : warmStart,
          }
        : {};
    onRun(algorithm, parameters, seed);
  }

  return (
    <form onSubmit={submit} className="space-y-4">
      <h2>Algorithm</h2>
      <Select label="Method" value={algorithm} options={options} onChange={setAlgorithm} />
      {algorithm === "qaoa" && (
        <>
          <NumberField label="Circuit depth p" value={depth} min={1} max={5} onChange={setDepth} />
          <Select label="Classical optimizer" value={optimizer} onChange={setOptimizer}
            options={[["COBYLA", "COBYLA"], ["SPSA", "SPSA"], ["NELDER_MEAD", "Nelder-Mead"], ["L_BFGS_B", "L-BFGS-B"]]} />
          <Select label="Initial angles" value={initialization} onChange={setInitialization}
            options={[["ramp", "Annealing ramp"], ["transfer", "Transferred from other graphs"], ["interp", "Interpolated from lower depth"], ["random", "Random"]]} />
          {instance.kind === "maxcut" && (
            <Select label="Warm start" value={warmStart} onChange={setWarmStart}
              options={[["none", "None"], ["greedy", "Greedy cut"], ["sdp", "SDP rounding"]]} />
          )}
          <Select label="Noise" value={noise} onChange={(v) => { setNoise(v); if (v !== "none") setEvaluations(Math.min(evaluations, 60)); }}
            options={[["none", "None (ideal)"], ["low", "Low: 0.1% per two-qubit gate"], ["medium", "Medium: 1%"], ["high", "High: 5%"]]} />
          <NumberField label="Objective evaluations" value={evaluations} min={1} max={noise === "none" ? 400 : 100} onChange={setEvaluations} />
          <NumberField label="Shots per evaluation" value={shots} min={16} max={8192} onChange={setShots} />
        </>
      )}
      <NumberField label="Seed" value={seed} min={0} max={99999} onChange={setSeed} />
      <button className="button w-full" disabled={busy}>{busy ? "Running…" : "Run"}</button>
    </form>
  );
}

export function Lab() {
  const [instance, setInstance] = useState<Instance | null>(null);
  const [runs, setRuns] = useState<RunDetail[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const abort = useRef(new AbortController());
  useEffect(() => {
    const controller = new AbortController();
    abort.current = controller;
    return () => controller.abort();
  }, []);

  async function run(algorithm: string, parameters: Record<string, unknown>, seed: number) {
    const { signal } = abort.current;
    setBusy(true);
    setError(null);
    try {
      const queued = await request<RunSummary>("/runs", { instance_id: instance!.id, algorithm, parameters, seed });
      const done = await waitForRun(queued.id, signal);
      setRuns((previous) => [done, ...previous]);
      setSelected(done.id);
    } catch (e) {
      if (!signal.aborted) setError((e as Error).message);
    } finally {
      if (!signal.aborted) setBusy(false);
    }
  }

  const shown = runs.find((r) => r.id === selected);
  return (
    <>
      <PageHeader title="Lab">
        Generate an instance, then run several methods on it and compare them. Every instance is also solved
        to proven optimality, so each result is scored against the true optimum.
      </PageHeader>
      <div className="grid gap-12 md:grid-cols-[15rem_1fr]">
        <div className="space-y-10">
          <InstanceForm onCreate={(created) => { setInstance(created); setRuns([]); setSelected(null); setError(null); }} />
          {instance && <AlgorithmForm key={instance.kind} instance={instance} busy={busy} onRun={run} />}
        </div>
        <div className="min-w-0 space-y-10">
          {error && <Notice>{error}</Notice>}
          {!instance && <p className="text-muted">Generate an instance to begin.</p>}
          {instance && !shown && (
            <section>
              <h2 className="mb-1">{PROBLEMS[instance.kind]}</h2>
              <p className="mb-4 text-muted">
                Needs {instance.num_qubits} qubits. Proven optimum: {compact(instance.optimum)}.
              </p>
              <SolutionView instance={instance} solution={null} />
            </section>
          )}
          {runs.length > 0 && (
            <section>
              <h2 className="mb-2">Runs on this instance</h2>
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="border-b border-ink text-left">
                      {["Method", "Source", "Objective", "Ratio", "One sample", "Runtime"].map((h) => (
                        <th key={h} scope="col" className="py-2 pr-4 font-semibold">{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {runs.map((r) => (
                      <tr key={r.id} className={`border-b border-rule ${r.id === selected ? "bg-wash" : ""}`}>
                        <td className="py-1.5 pr-4">
                          <button type="button" className="link" aria-pressed={r.id === selected} onClick={() => setSelected(r.id)}>
                            {ALGORITHMS[r.algorithm]}{r.angles ? ` p=${r.angles.length / 2}` : ""}
                          </button>
                        </td>
                        <td className="py-1.5 pr-4">{r.state === "failed" ? "Failed" : <SourceMark source={r.source} />}</td>
                        <td className="py-1.5 pr-4">{compact(r.objective)}</td>
                        <td className="py-1.5 pr-4">{ratio(r.approximation_ratio)}</td>
                        <td className="py-1.5 pr-4">{ratio(r.expected_ratio)}</td>
                        <td className="py-1.5 pr-4">{seconds(r.runtime_s)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}
          {shown && <RunReport run={shown} />}
        </div>
      </div>
    </>
  );
}
