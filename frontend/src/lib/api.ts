export type Source =
  | "exact_classical"
  | "classical_heuristic"
  | "ideal_quantum_simulation"
  | "noisy_quantum_simulation"
  | "real_quantum_hardware";

export type ProblemKind = "maxcut" | "coloring" | "tsp" | "jobshop";

export interface Instance {
  id: string;
  kind: ProblemKind;
  size: number;
  num_qubits: number;
  payload: Record<string, unknown>;
  attributes: Record<string, unknown>;
  optimum: number | null;
  origin: string;
}

export interface RunSummary {
  id: string;
  origin: "lab" | "benchmark";
  experiment: string | null;
  state: "queued" | "running" | "succeeded" | "failed";
  error: string | null;
  instance_id: string;
  problem: ProblemKind;
  size: number;
  algorithm: string;
  source: Source | null;
  status: string | null;
  seed: number | null;
  objective: number | null;
  optimum: number | null;
  feasible: boolean | null;
  approximation_ratio: number | null;
  optimality_gap: number | null;
  expected_ratio: number | null;
  runtime_s: number | null;
  num_evaluations: number | null;
  num_qubits: number | null;
  parameters: Record<string, unknown>;
  created_at: string;
}

export interface RunDetail extends RunSummary {
  optimal_probability: number | null;
  sample_feasible_rate: number | null;
  circuit_depth: number | null;
  two_qubit_gates: number | null;
  solution: unknown[] | null;
  angles: number[] | null;
  history: number[] | null;
  instance: Instance;
}

export interface Experiment {
  name: string;
  type: string;
  rows: number;
  manifest: {
    started_utc: string;
    duration_s: number;
    instances: number;
    config: { objective: string; assumptions: string[]; limitations: string[] };
    environment: { source_hash: string; packages: Record<string, string> };
  };
}

export interface Landscape {
  gammas: number[];
  betas: number[];
  values: number[][];
}

export type Row = Record<string, string | number | boolean | null>;
export type Analysis = Record<string, Row[]>;

function describe(detail: unknown): string {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((d: { loc?: unknown[]; msg?: string }) => {
        const field = d.loc?.at(-1);
        return field ? `${String(field)}: ${d.msg}` : d.msg;
      })
      .join(". ");
  }
  return "The server gave no details.";
}

export async function request<T>(path: string, body?: unknown): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, {
      method: body === undefined ? "GET" : "POST",
      headers: body === undefined ? undefined : { "content-type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new Error("Can't reach the QOpti API. Check that the backend is running on port 8000.");
  }
  if (!response.ok) {
    const payload = (await response.json().catch(() => ({}))) as { detail?: unknown };
    throw new Error(describe(payload.detail));
  }
  return (await response.json()) as T;
}

/** Poll a lab run until it succeeds or fails. */
export async function waitForRun(id: string, signal: AbortSignal): Promise<RunDetail> {
  for (;;) {
    const run = await request<RunDetail>(`/runs/${id}`);
    if (run.state === "succeeded" || run.state === "failed") return run;
    await new Promise((resolve) => setTimeout(resolve, 500));
    signal.throwIfAborted();
  }
}
