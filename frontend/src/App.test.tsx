import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, test, vi } from "vitest";
import { App } from "./App";
import { toSeries } from "./components/charts";
import { MaxCutView } from "./components/SolutionView";
import { SOURCES, SourceMark } from "./components/SourceMark";
import { compact, ratio, seconds } from "./lib/format";
import type { Instance, RunDetail, Source } from "./lib/api";

const triangle: Instance = {
  id: "maxcut-3-abc", kind: "maxcut", size: 3, num_qubits: 3, optimum: 7, origin: "lab", attributes: {},
  payload: { n: 3, edges: [[0, 1, 2], [1, 2, 5], [0, 2, 1]] },
};

const run: RunDetail = {
  id: "r1", origin: "lab", experiment: null, state: "succeeded", error: null, instance_id: triangle.id,
  problem: "maxcut", size: 3, algorithm: "qaoa", source: "noisy_quantum_simulation", status: "heuristic_completed",
  seed: 0, objective: 7, optimum: 7, feasible: true, approximation_ratio: 1, optimality_gap: 0, expected_ratio: 0.8123,
  runtime_s: 0.25, num_evaluations: 2, num_qubits: 3, parameters: { shots: 64, final_shots: 64 }, created_at: "2026-01-01T00:00:00Z",
  optimal_probability: 0.5, sample_feasible_rate: 1, circuit_depth: 12, two_qubit_gates: 6,
  solution: [0, 1, 0], angles: [0.1, 0.2], history: [-3, -5], instance: triangle,
};

type Handler = (path: string, init?: RequestInit) => [number, unknown];

function serve(handler: Handler) {
  const mock = vi.fn(async (path: string, init?: RequestInit) => {
    const [status, body] = handler(path, init);
    return new Response(JSON.stringify(body), { status });
  });
  vi.stubGlobal("fetch", mock);
  return mock;
}

test("every provenance has its own label and a glyph", () => {
  const { container } = render(<>{(Object.keys(SOURCES) as Source[]).map((s) => <SourceMark key={s} source={s} />)}</>);
  expect(screen.getByText("Real quantum hardware")).toBeInTheDocument();
  expect(new Set([...container.querySelectorAll("svg")].map((s) => s.innerHTML)).size).toBe(5);
});

test("the partition explanation is computed from the graph", () => {
  render(<MaxCutView instance={triangle} solution={[0, 1, 0]} />);
  expect(screen.getByText(/2 of 3 edges, carrying 7 of the total\s+weight 8/)).toBeInTheDocument();
  expect(screen.getByRole("img", { name: "Cut of weight 7 out of 8" })).toBeInTheDocument();
});

test("missing values are never shown as numbers", () => {
  expect([ratio(null), compact(null), seconds(null)]).toEqual(["n/a", "n/a", "n/a"]);
  expect(seconds(0.0421)).toBe("42 ms");
});

test("series keep gaps for missing points and carry intervals", () => {
  const [a, b] = toSeries(
    [{ k: "a", x: 1, y: 0.5, ci_low: 0.4, ci_high: 0.6 }, { k: "b", x: 1, y: null }], "k", "x", "y", ["#000", "#111"],
  );
  expect(a!.points[0]).toEqual({ x: 1, y: 0.5, low: 0.4, high: 0.6 });
  expect(b!.points[0]).toEqual({ x: 1, y: null });
});

test("lab: generate, run and read the result with its source", async () => {
  const mock = serve((path) => {
    if (path === "/api/instances") return [201, triangle];
    if (path === "/api/runs") return [202, { ...run, state: "running" }];
    if (path === "/api/runs/r1") return [200, run];
    return [200, { gammas: [0, 1], betas: [0, 1], values: [[0.5, 0.6], [0.7, 0.8]] }];
  });
  window.location.hash = "#/lab";
  render(<App />);
  await userEvent.click(screen.getByRole("button", { name: "Generate instance" }));
  expect(await screen.findByText(/Proven optimum: 7/)).toBeInTheDocument();
  await userEvent.click(screen.getByRole("button", { name: "Run" }));
  const table = await screen.findByRole("table");
  expect(within(table).getByText("Noisy quantum simulation")).toBeInTheDocument();
  expect(within(table).getByText("0.812")).toBeInTheDocument();
  const body = JSON.parse(mock.mock.calls.find(([p]) => p === "/api/runs")![1]!.body as string);
  expect(body).toMatchObject({ instance_id: triangle.id, algorithm: "qaoa", parameters: { depth: 2, noise: null } });
});

test("lab: a refused request explains why", async () => {
  serve(() => [422, { detail: [{ loc: ["body", "n"], msg: "Input should be less than or equal to 24" }] }]);
  window.location.hash = "#/lab";
  render(<App />);
  await userEvent.click(screen.getByRole("button", { name: "Generate instance" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("n: Input should be less than or equal to 24");
});

test("runs: filters reach the API and the export link", async () => {
  const mock = serve(() => [200, { total: 1, items: [run] }]);
  window.location.hash = "#/runs";
  render(<App />);
  await screen.findByRole("table");
  await userEvent.selectOptions(screen.getByLabelText("Problem"), "tsp");
  await waitFor(() => expect(mock.mock.calls.at(-1)![0]).toContain("problem=tsp"));
  expect(screen.getByRole("link", { name: "Export CSV" })).toHaveAttribute("href", "/api/runs/export?problem=tsp&format=csv");
});

test("overview: ranks recorded methods and offers the numbers as a table", async () => {
  const row = { size: 12, ci_low: 0.7, ci_high: 0.9, best_ratio: 1, optimal_share: 1, instances: 48 };
  serve((path) => path.includes("experiments") ? [200, []] : [200, { summary: [
    { ...row, method: "QAOA p=1", source: "ideal_quantum_simulation", single_draw_ratio: 0.8 },
    { ...row, method: "CP-SAT", source: "exact_classical", single_draw_ratio: 1 },
  ] }]);
  render(<App />);
  await userEvent.click(await screen.findByRole("button", { name: "Show table" }));
  expect(within(screen.getByRole("table")).getByText("QAOA p=1")).toBeInTheDocument();
  expect(screen.getByText(/Nothing is recorded yet/)).toBeInTheDocument();
});

test("an unreachable API says what to do", async () => {
  vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("network")));
  window.location.hash = "#/noise";
  render(<App />);
  expect((await screen.findAllByRole("alert"))[0]).toHaveTextContent("Check that the backend is running");
});
