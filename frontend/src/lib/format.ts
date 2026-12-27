import type { ProblemKind } from "./api";

export const PROBLEMS: Record<ProblemKind, string> = {
  maxcut: "Max-Cut",
  coloring: "Graph coloring",
  tsp: "Traveling salesperson",
  jobshop: "Job-shop scheduling",
};

export const ALGORITHMS: Record<string, string> = {
  qaoa: "QAOA",
  warm_start_qaoa: "Warm-start QAOA",
  cp_sat: "CP-SAT",
  enumeration: "Enumeration",
  held_karp: "Held-Karp",
  greedy: "Greedy",
  random_sampling: "Random sampling",
  simulated_annealing: "Simulated annealing",
  genetic_algorithm: "Genetic algorithm",
  goemans_williamson: "Goemans-Williamson",
};

export function ratio(value: number | null | undefined): string {
  return value == null ? "n/a" : value.toFixed(3);
}

export function compact(value: number | null | undefined): string {
  if (value == null) return "n/a";
  return Number.isInteger(value) ? value.toLocaleString("en") : Number(value.toPrecision(4)).toString();
}

export function seconds(value: number | null | undefined): string {
  if (value == null) return "n/a";
  if (value < 0.001) return "< 1 ms";
  return value < 1 ? `${Math.round(value * 1000)} ms` : `${value.toFixed(1)} s`;
}

const NAMES: Record<string, string> = {
  sdp: "SDP rounding",
  constrained_qaoa: "Constrained QAOA",
  scaling_qaoa: "Scaling of QAOA simulation",
  scaling_classical: "Scaling of classical methods",
  depth_optimizer: "Depth and optimizer",
  zne_linear: "ZNE, linear",
  zne_quadratic: "ZNE, quadratic",
  "readout+zne_linear": "Readout + ZNE, linear",
  "readout+zne_quadratic": "Readout + ZNE, quadratic",
  NELDER_MEAD: "Nelder-Mead",
  L_BFGS_B: "L-BFGS-B",
  erdos_renyi: "Random",
  barabasi_albert: "Scale-free",
  watts_strogatz: "Small-world",
  jobshop: "Job shop",
  tsp: "TSP",
  maxcut: "Max-Cut",
};

/** Display name for an identifier used in the recorded data. */
export function words(value: string): string {
  const known = NAMES[value];
  if (known) return known;
  const text = value.replaceAll("_", " ");
  return text.charAt(0).toUpperCase() + text.slice(1);
}
