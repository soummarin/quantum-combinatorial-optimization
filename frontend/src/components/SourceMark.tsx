import type { Source } from "../lib/api";

/** Provenance is encoded three ways: shape, color and words. Never color alone. */
export const SOURCES: Record<Source, { label: string; color: string; meaning: string }> = {
  exact_classical: {
    label: "Exact classical",
    color: "var(--color-exact)",
    meaning: "Proven optimal by a classical solver",
  },
  classical_heuristic: {
    label: "Classical heuristic",
    color: "var(--color-heuristic)",
    meaning: "Classical method without an optimality proof",
  },
  ideal_quantum_simulation: {
    label: "Ideal quantum simulation",
    color: "var(--color-ideal)",
    meaning: "Noiseless QAOA simulated on a classical computer",
  },
  noisy_quantum_simulation: {
    label: "Noisy quantum simulation",
    color: "var(--color-noisy)",
    meaning: "QAOA with a noise model, simulated on a classical computer",
  },
  real_quantum_hardware: {
    label: "Real quantum hardware",
    color: "var(--color-hardware)",
    meaning: "Executed on a quantum processor",
  },
};

export function SourceGlyph({ source, size = 12 }: { source: Source; size?: number }) {
  const fill = SOURCES[source].color;
  const shapes = {
    exact_classical: <rect x="1.5" y="1.5" width="9" height="9" fill={fill} />,
    classical_heuristic: <path d="M6 .5 11.5 6 6 11.5.5 6Z" fill={fill} />,
    ideal_quantum_simulation: <circle cx="6" cy="6" r="5" fill={fill} />,
    noisy_quantum_simulation: (
      <circle cx="6" cy="6" r="4" fill="none" stroke={fill} strokeWidth="2.5" strokeDasharray="4 2.28" />
    ),
    real_quantum_hardware: <path d="M6 .5 11.5 10.5H.5Z" fill={fill} />,
  };
  return (
    <svg viewBox="0 0 12 12" width={size} height={size} aria-hidden="true" className="shrink-0">
      {shapes[source]}
    </svg>
  );
}

export function SourceMark({ source }: { source: Source | null }) {
  if (!source) return <span className="text-muted">Pending</span>;
  const { label, meaning } = SOURCES[source];
  return (
    <span className="inline-flex items-center gap-2 whitespace-nowrap" title={meaning}>
      <SourceGlyph source={source} />
      {label}
    </span>
  );
}
