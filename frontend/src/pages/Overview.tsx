import type { Analysis, Experiment, Source } from "../lib/api";
import { ratio, words } from "../lib/format";
import { useApi } from "../lib/hooks";
import { Ladder } from "../components/charts";
import { SOURCES, SourceGlyph, SourceMark } from "../components/SourceMark";
import { Await, Figure } from "../components/ui";

export function Overview() {
  const comparative = useApi<Analysis>("/analysis/comparative");
  const experiments = useApi<Experiment[]>("/experiments");
  return (
    <>
      <header className="mb-10 max-w-3xl">
        <h1>When can QAOA match established classical optimization?</h1>
        <p className="mt-3 text-muted">
          Each mark is the average quality of a single draw on the same 12-vertex Max-Cut graphs. One means
          optimal. Its shape says how the result was produced; no result here comes from quantum hardware.
        </p>
      </header>
      <Await of={comparative}>
        {(data) => {
          const rows = data.summary!.filter((r) => r.size === 12);
          const rungs = rows
            .map((r) => ({
              label: String(r.method),
              source: r.source as Source,
              value: Number(r.single_draw_ratio),
              low: Number(r.ci_low),
              high: Number(r.ci_high),
            }))
            .sort((a, b) => b.value - a.value);
          return (
            <Figure
              title="Quality of one draw"
              note={`Mean cut divided by the proven optimum over ${rows[0]?.instances} graphs, with 95% intervals. One draw is one circuit sample, one hyperplane rounding, one random cut, or one full run of the other methods.`}
              rows={rows}
              columns={[
                { key: "method", label: "Method" },
                { key: "source", label: "Source", format: (v) => <SourceMark source={v as Source} /> },
                { key: "single_draw_ratio", label: "One draw", format: (v) => ratio(v as number) },
                { key: "best_ratio", label: "Best of all draws", format: (v) => ratio(v as number) },
                { key: "optimal_share", label: "Runs reaching the optimum", format: (v) => `${(100 * Number(v)).toFixed(0)}%` },
              ]}
            >
              <Ladder rungs={rungs} min={0.5} max={1} />
            </Figure>
          );
        }}
      </Await>
      <section className="mb-14">
        <h2>How to read the marks</h2>
        <ul className="mt-3 grid gap-x-10 gap-y-2 sm:grid-cols-2">
          {(Object.keys(SOURCES) as Source[]).map((s) => (
            <li key={s} className="flex items-start gap-3">
              <span className="mt-1.5"><SourceGlyph source={s} /></span>
              <span>
                <span className="font-medium">{SOURCES[s].label}</span>
                <span className="block text-sm text-muted">{SOURCES[s].meaning}</span>
              </span>
            </li>
          ))}
        </ul>
      </section>
      <section>
        <h2>Recorded experiments</h2>
        <Await of={experiments}>
          {(list) =>
            list.length === 0 ? (
              <p className="mt-3">Nothing is recorded yet. Run <code>qopti run configs/*.yaml</code>, then restart the API.</p>
            ) : (
              <ul className="mt-3">
                {list.map((e) => (
                  <li key={e.name} className="border-t border-rule py-4">
                    <details>
                      <summary className="cursor-pointer">
                        <span className="font-semibold">{words(e.name)}</span>
                        <span className="ml-3 text-muted">
                          {e.rows.toLocaleString("en")} rows from {e.manifest.instances} instances
                        </span>
                      </summary>
                      <div className="mt-3 max-w-prose space-y-3">
                        <p>{e.manifest.config.objective}</p>
                        <h3>Limitations</h3>
                        <ul className="list-disc pl-5">
                          {e.manifest.config.limitations.map((l) => <li key={l}>{l}</li>)}
                        </ul>
                        <p className="text-sm text-muted">
                          Recorded {e.manifest.started_utc.slice(0, 10)} with Qiskit {e.manifest.environment.packages.qiskit},
                          source hash {e.manifest.environment.source_hash}
                        </p>
                        <p className="flex gap-5">
                          <a className="link" href={`/api/experiments/${e.name}/export?format=csv`}>Download CSV</a>
                          <a className="link" href={`/api/experiments/${e.name}/export?format=json`}>Download JSON</a>
                        </p>
                      </div>
                    </details>
                  </li>
                ))}
              </ul>
            )
          }
        </Await>
      </section>
    </>
  );
}
