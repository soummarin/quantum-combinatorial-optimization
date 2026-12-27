import { useState } from "react";
import type { RunDetail, RunSummary, Source } from "../lib/api";
import { ALGORITHMS, PROBLEMS, compact, ratio, seconds, words } from "../lib/format";
import { useApi } from "../lib/hooks";
import { RunReport } from "../components/RunReport";
import { SOURCES, SourceMark } from "../components/SourceMark";
import { Await, PageHeader, Select } from "../components/ui";

const PAGE = 25;

export function Runs() {
  const [filters, setFilters] = useState({ origin: "", problem: "", algorithm: "", source: "" });
  const [offset, setOffset] = useState(0);
  const query = new URLSearchParams(Object.entries(filters).filter(([, v]) => v));
  const page = useApi<{ total: number; items: RunSummary[] }>(`/runs?${query}${query.size ? "&" : ""}limit=${PAGE}&offset=${offset}`);
  const set = (key: keyof typeof filters) => (value: string) => {
    setFilters({ ...filters, [key]: value });
    setOffset(0);
  };
  const any = (entries: [string, string][]): [string, string][] => [["", "Any"], ...entries];
  return (
    <>
      <PageHeader title="Runs">Every run in the database: recorded benchmarks and your own from the lab.</PageHeader>
      <div className="mb-6 grid grid-cols-2 items-end gap-4 lg:grid-cols-5">
        <Select label="Origin" value={filters.origin} onChange={set("origin")} options={any([["benchmark", "Benchmark"], ["lab", "Lab"]])} />
        <Select label="Problem" value={filters.problem} onChange={set("problem")} options={any(Object.entries(PROBLEMS))} />
        <Select label="Method" value={filters.algorithm} onChange={set("algorithm")} options={any(Object.entries(ALGORITHMS))} />
        <Select label="Source" value={filters.source} onChange={set("source")}
          options={any((Object.keys(SOURCES) as Source[]).map((s) => [s, SOURCES[s].label]))} />
        <div className="flex gap-4 pb-2">
          <a className="link" href={`/api/runs/export?${query}${query.size ? "&" : ""}format=csv`}>Export CSV</a>
          <a className="link" href={`/api/runs/export?${query}${query.size ? "&" : ""}format=json`}>Export JSON</a>
        </div>
      </div>
      <Await of={page}>
        {({ total, items }) =>
          total === 0 ? (
            <p>No runs match these filters. Set one of them back to Any.</p>
          ) : (
            <>
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="border-b border-ink text-left">
                      {["Method", "Problem", "Size", "Source", "Objective", "Ratio", "Runtime", "Experiment"].map((h) => (
                        <th key={h} scope="col" className="py-2 pr-4 font-semibold">{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {items.map((r) => (
                      <tr key={r.id} className="border-b border-rule hover:bg-wash">
                        <td className="py-1.5 pr-4"><a className="link" href={`#/runs/${r.id}`}>{ALGORITHMS[r.algorithm]}</a></td>
                        <td className="py-1.5 pr-4">{PROBLEMS[r.problem]}</td>
                        <td className="py-1.5 pr-4">{r.size}</td>
                        <td className="py-1.5 pr-4">{r.state === "succeeded" ? <SourceMark source={r.source} /> : words(r.state)}</td>
                        <td className="py-1.5 pr-4">{r.feasible === false ? "Infeasible" : compact(r.objective)}</td>
                        <td className="py-1.5 pr-4">{ratio(r.approximation_ratio)}</td>
                        <td className="py-1.5 pr-4">{seconds(r.runtime_s)}</td>
                        <td className="py-1.5 pr-4">{r.experiment ? words(r.experiment) : "Lab"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <nav className="mt-5 flex items-center gap-4" aria-label="Pages">
                <button type="button" className="button-quiet" disabled={offset === 0} onClick={() => setOffset(offset - PAGE)}>Previous</button>
                <span>{offset + 1} to {Math.min(offset + PAGE, total)} of {total.toLocaleString("en")}</span>
                <button type="button" className="button-quiet" disabled={offset + PAGE >= total} onClick={() => setOffset(offset + PAGE)}>Next</button>
              </nav>
            </>
          )
        }
      </Await>
    </>
  );
}

export function RunPage({ id }: { id: string }) {
  const run = useApi<RunDetail>(`/runs/${id}`);
  return (
    <>
      <p className="mb-6"><a className="link" href="#/runs">Back to runs</a></p>
      <PageHeader title="Run details" />
      <Await of={run}>
        {(data) => (
          <>
            <RunReport run={data} />
            <details className="mt-10">
              <summary className="cursor-pointer font-medium">Full configuration</summary>
              <pre className="mt-3 overflow-x-auto bg-wash p-4 text-sm">
                {JSON.stringify({ instance: data.instance_id, seed: data.seed, experiment: data.experiment, ...data.parameters }, null, 2)}
              </pre>
            </details>
          </>
        )}
      </Await>
    </>
  );
}
