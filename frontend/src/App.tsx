import { useRoute } from "./lib/hooks";
import { Adaptive, Compare, Noise, Qaoa, Scaling } from "./pages/Analyses";
import { Lab } from "./pages/Lab";
import { Overview } from "./pages/Overview";
import { RunPage, Runs } from "./pages/Runs";

const PAGES = [
  { path: "", label: "Overview", element: <Overview /> },
  { path: "lab", label: "Lab", element: <Lab /> },
  { path: "runs", label: "Runs", element: <Runs /> },
  { path: "compare", label: "Quantum vs classical", element: <Compare /> },
  { path: "qaoa", label: "QAOA parameters", element: <Qaoa /> },
  { path: "noise", label: "Noise", element: <Noise /> },
  { path: "scaling", label: "Scaling", element: <Scaling /> },
  { path: "adaptive", label: "Adaptive strategy", element: <Adaptive /> },
];

export function App() {
  const [path = "", id] = useRoute();
  const page = PAGES.find((p) => p.path === path);
  return (
    <div className="md:grid md:min-h-screen md:grid-cols-[13rem_1fr]">
      <nav className="bg-ink text-white md:py-8" aria-label="Main">
        <a href="#/" className="hidden px-6 text-2xl font-bold tracking-tight md:block">QOpti</a>
        <ul className="flex overflow-x-auto md:mt-8 md:block">
          {PAGES.map((p) => (
            <li key={p.path}>
              <a
                href={`#/${p.path}`}
                aria-current={p.path === path ? "page" : undefined}
                className="block whitespace-nowrap px-4 py-3 text-[#c5d3e8] hover:text-white focus-visible:outline-white focus-visible:-outline-offset-2 aria-[current=page]:bg-white aria-[current=page]:font-semibold aria-[current=page]:text-ink md:px-6 md:py-2"
              >
                {p.label}
              </a>
            </li>
          ))}
        </ul>
      </nav>
      <main className="min-w-0 px-5 py-10 md:px-12">
        <div className="max-w-5xl">
          {path === "runs" && id ? (
            <RunPage id={id} />
          ) : (
            (page?.element ?? <p>There is no such page. <a className="link" href="#/">Go to the overview.</a></p>)
          )}
        </div>
      </main>
    </div>
  );
}
