import { useEffect, useState } from "react";
import { request } from "./api";

export interface Loaded<T> {
  data: T | null;
  error: string | null;
}

/** Fetch a path, ignoring answers that arrive after the path changed. */
export function useApi<T>(path: string | null): Loaded<T> {
  const [state, setState] = useState<Loaded<T> & { path: string | null }>({
    data: null,
    error: null,
    path: null,
  });
  useEffect(() => {
    if (path === null) return;
    let current = true;
    request<T>(path).then(
      (data) => current && setState({ data, error: null, path }),
      (error: Error) => current && setState({ data: null, error: error.message, path }),
    );
    return () => {
      current = false;
    };
  }, [path]);
  return state.path === path ? state : { data: null, error: null };
}

/** The part of the URL after "#/", e.g. ["runs", "abc"]. */
export function useRoute(): string[] {
  const read = () => window.location.hash.replace(/^#\/?/, "").split("/").filter(Boolean);
  const [route, setRoute] = useState(read);
  useEffect(() => {
    const update = () => {
      setRoute(read());
      window.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, []);
  return route;
}
