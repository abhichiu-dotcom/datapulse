import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import type * as T from "./types";

export class ApiError extends Error {
  constructor(message: string, public status: number, public code: string) { super(message); }
}

export async function api<R>(path: string, init: { method?: string; json?: unknown; form?: FormData } = {}): Promise<R> {
  let res: Response;
  try {
    res = await fetch(`/api${path}`, {
      method: init.method ?? (init.json !== undefined || init.form ? "POST" : "GET"),
      credentials: "same-origin",
      headers: init.json !== undefined ? { "Content-Type": "application/json" } : undefined,
      body: init.form ?? (init.json !== undefined ? JSON.stringify(init.json) : undefined),
    });
  } catch {
    throw new ApiError("Can't reach the server. Check that it's running, then try again.", 0, "network");
  }
  if (res.status === 204) return undefined as R;
  const body = await res.json().catch(() => null);
  if (!res.ok) throw new ApiError(body?.error?.message ?? "Something went wrong. Try again.", res.status, body?.error?.code ?? "unknown");
  return body as R;
}

export const useSession = () => useQuery({ queryKey: ["session"], queryFn: () => api<T.Session>("/session", { method: "POST" }), staleTime: Infinity });
export const useOverview = () => useQuery({ queryKey: ["overview"], queryFn: () => api<T.Overview>("/overview"), refetchInterval: (q) => q.state.data?.experiments.some(active) ? 1500 : false });
export const useDatasets = () => useQuery({ queryKey: ["datasets"], queryFn: () => api<T.DatasetBrief[]>("/datasets") });
export const useDemos = () => useQuery({ queryKey: ["demos"], queryFn: () => api<T.Demo[]>("/datasets/demos"), staleTime: Infinity });
export const useDataset = (id?: string) => useQuery({ queryKey: ["dataset", id], queryFn: () => api<T.Dataset>(`/datasets/${id}`), enabled: !!id });
export const useModels = () => useQuery({ queryKey: ["models"], queryFn: () => api<T.ModelSpec[]>("/ml/models"), staleTime: Infinity });

/** Analysis results depend only on the data version, so they can be cached for good. */
export const useAnalysis = <R,>(d: T.Dataset | undefined, path: string, enabled = true) =>
  useQuery({ queryKey: ["analysis", d?.id, d?.version, path], queryFn: () => api<R>(`/datasets/${d!.id}/${path}`), enabled: !!d && enabled, staleTime: Infinity });

export const active = (e: Pick<T.ExperimentBrief, "status">) => e.status === "queued" || e.status === "running";
export const useExperiments = (datasetId?: string) => useQuery({
  queryKey: ["experiments", datasetId ?? "all"], queryFn: () => api<T.ExperimentBrief[]>(`/experiments${datasetId ? `?dataset_id=${datasetId}` : ""}`),
  refetchInterval: (q) => q.state.data?.some(active) ? 1500 : false,
});
export const useExperiment = (id: string) => useQuery({
  queryKey: ["experiment", id], queryFn: () => api<T.Experiment>(`/experiments/${id}`), refetchInterval: (q) => q.state.data && active(q.state.data) ? 700 : false,
});

export function useRefreshWork() {
  const qc = useQueryClient();
  return () => Promise.all(["overview", "datasets", "experiments"].map((k) => qc.invalidateQueries({ queryKey: [k] })));
}

export function useImport(onDone: (d: T.Dataset) => void) {
  const qc = useQueryClient();
  const refresh = useRefreshWork();
  return useMutation({
    mutationFn: (src: File | T.Demo["key"]) => {
      if (typeof src === "string") return api<T.Dataset>("/datasets/demo", { json: { key: src } });
      const form = new FormData();
      form.append("file", src);
      return api<T.Dataset>("/datasets", { form });
    },
    onSuccess: (d) => { qc.setQueryData(["dataset", d.id], d); void refresh(); onDone(d); },
  });
}

export function useOperations(id: string) {
  const qc = useQueryClient();
  const refresh = useRefreshWork();
  return useMutation({
    mutationFn: (a: { operations: T.Operation[] } | { version: number }) =>
      "version" in a ? api<T.Dataset>(`/datasets/${id}/version`, { json: a }) : api<T.Dataset>(`/datasets/${id}/operations`, { json: a }),
    onSuccess: (d) => { qc.setQueryData(["dataset", id], d); void refresh(); },
  });
}

export function useTrain(onStart: (e: T.ExperimentBrief) => void) {
  const refresh = useRefreshWork();
  return useMutation({
    mutationFn: (json: Record<string, unknown>) => api<T.ExperimentBrief>("/experiments", { json }),
    onSuccess: (e) => { void refresh(); onStart(e); },
  });
}
