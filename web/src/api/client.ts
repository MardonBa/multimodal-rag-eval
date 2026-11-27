import { useQuery } from "@tanstack/react-query";
import type { components } from "./schema";

export type Schemas = components["schemas"];
export type Meta = Schemas["Meta"];
export type Experiment = Schemas["Experiment"];
export type RunSummary = Schemas["RunSummary"];
export type RunList = Schemas["RunList"];
export type RunDetail = Schemas["RunDetail"];
export type QueryScore = Schemas["QueryScore"];
export type QueryScoreList = Schemas["QueryScoreList"];
export type QueryResults = Schemas["QueryResults"];
export type ResultChunk = Schemas["ResultChunk"];
export type GoldItem = Schemas["GoldItem"];
export type Locator = Schemas["Locator"];
export type MetricValue = Schemas["MetricValue"];

export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
  ) {
    super(message);
  }
}

async function get<T>(path: string, params?: Record<string, string | number | undefined>): Promise<T> {
  const qs = new URLSearchParams();
  for (const [k, v] of Object.entries(params ?? {})) if (v !== undefined && v !== "") qs.set(k, String(v));
  const url = qs.size ? `${path}?${qs}` : path;
  const res = await fetch(url);
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new ApiError(res.status, body?.error?.code ?? "http_error", body?.error?.message ?? res.statusText);
  }
  return (await res.json()) as T;
}

export const blobUrl = (digest: string, width?: number) => `/api/blobs/${digest}${width ? `?w=${width}` : ""}`;

export const useMeta = () => useQuery({ queryKey: ["meta"], queryFn: () => get<Meta>("/api/meta"), staleTime: Infinity });

export const useExperiments = () =>
  useQuery({ queryKey: ["experiments"], queryFn: () => get<Experiment[]>("/api/experiments") });

export const useRuns = (filters: { experiment?: string; dataset?: string }) =>
  useQuery({
    queryKey: ["runs", filters],
    queryFn: () => get<RunList>("/api/runs", { ...filters, limit: 1000 }),
  });

export const useRun = (id: number) =>
  useQuery({ queryKey: ["run", id], queryFn: () => get<RunDetail>(`/api/runs/${id}`) });

export const useRunQueries = (id: number) =>
  useQuery({
    queryKey: ["run-queries", id],
    queryFn: () => get<QueryScoreList>(`/api/runs/${id}/queries`, { limit: 2000 }),
  });

export const useQueryResults = (runId: number, queryId: number) =>
  useQuery({
    queryKey: ["query-results", runId, queryId],
    queryFn: () => get<QueryResults>(`/api/runs/${runId}/queries/${queryId}`),
  });
