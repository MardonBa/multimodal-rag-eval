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

// ---------------------------------------------------------------- annotation

export type DatasetSummary = Schemas["DatasetSummary"];
export type QuerySetSummary = Schemas["QuerySetSummary"];
export type QuerySetDetail = Schemas["QuerySetDetail"];
export type AnnotatedQuery = Schemas["AnnotatedQuery"];
export type EvidenceIn = Schemas["EvidenceIn"];
export type EvidenceOut = Schemas["EvidenceOut"];
export type PageHit = Schemas["PageHit"];
export type PageDetail = Schemas["PageDetail"];
export type ExportResult = Schemas["ExportResult"];

export async function send<T>(method: "POST" | "PUT" | "PATCH" | "DELETE", path: string, body?: unknown): Promise<T> {
  const res = await fetch(path, {
    method,
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const json = await res.json().catch(() => null);
  if (!res.ok) throw new ApiError(res.status, json?.error?.code ?? "http_error", json?.error?.message ?? res.statusText);
  return json as T;
}

export const useDatasets = () => useQuery({ queryKey: ["datasets"], queryFn: () => get<DatasetSummary[]>("/api/datasets") });

export const useQuerySet = (id: number) =>
  useQuery({ queryKey: ["query-set", id], queryFn: () => get<QuerySetDetail>(`/api/annotation/query-sets/${id}`) });

export const usePageSearch = (dataset: string | undefined, q: string) =>
  useQuery({
    queryKey: ["page-search", dataset, q],
    queryFn: () => get<PageHit[]>(`/api/datasets/${dataset}/pages/search`, { q, limit: 24 }),
    enabled: !!dataset && q.trim().length > 0,
  });

// ---------------------------------------------------------------- playground

export type PlaygroundPipeline = Schemas["PlaygroundPipeline"];
export type PlaygroundQueryIn = Schemas["PlaygroundQueryIn"];
export type PlaygroundQueryOption = Schemas["PlaygroundQueryOption"];
export type PlaygroundResults = Schemas["PlaygroundResults"];
export type PlaygroundChunk = Schemas["PlaygroundChunk"];

export const usePlaygroundPipelines = () =>
  useQuery({
    queryKey: ["playground-pipelines"],
    queryFn: () => get<PlaygroundPipeline[]>("/api/playground/pipelines"),
    staleTime: 0,
  });

export const usePlaygroundQueries = (dataset: string | undefined, q: string) =>
  useQuery({
    queryKey: ["playground-queries", dataset, q],
    queryFn: () => get<PlaygroundQueryOption[]>("/api/playground/queries", { dataset, q, limit: 50 }),
    enabled: !!dataset,
  });

export const runPlaygroundQuery = (body: PlaygroundQueryIn) =>
  send<PlaygroundResults>("POST", "/api/playground/query", body);

export const usePage = (dataset: string | undefined, document: string | undefined, pageNo: number | undefined) =>
  useQuery({
    queryKey: ["page", dataset, document, pageNo],
    queryFn: () => get<PageDetail>(`/api/datasets/${dataset}/pages/${encodeURIComponent(document!)}/${pageNo}`),
    enabled: !!dataset && !!document && !!pageNo,
    retry: false,
  });
