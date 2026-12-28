import type { z } from "zod";
import {
  ArticleListResponseSchema,
  EvalBenchmarkResponseSchema,
  EventClusterDetailResponseSchema,
  EventListResponseSchema,
  EvalCompareResponseSchema,
  PulseAnalyticsResponseSchema,
  SystemHealthResponseSchema,
  ThreadHistoryResponseSchema,
  type ArticleListResponse,
  type ChatStreamRequestPayload,
  type EvalBenchmarkResponse,
  type EvalCompareRequestPayload,
  type EvalCompareResponse,
  type EventClusterDetailResponse,
  type EventListResponse,
  type LangCode,
  type LangCoverage,
  type PulseAnalyticsResponse,
  type SentimentLabel,
  type SystemHealthResponse,
  type ThreadHistoryResponse,
  type TopicSlug,
} from "@/lib/schemas";

const DEFAULT_API_BASE_URL = "http://127.0.0.1:8000";

export const API_TIMEOUT_MS = {
  health: 15_000,
  feedRead: 20_000,
  threadHistory: 15_000,
  evalBenchmark: 12_000,
  evalCompare: 90_000,
} as const;

export function getApiBaseUrl(): string {
  const configured =
    typeof window === "undefined"
      ? process.env.API_INTERNAL_BASE_URL?.trim() ||
        process.env.NEXT_PUBLIC_API_BASE_URL?.trim()
      : process.env.NEXT_PUBLIC_API_BASE_URL?.trim();
  if (!configured) {
    return DEFAULT_API_BASE_URL;
  }
  return configured.replace(/\/+$/, "");
}

export class ApiAbortError extends Error {
  constructor(message = "Yêu cầu tới API đã được hủy chủ động.") {
    super(message);
    this.name = "ApiAbortError";
  }
}

export class ApiOfflineError extends Error {
  constructor(message = "Không thể kết nối tới máy chủ OmniNews API.") {
    super(message);
    this.name = "ApiOfflineError";
  }
}

export class ApiRateLimitError extends Error {
  constructor(message = "Hệ thống đang giới hạn tần suất truy vấn (429). Vui lòng thử lại sau ít giây.") {
    super(message);
    this.name = "ApiRateLimitError";
  }
}

export class ApiHttpError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiHttpError";
    this.status = status;
  }
}

export class ApiSchemaError extends Error {
  constructor(message = "Dữ liệu trả về từ API không đúng hợp đồng schema.") {
    super(message);
    this.name = "ApiSchemaError";
  }
}

export function extractApiErrorDetail(raw: unknown, fallback: string): string {
  if (typeof raw === "object" && raw !== null && "detail" in raw) {
    const detail = (raw as { detail: unknown }).detail;
    if (typeof detail === "string" && detail.trim()) {
      return detail.trim();
    }
    if (Array.isArray(detail) && detail.length > 0) {
      const parts: string[] = [];
      for (const item of detail) {
        if (typeof item === "object" && item !== null) {
          const rec = item as { loc?: unknown; msg?: unknown };
          const msg = typeof rec.msg === "string" ? rec.msg.trim() : "";
          const loc = Array.isArray(rec.loc)
            ? rec.loc
                .filter((seg) => seg !== "body" && seg !== "query")
                .map(String)
                .join(".")
            : "";
          if (msg) {
            parts.push(loc ? `${loc}: ${msg}` : msg);
          }
        } else if (typeof item === "string" && item.trim()) {
          parts.push(item.trim());
        }
      }
      if (parts.length > 0) {
        return parts.join("; ");
      }
    }
  }
  return fallback;
}

async function parseErrorDetail(response: Response): Promise<string> {
  const fallback = `Lỗi máy chủ (${response.status})`;
  try {
    const raw: unknown = await response.json();
    return extractApiErrorDetail(raw, fallback);
  } catch {
    return fallback;
  }
}

interface FetchJsonOptions extends RequestInit {
  timeoutMs?: number;
  next?: { revalidate?: number | false; tags?: string[] };
}

function readCacheOptions(revalidateSec: number): {
  cache?: RequestCache;
  next?: { revalidate: number; tags: string[] };
} {
  if (typeof window === "undefined") {
    return { next: { revalidate: revalidateSec, tags: ["news-feed"] } };
  }
  return { cache: "no-store" };
}

export async function fetchJsonWithSchema<
  TOutput,
  TDef extends z.ZodTypeDef = z.ZodTypeDef,
  TInput = unknown,
>(
  path: string,
  schema: z.ZodType<TOutput, TDef, TInput>,
  options: FetchJsonOptions = {}
): Promise<TOutput> {
  const { timeoutMs = 15_000, signal: outerSignal, ...init } = options;
  if (outerSignal?.aborted) {
    throw new ApiAbortError();
  }

  const controller = new AbortController();
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);

  const onOuterAbort = () => controller.abort();
  if (outerSignal) {
    outerSignal.addEventListener("abort", onOuterAbort, { once: true });
  }

  try {
    const url = `${getApiBaseUrl()}${path}`;
    const response = await fetch(url, {
      ...init,
      signal: controller.signal,
      headers: {
        Accept: "application/json",
        ...init.headers,
      },
    });

    if (response.status === 429) {
      const detail = await parseErrorDetail(response);
      throw new ApiRateLimitError(detail);
    }

    if (!response.ok) {
      const detail = await parseErrorDetail(response);
      throw new ApiHttpError(response.status, detail);
    }

    const payload: unknown = await response.json();
    const parsed = schema.safeParse(payload);
    if (!parsed.success) {
      throw new ApiSchemaError(
        `Schema mismatch on ${path}: ${parsed.error.issues[0]?.message ?? "invalid payload"}`
      );
    }
    return parsed.data;
  } catch (err: unknown) {
    if (
      err instanceof ApiHttpError ||
      err instanceof ApiRateLimitError ||
      err instanceof ApiSchemaError ||
      err instanceof ApiAbortError
    ) {
      throw err;
    }
    if (outerSignal?.aborted && !timedOut) {
      throw new ApiAbortError();
    }
    if (timedOut || (err instanceof DOMException && err.name === "AbortError")) {
      throw new ApiOfflineError(
        "Yêu cầu tới OmniNews API quá thời gian chờ phản hồi."
      );
    }
    throw new ApiOfflineError(
      err instanceof Error
        ? `Máy chủ API tạm thời không phản hồi: ${err.message}`
        : "Máy chủ API tạm thời không khả dụng."
    );
  } finally {
    clearTimeout(timer);
    outerSignal?.removeEventListener("abort", onOuterAbort);
  }
}

export async function getSystemHealth(
  signal?: AbortSignal
): Promise<SystemHealthResponse> {
  return fetchJsonWithSchema(
    "/api/v1/system/health",
    SystemHealthResponseSchema,
    {
      cache: "no-store",
      timeoutMs: API_TIMEOUT_MS.health,
      signal,
    }
  );
}

export interface PulseQueryParams {
  hours?: number;
  topic?: TopicSlug;
  entity?: string;
}

export async function getPulseAnalytics(
  params: PulseQueryParams = {},
  signal?: AbortSignal
): Promise<PulseAnalyticsResponse> {
  const qs = new URLSearchParams();
  if (params.hours !== undefined) {
    qs.set("hours", String(params.hours));
  }
  if (params.topic) {
    qs.set("topic", params.topic);
  }
  if (params.entity) {
    qs.set("entity", params.entity);
  }
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  return fetchJsonWithSchema(
    `/api/v1/analytics/pulse${suffix}`,
    PulseAnalyticsResponseSchema,
    {
      ...readCacheOptions(15),
      timeoutMs: API_TIMEOUT_MS.feedRead,
      signal,
    }
  );
}

export interface ArticlesQueryParams {
  page?: number;
  page_size?: number;
  hours?: number;
  lang?: LangCode;
  topic?: TopicSlug;
  sentiment?: SentimentLabel;
  entity?: string;
  q?: string;
}

export async function getArticlesList(
  params: ArticlesQueryParams = {},
  signal?: AbortSignal
): Promise<ArticleListResponse> {
  const qs = new URLSearchParams();
  if (params.page !== undefined) qs.set("page", String(params.page));
  if (params.page_size !== undefined)
    qs.set("page_size", String(params.page_size));
  if (params.hours !== undefined) qs.set("hours", String(params.hours));
  if (params.lang) qs.set("lang", params.lang);
  if (params.topic) qs.set("topic", params.topic);
  if (params.sentiment) qs.set("sentiment", params.sentiment);
  if (params.entity) qs.set("entity", params.entity);
  if (params.q) qs.set("q", params.q);

  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  return fetchJsonWithSchema(
    `/api/v1/articles${suffix}`,
    ArticleListResponseSchema,
    {
      ...readCacheOptions(15),
      timeoutMs: API_TIMEOUT_MS.feedRead,
      signal,
    }
  );
}

export interface EventsQueryParams {
  page?: number;
  page_size?: number;
  topic?: TopicSlug;
  lang_coverage?: LangCoverage | "all";
  sentiment?: SentimentLabel;
  entity?: string;
  hours?: number;
  q?: string;
}

export async function getEventsList(
  params: EventsQueryParams = {},
  signal?: AbortSignal
): Promise<EventListResponse> {
  const qs = new URLSearchParams();
  if (params.page !== undefined) qs.set("page", String(params.page));
  if (params.page_size !== undefined)
    qs.set("page_size", String(params.page_size));
  if (params.topic) qs.set("topic", params.topic);
  if (params.lang_coverage) qs.set("lang_coverage", params.lang_coverage);
  if (params.sentiment) qs.set("sentiment", params.sentiment);
  if (params.entity) qs.set("entity", params.entity);
  if (params.hours !== undefined) qs.set("hours", String(params.hours));
  if (params.q) qs.set("q", params.q);

  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  return fetchJsonWithSchema(
    `/api/v1/events${suffix}`,
    EventListResponseSchema,
    {
      ...readCacheOptions(15),
      timeoutMs: API_TIMEOUT_MS.feedRead,
      signal,
    }
  );
}

export async function getEventClusterDetail(
  clusterId: string,
  signal?: AbortSignal
): Promise<EventClusterDetailResponse> {
  return fetchJsonWithSchema(
    `/api/v1/events/${encodeURIComponent(clusterId)}`,
    EventClusterDetailResponseSchema,
    {
      ...readCacheOptions(15),
      timeoutMs: API_TIMEOUT_MS.feedRead,
      signal,
    }
  );
}

export async function getThreadHistory(
  threadId: string,
  signal?: AbortSignal
): Promise<ThreadHistoryResponse> {
  return fetchJsonWithSchema(
    `/api/v1/chat/threads/${encodeURIComponent(threadId)}`,
    ThreadHistoryResponseSchema,
    {
      cache: "no-store",
      timeoutMs: API_TIMEOUT_MS.threadHistory,
      signal,
    }
  );
}

export async function compareRagPipelines(
  payload: EvalCompareRequestPayload,
  signal?: AbortSignal
): Promise<EvalCompareResponse> {
  return fetchJsonWithSchema(
    "/api/v1/eval/compare",
    EvalCompareResponseSchema,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      cache: "no-store",
      timeoutMs: API_TIMEOUT_MS.evalCompare,
      signal,
    }
  );
}

export async function getEvalBenchmark(
  signal?: AbortSignal
): Promise<EvalBenchmarkResponse> {
  return fetchJsonWithSchema(
    "/api/v1/eval/benchmark",
    EvalBenchmarkResponseSchema,
    {
      cache: "no-store",
      timeoutMs: API_TIMEOUT_MS.evalBenchmark,
      signal,
    }
  );
}

export function buildChatStreamUrl(): string {
  return `${getApiBaseUrl()}/api/v1/chat/stream`;
}

export type ChatStreamPayload = ChatStreamRequestPayload;
