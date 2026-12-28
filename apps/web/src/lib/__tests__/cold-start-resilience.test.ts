import { describe, expect, it } from "vitest";
import { API_TIMEOUT_MS } from "@/lib/api-client";
import {
  DEFAULT_SSE_CONNECT_TIMEOUT_MS,
  DEFAULT_SSE_IDLE_TIMEOUT_MS,
} from "@/lib/sse-stream";

describe("Frontend cold-start timeout budgets (B-07)", () => {
  it("keeps read and health timeouts above typical serverless cold-start boot latency", () => {
    expect(API_TIMEOUT_MS.health).toBeGreaterThanOrEqual(15_000);
    expect(API_TIMEOUT_MS.feedRead).toBeGreaterThanOrEqual(20_000);
    expect(API_TIMEOUT_MS.threadHistory).toBeGreaterThanOrEqual(15_000);
  });

  it("keeps SSE connect timeout sufficient for serverless wake-up and lazy ONNX init", () => {
    expect(DEFAULT_SSE_CONNECT_TIMEOUT_MS).toBeGreaterThanOrEqual(30_000);
    expect(DEFAULT_SSE_IDLE_TIMEOUT_MS).toBeGreaterThanOrEqual(45_000);
  });
});
