import { afterEach, describe, expect, it, vi } from "vitest";
import { isEvaluationSystemEnabled } from "@/lib/features";

describe("isEvaluationSystemEnabled", () => {
  afterEach(() => {
    vi.unstubAllEnvs();
  });

  it("disables evaluation system by default in production", () => {
    vi.stubEnv("NODE_ENV", "production");
    vi.stubEnv("NEXT_PUBLIC_ENABLE_EVAL_SYSTEM", "");
    expect(isEvaluationSystemEnabled()).toBe(false);
  });

  it("respects explicit NEXT_PUBLIC_ENABLE_EVAL_SYSTEM overrides", () => {
    vi.stubEnv("NODE_ENV", "production");
    vi.stubEnv("NEXT_PUBLIC_ENABLE_EVAL_SYSTEM", "true");
    expect(isEvaluationSystemEnabled()).toBe(true);

    vi.stubEnv("NODE_ENV", "development");
    vi.stubEnv("NEXT_PUBLIC_ENABLE_EVAL_SYSTEM", "false");
    expect(isEvaluationSystemEnabled()).toBe(false);
  });

  it("keeps evaluation system available in development when unset", () => {
    vi.stubEnv("NODE_ENV", "development");
    vi.stubEnv("NEXT_PUBLIC_ENABLE_EVAL_SYSTEM", "");
    expect(isEvaluationSystemEnabled()).toBe(true);
  });
});
