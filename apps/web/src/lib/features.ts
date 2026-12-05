/**
 * Controls whether the technical Evaluation Arena & Benchmarks (/system) are exposed.
 * Deployed/production builds exclude the evaluation UI by default unless explicitly enabled
 * via NEXT_PUBLIC_ENABLE_EVAL_SYSTEM="true" (for local testing or CI E2E verification).
 */
export function isEvaluationSystemEnabled(): boolean {
  const raw = process.env.NEXT_PUBLIC_ENABLE_EVAL_SYSTEM?.trim().toLowerCase();
  if (raw === "false" || raw === "0" || raw === "no") {
    return false;
  }
  if (raw === "true" || raw === "1" || raw === "yes") {
    return true;
  }
  return process.env.NODE_ENV !== "production";
}
