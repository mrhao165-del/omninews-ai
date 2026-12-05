import { z } from "zod";

const STORAGE_KEY = "omninews_copilot_threads_v1";
const MAX_STORED_THREADS = 25;

export const SavedThreadSummarySchema = z.object({
  thread_id: z.string().min(1),
  title: z.string().min(1),
  updated_at: z.string(),
  cluster_id: z.string().nullable().default(null),
});
export type SavedThreadSummary = z.infer<typeof SavedThreadSummarySchema>;

const SavedThreadsListSchema = z.array(SavedThreadSummarySchema);

export function loadSavedThreads(): SavedThreadSummary[] {
  if (typeof window === "undefined") return [];
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsedJson: unknown = JSON.parse(raw);
    const parsed = SavedThreadsListSchema.safeParse(parsedJson);
    if (!parsed.success) return [];
    return parsed.data.slice(0, MAX_STORED_THREADS);
  } catch {
    return [];
  }
}

export function upsertSavedThread(entry: SavedThreadSummary): SavedThreadSummary[] {
  const current = loadSavedThreads().filter(
    (item) => item.thread_id !== entry.thread_id
  );
  const next = [entry, ...current].slice(0, MAX_STORED_THREADS);
  if (typeof window !== "undefined") {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    } catch {
      // Ignore quota exceeded errors gracefully
    }
  }
  return next;
}

export function removeSavedThread(threadId: string): SavedThreadSummary[] {
  const next = loadSavedThreads().filter((item) => item.thread_id !== threadId);
  if (typeof window !== "undefined") {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    } catch {
      // Ignore storage access errors
    }
  }
  return next;
}
