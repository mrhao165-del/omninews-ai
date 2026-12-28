import {
  ApiHttpError,
  ApiOfflineError,
  ApiRateLimitError,
  buildChatStreamUrl,
  extractApiErrorDetail,
  type ChatStreamPayload,
} from "@/lib/api-client";
import { ChatSSEEventSchema, type ChatSSEEvent } from "@/lib/schemas";

export interface StreamChatOptions {
  payload: ChatStreamPayload;
  signal?: AbortSignal;
  connectTimeoutMs?: number;
  idleTimeoutMs?: number;
  onEvent: (event: ChatSSEEvent) => void;
}

export interface StreamChatSummary {
  receivedDone: boolean;
  receivedErrorEvent: boolean;
  aborted: boolean;
  interrupted: boolean;
}

function parseSseFrame(rawFrame: string): ChatSSEEvent | null {
  const lines = rawFrame.split("\n");
  const dataLines: string[] = [];

  for (const line of lines) {
    if (!line || line.startsWith(":")) {
      // Ignore empty lines and SSE keepalive ping comments
      continue;
    }
    if (line.startsWith("data:")) {
      const value = line.slice(5);
      dataLines.push(value.startsWith(" ") ? value.slice(1) : value);
    }
  }

  if (dataLines.length === 0) {
    return null;
  }

  const joined = dataLines.join("\n").trim();
  if (!joined || joined === "[DONE]") {
    return null;
  }

  try {
    const jsonValue: unknown = JSON.parse(joined);
    const parsed = ChatSSEEventSchema.safeParse(jsonValue);
    return parsed.success ? parsed.data : null;
  } catch {
    return null;
  }
}

export const DEFAULT_SSE_CONNECT_TIMEOUT_MS = 30_000;
export const DEFAULT_SSE_IDLE_TIMEOUT_MS = 45_000;

export async function consumeChatSseStream({
  payload,
  signal: outerSignal,
  connectTimeoutMs = DEFAULT_SSE_CONNECT_TIMEOUT_MS,
  idleTimeoutMs = DEFAULT_SSE_IDLE_TIMEOUT_MS,
  onEvent,
}: StreamChatOptions): Promise<StreamChatSummary> {
  if (outerSignal?.aborted) {
    return {
      receivedDone: false,
      receivedErrorEvent: false,
      aborted: true,
      interrupted: false,
    };
  }

  const controller = new AbortController();
  let connectTimedOut = false;
  let idleTimedOut = false;

  const onOuterAbort = () => controller.abort();
  if (outerSignal) {
    outerSignal.addEventListener("abort", onOuterAbort, { once: true });
  }

  const connectTimer = setTimeout(() => {
    connectTimedOut = true;
    controller.abort();
  }, connectTimeoutMs);

  let response: Response;
  try {
    response = await fetch(buildChatStreamUrl(), {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream",
      },
      body: JSON.stringify(payload),
      cache: "no-store",
      signal: controller.signal,
    });
  } catch (err: unknown) {
    clearTimeout(connectTimer);
    outerSignal?.removeEventListener("abort", onOuterAbort);

    if (outerSignal?.aborted && !connectTimedOut) {
      return {
        receivedDone: false,
        receivedErrorEvent: false,
        aborted: true,
        interrupted: false,
      };
    }
    if (connectTimedOut) {
      throw new ApiOfflineError(
        "Kết nối tới luồng Agent SSE quá thời gian chờ phản hồi."
      );
    }
    if (err instanceof DOMException && err.name === "AbortError") {
      return {
        receivedDone: false,
        receivedErrorEvent: false,
        aborted: true,
        interrupted: false,
      };
    }
    throw new ApiOfflineError(
      err instanceof Error
        ? `Không thể kết nối luồng Agent SSE: ${err.message}`
        : "Không thể kết nối luồng Agent SSE."
    );
  }

  clearTimeout(connectTimer);

  if (response.status === 429) {
    outerSignal?.removeEventListener("abort", onOuterAbort);
    const defaultMsg =
      "Vượt giới hạn tần suất truy vấn (15 lượt/phút). Vui lòng đợi giây lát.";
    let detail = defaultMsg;
    try {
      const raw: unknown = await response.json();
      detail = extractApiErrorDetail(raw, defaultMsg);
    } catch {
      // Keep default Vietnamese message
    }
    throw new ApiRateLimitError(detail);
  }

  if (!response.ok) {
    outerSignal?.removeEventListener("abort", onOuterAbort);
    const fallback = `Lỗi máy chủ SSE (${response.status})`;
    let detail = fallback;
    try {
      const raw: unknown = await response.json();
      detail = extractApiErrorDetail(raw, fallback);
    } catch {
      // Keep fallback message
    }
    throw new ApiHttpError(response.status, detail);
  }

  if (!response.body) {
    outerSignal?.removeEventListener("abort", onOuterAbort);
    throw new ApiOfflineError("Máy chủ không trả về luồng dữ liệu SSE hợp lệ.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let receivedDone = false;
  let receivedErrorEvent = false;

  const readChunkWithTimeoutAndAbort = async (): Promise<
    ReadableStreamReadResult<Uint8Array>
  > => {
    let timerId: ReturnType<typeof setTimeout> | null = null;
    let onAbortHandler: (() => void) | null = null;

    const timeoutOrAbortPromise = new Promise<never>((_, reject) => {
      timerId = setTimeout(() => {
        idleTimedOut = true;
        reject(
          new ApiOfflineError(
            "Luồng phản hồi SSE bị ngắt quãng quá thời gian chờ."
          )
        );
        controller.abort();
        void reader.cancel().catch(() => {});
      }, idleTimeoutMs);

      onAbortHandler = () => {
        reject(new DOMException("Aborted", "AbortError"));
        void reader.cancel().catch(() => {});
      };

      if (outerSignal?.aborted) {
        onAbortHandler();
      } else if (outerSignal) {
        outerSignal.addEventListener("abort", onAbortHandler, { once: true });
      }
    });

    try {
      return await Promise.race([reader.read(), timeoutOrAbortPromise]);
    } finally {
      if (timerId !== null) {
        clearTimeout(timerId);
      }
      if (outerSignal && onAbortHandler) {
        outerSignal.removeEventListener("abort", onAbortHandler);
      }
    }
  };

  const dispatchFrame = (frame: string) => {
    const evt = parseSseFrame(frame);
    if (!evt) return;
    if (evt.type === "done") receivedDone = true;
    if (evt.type === "error") receivedErrorEvent = true;
    onEvent(evt);
  };

  try {
    while (true) {
      const { value, done } = await readChunkWithTimeoutAndAbort();

      if (done) {
        buffer += decoder.decode();
        break;
      }

      buffer += decoder.decode(value, { stream: true });
      // Normalize CRLF -> LF so \r\n\r\n and \n\n frames split uniformly
      const normalized = buffer.replace(/\r\n/g, "\n");
      const frames = normalized.split("\n\n");
      buffer = frames.pop() ?? "";

      for (const frame of frames) {
        dispatchFrame(frame);
      }
    }

    const trailing = buffer.replace(/\r\n/g, "\n").trim();
    if (trailing) {
      dispatchFrame(trailing);
    }

    const interrupted = !receivedDone && !receivedErrorEvent;
    return {
      receivedDone,
      receivedErrorEvent,
      aborted: false,
      interrupted,
    };
  } catch (err: unknown) {
    if (idleTimedOut || err instanceof ApiOfflineError) {
      throw err instanceof ApiOfflineError
        ? err
        : new ApiOfflineError(
            "Luồng phản hồi SSE bị ngắt quãng quá thời gian chờ."
          );
    }
    if (
      outerSignal?.aborted ||
      (err instanceof DOMException && err.name === "AbortError")
    ) {
      return {
        receivedDone,
        receivedErrorEvent,
        aborted: true,
        interrupted: false,
      };
    }
    throw err;
  } finally {
    outerSignal?.removeEventListener("abort", onOuterAbort);
    try {
      reader.releaseLock();
    } catch {
      // Lock may already be released
    }
  }
}
