import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ApiHttpError,
  ApiOfflineError,
  ApiRateLimitError,
} from "@/lib/api-client";
import { consumeChatSseStream } from "@/lib/sse-stream";
import type { ChatSSEEvent } from "@/lib/schemas";

describe("sse-stream", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("decodes chunked multi-byte Vietnamese UTF-8 frames, CRLF delimiters, and all 6 SSE event types", async () => {
    const encoder = new TextEncoder();
    const frame1 =
      ': ping\r\n\r\ndata: {"type":"agent_step","node":"IntentAndBilingualQuery","status":"completed","duration_ms":12.4,"detail":{"fast_path":true,"query_vi":"AI Việt Nam"}}\r\n\r\n';
    const frame2 =
      'data: {"type":"sources_selected","sources":[{"citation_id":1,"article_id":"a1","cluster_id":null,"chunk_index":0,"lang":"en","source_slug":"reuters","source_name":"Reuters","title":"Chip AI","url":"https://reuters.com/1","published_at":"2026-12-01T09:00:00Z","topic":"tech_ai","sentiment_label":"positive","rerank_score":0.95,"rrf_score":0.03,"excerpt":"Chips surging"}]}\n\n';
    const frame3 = 'data: {"type":"token_delta","delta":"Việt Nam đang "}\n\n';
    const frame4 =
      'data: {"type":"verification_report","report":{"verification_passed":true,"vietnamese_compliance_ok":true,"vietnamese_diacritic_ratio":0.42,"valid_citations":[1],"invalid_citations_removed":[],"valid_citation_rate":1.0,"unauthorized_links_removed":0,"prompt_leak_detected":false,"warnings":[],"sanitized_answer_vi":"Việt Nam đang tăng tốc [1]."}}\n\n';
    const frame5 =
      'data: {"type":"done","thread_id":"t-123","total_latency_ms":420.5,"ttft_ms":110.2,"loop_count":0,"llm_provider_used":"gemini","verification_passed":true,"final_answer_vi":"Việt Nam đang tăng tốc [1].","step_timings_ms":{"IntentAndBilingualQuery":12.4}}\n\n';

    const bytes = encoder.encode(frame1 + frame2 + frame3 + frame4 + frame5);
    const splitPoint = encoder.encode(frame1 + frame2).length + 43;
    const chunkA = bytes.slice(0, splitPoint);
    const chunkB = bytes.slice(splitPoint);

    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(chunkA);
        controller.enqueue(chunkB);
        controller.close();
      },
    });

    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(stream, {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        })
      )
    );

    const received: ChatSSEEvent[] = [];
    const summary = await consumeChatSseStream({
      payload: { question: "Tình hình chip AI?" },
      onEvent: (evt) => received.push(evt),
    });

    expect(summary.receivedDone).toBe(true);
    expect(summary.aborted).toBe(false);
    expect(summary.interrupted).toBe(false);
    expect(received.map((e) => e.type)).toEqual([
      "agent_step",
      "sources_selected",
      "token_delta",
      "verification_report",
      "done",
    ]);

    const tokenEvt = received[2];
    expect(tokenEvt?.type).toBe("token_delta");
    if (tokenEvt?.type === "token_delta") {
      expect(tokenEvt.delta).toBe("Việt Nam đang ");
    }

    const doneEvt = received[4];
    expect(doneEvt?.type).toBe("done");
    if (doneEvt?.type === "done") {
      expect(doneEvt.final_answer_vi).toBe("Việt Nam đang tăng tốc [1].");
    }
  });

  it("throws ApiRateLimitError on HTTP 429 JSON response", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({
            error: "rate_limit_exceeded",
            detail: "Vượt giới hạn 15 req/phút",
          }),
          { status: 429, headers: { "Content-Type": "application/json" } }
        )
      )
    );

    await expect(
      consumeChatSseStream({
        payload: { question: "Test" },
        onEvent: () => {},
      })
    ).rejects.toThrow(ApiRateLimitError);
  });

  it("extracts FastAPI 422 Pydantic validation array details cleanly", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({
            detail: [
              {
                loc: ["body", "cluster_id"],
                msg: "Input should be a valid UUID",
              },
            ],
          }),
          { status: 422, headers: { "Content-Type": "application/json" } }
        )
      )
    );

    await expect(
      consumeChatSseStream({
        payload: { question: "Test", cluster_id: "invalid" },
        onEvent: () => {},
      })
    ).rejects.toThrowError(
      new ApiHttpError(422, "cluster_id: Input should be a valid UUID")
    );
  });

  it("flags summary.interrupted when TCP stream closes mid-answer without done or error frame", async () => {
    const encoder = new TextEncoder();
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(
          encoder.encode('data: {"type":"token_delta","delta":"Đang viết dở câu"}\n\n')
        );
        controller.close();
      },
    });

    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(new Response(stream, { status: 200 }))
    );

    const events: ChatSSEEvent[] = [];
    const summary = await consumeChatSseStream({
      payload: { question: "Test silent drop" },
      onEvent: (evt) => events.push(evt),
    });

    expect(events).toHaveLength(1);
    expect(summary.receivedDone).toBe(false);
    expect(summary.receivedErrorEvent).toBe(false);
    expect(summary.aborted).toBe(false);
    expect(summary.interrupted).toBe(true);
  });

  it("throws ApiOfflineError when SSE stream stalls past idleTimeoutMs", async () => {
    const stalledStream = new ReadableStream<Uint8Array>({
      start() {
        // Never enqueue or close; reader.cancel() + Promise.race must unblock cleanly
      },
    });

    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(new Response(stalledStream, { status: 200 }))
    );

    await expect(
      consumeChatSseStream({
        payload: { question: "Test stalled stream" },
        idleTimeoutMs: 35,
        onEvent: () => {},
      })
    ).rejects.toThrow(ApiOfflineError);
  });

  it("handles mid-stream error events without discarding preceding tokens", async () => {
    const encoder = new TextEncoder();
    const payload =
      'data: {"type":"token_delta","delta":"Một phần nội dung"}\n\n' +
      'data: {"type":"error","code":"stream_interrupted","message":"LLM stream bị ngắt"}\n\n';
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(encoder.encode(payload));
        controller.close();
      },
    });

    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(new Response(stream, { status: 200 }))
    );

    const events: ChatSSEEvent[] = [];
    const summary = await consumeChatSseStream({
      payload: { question: "Test mid-stream" },
      onEvent: (evt) => events.push(evt),
    });

    expect(summary.receivedErrorEvent).toBe(true);
    expect(summary.receivedDone).toBe(false);
    expect(summary.interrupted).toBe(false);
    expect(events).toHaveLength(2);
    expect(events[1]?.type).toBe("error");
  });
});
