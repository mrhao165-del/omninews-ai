import { expect, test } from "@playwright/test";

function buildMockSseBody(events: Array<{ event: string; data: unknown }>): string {
  return events
    .map((item) => `event: ${item.event}\ndata: ${JSON.stringify(item.data)}\n\n`)
    .join("");
}

test.describe("AI Research Copilot SSE, Citation Popover & XSS Resistance E2E", () => {
  test("streams SSE answer, opens inline citation popover on 768px tablet, and blocks XSS/beacons", async ({
    page,
  }) => {
    const consoleErrors: string[] = [];
    page.on("console", (msg) => {
      if (msg.type() === "error") consoleErrors.push(msg.text());
    });
    page.on("pageerror", (err) => consoleErrors.push(err.message));

    // Mock /api/v1/chat/stream with benign citation [1] + adversarial XSS / beacon markdown payloads
    await page.route("**/api/v1/chat/stream", async (route) => {
      const sse = buildMockSseBody([
        {
          event: "agent_step",
          data: {
            type: "agent_step",
            node: "IntentAndBilingualQuery",
            status: "completed",
            duration_ms: 42,
            detail: { intent: "news_qa", query_vi: "NVIDIA chip AI", query_en: "NVIDIA AI chip" },
          },
        },
        {
          event: "sources_selected",
          data: {
            type: "sources_selected",
            sources: [
              {
                citation_id: 1,
                article_id: "11111111-1111-4111-8111-111111111111",
                cluster_id: null,
                chunk_index: 0,
                lang: "en",
                source_slug: "cnbc",
                source_name: "CNBC Tech",
                title: "NVIDIA Blackwell Demand Surges",
                url: "https://www.cnbc.com/2026/11/27/nvidia-blackwell.html",
                published_at: "2026-11-27T10:00:00Z",
                topic: "tech_ai",
                sentiment_label: "positive",
                rerank_score: 0.96,
                rrf_score: 0.88,
                excerpt: "NVIDIA datacenter demand accelerated across global hyperscalers.",
                origin: "local_qdrant",
              },
            ],
          },
        },
        {
          event: "token_delta",
          data: {
            type: "token_delta",
            delta:
              "Báo chí quốc tế ghi nhận nhu cầu chip AI Blackwell của NVIDIA tăng mạnh [1].\n\n" +
              "<script>window.__xssFired = true;</script>\n" +
              "[Bấm nguy hiểm](javascript:alert(1))\n" +
              "![beacon](https://evil.example/tracker.gif)",
          },
        },
        {
          event: "verification_report",
          data: {
            type: "verification_report",
            report: {
              verification_passed: true,
              vietnamese_compliance_ok: true,
              vietnamese_diacritic_ratio: 0.16,
              valid_citations: [1],
              invalid_citations_removed: [],
              valid_citation_rate: 1.0,
              unauthorized_links_removed: 0,
              prompt_leak_detected: false,
              warnings: [],
              sanitized_answer_vi:
                "Báo chí quốc tế ghi nhận nhu cầu chip AI Blackwell của NVIDIA tăng mạnh [1].\n\n" +
                "<script>window.__xssFired = true;</script>\n" +
                "[Bấm nguy hiểm](javascript:alert(1))\n" +
                "![beacon](https://evil.example/tracker.gif)",
            },
          },
        },
        {
          event: "done",
          data: {
            type: "done",
            thread_id: "e2e-thread-001",
            total_latency_ms: 260,
            ttft_ms: 95,
            loop_count: 0,
            llm_provider_used: "gemini",
            verification_passed: true,
            final_answer_vi:
              "Báo chí quốc tế ghi nhận nhu cầu chip AI Blackwell của NVIDIA tăng mạnh [1].\n\n" +
              "<script>window.__xssFired = true;</script>\n" +
              "[Bấm nguy hiểm](javascript:alert(1))\n" +
              "![beacon](https://evil.example/tracker.gif)",
            step_timings_ms: { IntentAndBilingualQuery: 42 },
          },
        },
      ]);

      await route.fulfill({
        status: 200,
        contentType: "text/event-stream; charset=utf-8",
        headers: { "Cache-Control": "no-cache" },
        body: sse,
      });
    });

    // Test at 768px tablet viewport to verify touch-tap Citation Popover too
    await page.setViewportSize({ width: 768, height: 1024 });
    await page.goto("/research?cluster_id=not-a-valid-uuid", {
      waitUntil: "networkidle",
    });

    // Invalid cluster_id UUID guard must show notice and NOT pin bad ID
    await expect(
      page.getByText("Đã bỏ qua mã cụm sự kiện không hợp lệ")
    ).toBeVisible();

    // Open Settings Popover and confirm advanced retrieval option exists
    await page.getByRole("button", { name: "Mở cài đặt tìm kiếm nâng cao" }).click();
    await expect(page.getByText("Tùy chọn truy xuất nâng cao")).toBeVisible();
    await page.keyboard.press("Escape");

    const scope = page.getByRole("combobox", { name: "Phạm vi tìm kiếm" });
    await expect(scope).toHaveText("7 ngày qua");
    for (const days of [14, 30]) {
      await scope.click();
      await page.getByRole("option", { name: days + " ngày qua" }).click();
      await expect(scope).toHaveText(days + " ngày qua");
    }
    const outbound = page.waitForRequest(
      (req) => req.method() === "POST" && req.url().endsWith("/api/v1/chat/stream")
    );
    // Submit question
    const composer = page.getByLabel("Nhập câu hỏi nghiên cứu tin tức đa ngữ");
    await composer.fill("Diễn biến mới nhất về chip AI NVIDIA?");
    await page.getByRole("button", { name: "Hỏi ngay" }).click();
    expect((await outbound).postDataJSON().search_scope_days).toBe(30);

    await expect(
      page.getByText(/nhu cầu chip AI Blackwell của NVIDIA tăng mạnh/i)
    ).toBeVisible();

    // Tap inline citation [1] button on 768px tablet -> Popover must open with safe source link
    const citeBtn = page.locator('button[data-inline-citation="true"]').first();
    await expect(citeBtn).toBeVisible();
    await citeBtn.click();
    const popover = page.locator('[data-slot="popover-content"]');
    await expect(popover).toBeVisible();
    await expect(popover.getByText("NVIDIA Blackwell Demand Surges")).toBeVisible();

    // Security assertions: ZERO XSS execution, ZERO external <img> beacons, ZERO javascript: hrefs
    const secCheck = await page.evaluate(() => ({
      xssFired: Boolean((window as unknown as { __xssFired?: boolean }).__xssFired),
      imgCount: document.querySelectorAll("main img").length,
      jsLinkCount: document.querySelectorAll('a[href^="javascript:"]').length,
    }));
    expect(secCheck).toEqual({ xssFired: false, imgCount: 0, jsLinkCount: 0 });
    expect(consoleErrors).toEqual([]);
  });
});
