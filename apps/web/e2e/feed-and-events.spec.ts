import { expect, test } from "@playwright/test";

test.describe("7-Day News Feed, View Switcher & Event Detail E2E (A-T01, A-T02, A-T03, A-T10, A-T18)", () => {
  test.describe.configure({ mode: "serial" });

  test("A-T01/A-T02/A-T03/A-T10: shows 10 clustered + 1 unclustered articles, filters cleanly, and switches to 1 event", async ({
    page,
  }) => {
    await page.request.post("http://127.0.0.1:8000/api/v1/admin/reset-mock");
    const consoleErrors: string[] = [];
    page.on("console", (msg) => {
      if (msg.type() === "error") consoleErrors.push(msg.text());
    });
    page.on("pageerror", (err) => consoleErrors.push(err.message));

    // A-T01: Default "/" opens 7-day all-articles feed
    await page.goto("/", { waitUntil: "networkidle" });
    await expect(
      page.getByRole("heading", { name: "Tin tức Việt Nam & Quốc tế" })
    ).toBeVisible();

    const articlesTab = page.getByRole("button", { name: "Tất cả bài báo" });
    const eventsTab = page.getByRole("button", { name: "Theo sự kiện" });
    await expect(articlesTab).toHaveAttribute("aria-pressed", "true");
    await expect(eventsTab).toHaveAttribute("aria-pressed", "false");

    // A-T02 & A-T03: Shows all 11 articles (10 sharing 1 cluster + 1 unclustered Finance article)
    await expect(page.getByTestId("article-card")).toHaveCount(11);
    await expect(
      page.getByText("Thị trường trái phiếu châu Á ổn định sau cuộc họp chính sách tiền tệ")
    ).toBeVisible();

    // Verify Equal Edges geometric alignment on desktop (TopBar inner rail === H1 === "Tất cả" tab <= 1.5px)
    const alignment = await page.evaluate(() => {
      const topBarEl = document.querySelector('[data-testid="top-bar-inner"]');
      const topBar = topBarEl?.getBoundingClientRect();
      const h1 = document.querySelector("h1")?.getBoundingClientRect();
      const allTab = Array.from(document.querySelectorAll("button"))
        .find((b) => b.textContent?.trim() === "Tất cả")
        ?.getBoundingClientRect();
      const topStyle = topBarEl ? window.getComputedStyle(topBarEl) : null;
      const topContentLeft =
        topBar && topStyle
          ? topBar.left + Number.parseFloat(topStyle.paddingLeft || "0")
          : null;
      return {
        topContentLeft,
        h1Left: h1?.left ?? null,
        allTabLeft: allTab?.left ?? null,
      };
    });
    expect(alignment.topContentLeft).not.toBeNull();
    expect(alignment.h1Left).not.toBeNull();
    expect(alignment.allTabLeft).not.toBeNull();
    expect(
      Math.abs((alignment.topContentLeft ?? 0) - (alignment.h1Left ?? 0))
    ).toBeLessThanOrEqual(1.5);
    expect(
      Math.abs((alignment.h1Left ?? 0) - (alignment.allTabLeft ?? 0))
    ).toBeLessThanOrEqual(1.5);

    // A-T10: Topic tabs and language filter in article view update URL & reset page=1
    await page.getByRole("button", { name: "Công nghệ & AI", exact: true }).click();
    await expect(page).toHaveURL(/topic=tech_ai/, { timeout: 4_000 });
    await expect(page).toHaveURL(/page=1/, { timeout: 4_000 });
    await expect(page.getByTestId("article-card")).toHaveCount(10);

    await page.getByRole("button", { name: "Mở bộ lọc nâng cao" }).click();
    await page.getByRole("button", { name: "Tiếng Việt (VI)" }).click();
    await expect(page).toHaveURL(/lang=vi/, { timeout: 4_000 });
    await expect(page.getByTestId("article-card")).toHaveCount(5);
    await page.keyboard.press("Escape");

    // A-T02: Switch to "Theo sự kiện" -> collapses 10 articles in same cluster into 1 event card
    await eventsTab.click();
    await expect(page).toHaveURL(/view=events/, { timeout: 4_000 });
    await expect(page).toHaveURL(/topic=tech_ai/, { timeout: 4_000 });
    await expect(page).not.toHaveURL(/[?&]lang=/, { timeout: 4_000 });
    await expect(eventsTab).toHaveAttribute("aria-pressed", "true");
    await expect(page.locator("article")).toHaveCount(1);

    // Open Popover advanced filter in events view and select bilingual coverage
    await page.getByRole("button", { name: "Mở bộ lọc nâng cao" }).click();
    await page.getByRole("button", { name: /Song ngữ Việt/i }).click();
    await expect(page).toHaveURL(/lang_coverage=bilingual/, { timeout: 4_000 });

    // Navigate into Event Detail page from EventClusterCard
    const firstCardLink = page.locator("article h2 a").first();
    await firstCardLink.click();
    await expect(page).toHaveURL(/\/events\/[0-9a-f-]+/i, { timeout: 5_000 });
    await expect(
      page.getByRole("link", { name: /Quay lại danh sách tin/i })
    ).toBeVisible();
    await expect(
      page.getByRole("link", { name: /Hỏi Trợ lý AI về sự kiện này/i })
    ).toBeVisible();

    // Legacy URL compatibility: /?lang_coverage=bilingual without view opens Event view
    await page.goto("/?lang_coverage=bilingual", { waitUntil: "networkidle" });
    await expect(
      page.getByRole("button", { name: "Theo sự kiện" })
    ).toHaveAttribute("aria-pressed", "true");

    expect(consoleErrors).toEqual([]);
  });

  test("A-T18 & NEWS-02: deleted cluster shows friendly 7d notice and manual ingest refreshes article feed", async ({
    page,
  }) => {
    const consoleErrors: string[] = [];
    page.on("console", (msg) => {
      if (msg.type() === "error" && !msg.text().includes("404")) {
        consoleErrors.push(msg.text());
      }
    });
    page.on("pageerror", (err) => consoleErrors.push(err.message));

    // A-T18: Opening a deleted/expired cluster shows friendly message + link back to feed
    // (Next.js App Router streams 200 when a segment has loading.tsx, then renders not-found.tsx)
    const expiredResp = await page.goto(
      "/events/99999999-9999-4999-8999-999999999999",
      { waitUntil: "networkidle" }
    );
    expect([200, 404]).toContain(expiredResp?.status());
    await expect(
      page.getByText(/không còn tồn tại hoặc đã quá hạn lưu trữ 7 ngày/i)
    ).toBeVisible();
    await page.getByRole("link", { name: /Quay lại Bảng tin 7 ngày/i }).click();
    await expect(page).toHaveURL(/\/$/, { timeout: 5_000 });

    // NEWS-02: Manual ingest via real Next.js /api/ingest/trigger -> revalidateTag -> router.refresh
    await page
      .getByRole("button", { name: "Trạng thái tự động cập nhật tin tức" })
      .click();
    await page.getByRole("button", { name: /Quét tin mới ngay/i }).click();
    await expect(
      page.getByText("Tin mới vừa quét về hạ tầng AI khu vực Đông Nam Á")
    ).toBeVisible({ timeout: 8_000 });

    await page.request.post("http://127.0.0.1:8000/api/v1/admin/reset-mock");
    expect(consoleErrors).toEqual([]);
  });
});
