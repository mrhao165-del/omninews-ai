import { expect, test } from "@playwright/test";

const isDeployMode = process.env.E2E_DEPLOY_MODE === "true";

test.describe("System Cockpit, Resilience & Mobile Responsive E2E", () => {
  test("verifies navigation, deploy eval removal, resilience, and mobile responsiveness", async ({
    page,
  }) => {
    const consoleErrors: string[] = [];
    page.on("console", (msg) => {
      if (msg.type() === "error") {
        const txt = msg.text();
        // Browser logs the intentionally mocked 429 HTTP response or expected deploy /system 404
        if (!txt.includes("429") && !(isDeployMode && txt.includes("404"))) {
          consoleErrors.push(txt);
        }
      }
    });
    page.on("pageerror", (err) => consoleErrors.push(err.message));

    if (isDeployMode) {
      await page.goto("/", { waitUntil: "networkidle" });
      await expect(page.getByRole("link", { name: "Tin tức hôm nay" })).toBeVisible();
      await expect(page.getByRole("link", { name: "Hỏi trợ lý AI" })).toBeVisible();
      await expect(page.getByText("Hệ thống & Đánh giá")).toHaveCount(0);

      // Deployed /system must return clean 404
      const systemResp = await page.goto("/system", { waitUntil: "domcontentloaded" });
      expect(systemResp?.status()).toBe(404);
      await page.goto("/", { waitUntil: "networkidle" });
    } else {
      await page.goto("/system", { waitUntil: "networkidle" });
      await expect(
        page.getByRole("heading", { name: "Hệ thống & Đánh giá AI" })
      ).toBeVisible();

      // Mock 429 rate-limit response first to verify graceful UI error alert (zero crash)
      await page.route("**/api/v1/eval/compare", async (route) => {
        await route.fulfill({
          status: 429,
          contentType: "application/json",
          body: JSON.stringify({
            detail: "Vượt giới hạn tần suất truy cập: 10 per 1 minute",
          }),
        });
      });

      await page.getByRole("button", { name: /Chạy đối chiếu/i }).click();
      await expect(page.getByText(/Vượt giới hạn tần suất/i)).toBeVisible();

      // Switch to second tab (Hạ tầng & Chỉ số kiểm định)
      await page
        .getByRole("tab", { name: /Hạ tầng & Chỉ số kiểm định/i })
        .click();
      await expect(
        page.getByText(/Bảng Điểm Kiểm Định Chất Lượng/i)
      ).toBeVisible();
    }

    // Open Top Bar Auto-Ingestion & Quality Gate status popover
    await page
      .getByRole("button", { name: "Trạng thái tự động cập nhật tin tức" })
      .click();
    await expect(page.getByText("Tự động cập nhật & Kiểm duyệt")).toBeVisible();
    await expect(
      page.getByRole("button", { name: /Quét tin mới ngay/i }).first()
    ).toBeVisible();
    await page.keyboard.press("Escape");

    // Check theme toggle Dark <-> Light and Mobile 375px zero horizontal overflow
    await page
      .getByRole("button", { name: "Chuyển đổi giao diện Sáng / Tối" })
      .click();
    await page.setViewportSize({ width: 375, height: 812 });
    await page.goto("/", { waitUntil: "networkidle" });

    const overflowPx = await page.evaluate(
      () => document.documentElement.scrollWidth - window.innerWidth
    );
    expect(overflowPx).toBeLessThanOrEqual(1);
    expect(consoleErrors).toEqual([]);
  });
});
