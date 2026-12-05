import { expect, test } from "@playwright/test";

test.describe("Home Bilingual Pulse Feed & Event Detail E2E", () => {
  test("switches topic tabs and trending entities rapidly without transition deadlock", async ({
    page,
  }) => {
    const consoleErrors: string[] = [];
    page.on("console", (msg) => {
      if (msg.type() === "error") consoleErrors.push(msg.text());
    });
    page.on("pageerror", (err) => consoleErrors.push(err.message));

    await page.goto("/", { waitUntil: "networkidle" });
    await expect(
      page.getByRole("heading", { name: "Tin tức Việt Nam & Quốc tế" })
    ).toBeVisible();

    // Switch through key topic tabs and verify URL + pressed state update rapidly
    for (const [label, slug] of [
      ["Công nghệ & AI", "tech_ai"],
      ["Tài chính", "finance_macro"],
      ["Kinh doanh", "business"],
      ["Quốc tế", "world"],
      ["Tất cả", ""],
    ] as const) {
      const btn = page.getByRole("button", { name: label, exact: true });
      await btn.click();
      if (slug) {
        await expect(page).toHaveURL(new RegExp(`topic=${slug}`), {
          timeout: 4_000,
        });
      } else {
        await expect(page).not.toHaveURL(/topic=/, { timeout: 4_000 });
      }
      await expect(btn).toHaveAttribute("aria-pressed", "true");
    }

    // Verify desktop right intelligence rail displays Pulse & Ranked Entities directly
    const rail = page.locator(
      'aside[aria-label="Phân tích nhanh và thực thể nổi bật"]'
    );
    await expect(rail.getByText("Nhịp đập đa ngữ")).toBeVisible();
    await expect(rail.getByText("Thực thể nổi bật")).toBeVisible();

    // Verify Equal Edges geometric alignment on desktop (TopBar inner rail === H1 === "Tất cả" tab <= 1.5px)
    const alignment = await page.evaluate(() => {
      const topBar = document
        .querySelector('[data-testid="top-bar-inner"]')
        ?.getBoundingClientRect();
      const h1 = document.querySelector("h1")?.getBoundingClientRect();
      const allTab = Array.from(document.querySelectorAll("button"))
        .find((b) => b.textContent?.trim() === "Tất cả")
        ?.getBoundingClientRect();
      const topStyle = topBar
        ? window.getComputedStyle(
            document.querySelector('[data-testid="top-bar-inner"]')!
          )
        : null;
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

    // Click first visible ranked trending entity in the desktop rail and clear filter
    const entityBtn = rail.locator('button[title^="Lọc theo "]').first();
    if ((await entityBtn.count()) > 0) {
      await entityBtn.click();
      await expect(page).toHaveURL(/entity=/, { timeout: 4_000 });
      await expect(page.getByText("Đang lọc theo chủ đề:")).toBeVisible();
      await page.getByRole("button", { name: /Xóa lọc/i }).click();
      await expect(page).not.toHaveURL(/entity=/, { timeout: 4_000 });
    }

    // Open Popover advanced filter and pick bilingual coverage
    await page.getByRole("button", { name: "Mở bộ lọc nâng cao" }).click();
    await page.getByRole("button", { name: /Song ngữ Việt/i }).click();
    await expect(page).toHaveURL(/lang_coverage=bilingual/, { timeout: 4_000 });

    // Navigate into first Event Detail card if visible
    const firstCardLink = page.locator("article h2 a").first();
    if ((await firstCardLink.count()) > 0) {
      await firstCardLink.click();
      await expect(page).toHaveURL(/\/events\/[0-9a-f-]+/i, { timeout: 5_000 });
      await expect(
        page.getByRole("link", { name: /Quay lại danh sách tin/i })
      ).toBeVisible();
      await expect(
        page.getByRole("link", { name: /Hỏi Trợ lý AI về sự kiện này/i })
      ).toBeVisible();
    }

    expect(consoleErrors).toEqual([]);
  });
});
