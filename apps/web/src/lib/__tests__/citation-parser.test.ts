import { describe, expect, it } from "vitest";
import {
  extractCitationIdFromHref,
  injectCitationAnchorLinks,
  splitTextCitations,
} from "@/lib/citation-parser";
import type { RetrievedSource } from "@/lib/schemas";

function makeSource(citationId: number, lang: "vi" | "en" = "en"): RetrievedSource {
  return {
    citation_id: citationId,
    article_id: `art-${citationId}`,
    cluster_id: null,
    chunk_index: 0,
    lang,
    source_slug: "reuters",
    source_name: "Reuters",
    title: `Title ${citationId}`,
    url: `https://example.com/article-${citationId}`,
    published_at: "2026-12-01T10:00:00Z",
    topic: "tech_ai",
    sentiment_label: "neutral",
    rerank_score: 0.91,
    rrf_score: 0.03,
    excerpt: "Excerpt text",
    origin: "local_qdrant",
  };
}

describe("citation-parser", () => {
  it("transforms standalone and chained citations while ignoring out-of-range markers", () => {
    const sources = [makeSource(1, "en"), makeSource(2, "vi")];
    const input =
      "Báo cáo ghi nhận đà tăng [1] và được xác nhận bởi nguồn nội địa [1][2], nhưng bỏ qua [99].";

    const out = injectCitationAnchorLinks(input, sources);
    expect(out).toBe(
      "Báo cáo ghi nhận đà tăng [[1]](#omni-cite-1) và được xác nhận bởi nguồn nội địa [[1]](#omni-cite-1)[[2]](#omni-cite-2), nhưng bỏ qua [99]."
    );
  });

  it("preserves inline code, fenced code blocks, Markdown links, and reference syntax", () => {
    const sources = [makeSource(1)];
    const input = [
      "Xem [Reuters](https://example.com/article-1) và [bài gốc][1] hoặc `items[1]`.",
      "",
      "```python",
      "val = items[1]",
      "```",
      "",
      "[1]: https://example.com/article-1",
      "Dữ liệu cuối [1].",
    ].join("\n");

    const out = injectCitationAnchorLinks(input, sources);
    expect(out).toContain("[Reuters](https://example.com/article-1)");
    expect(out).toContain("[bài gốc][1]");
    expect(out).toContain("`items[1]`");
    expect(out).toContain("val = items[1]");
    expect(out).toContain("[1]: https://example.com/article-1");
    expect(out).toContain("Dữ liệu cuối [[1]](#omni-cite-1).");
  });

  it("protects nested brackets inside Markdown link labels, multi-backtick code spans, and indented code", () => {
    const sources = [makeSource(1), makeSource(2)];
    const input = [
      "Tham khảo [Báo cáo Reuters [1]](https://reuters.com/tech/1) và `` `tick` arr[1] ``.",
      "",
      "    const item = arr[1];",
      "    const next = arr[2];",
      "",
      "Kết luận song ngữ [2].",
    ].join("\n");

    const out = injectCitationAnchorLinks(input, sources);
    expect(out).toContain("[Báo cáo Reuters [1]](https://reuters.com/tech/1)");
    expect(out).toContain("`` `tick` arr[1] ``");
    expect(out).toContain("    const item = arr[1];");
    expect(out).toContain("    const next = arr[2];");
    expect(out).toContain("Kết luận song ngữ [[2]](#omni-cite-2).");

    // Idempotency check when run a second time
    expect(injectCitationAnchorLinks(out, sources)).toBe(out);
  });

  it("extracts valid citation IDs only from #omni-cite-* anchors", () => {
    expect(extractCitationIdFromHref("#omni-cite-3")).toBe(3);
    expect(extractCitationIdFromHref("#omni-cite-0")).toBeNull();
    expect(extractCitationIdFromHref("javascript:alert(1)")).toBeNull();
    expect(extractCitationIdFromHref("https://example.com/#omni-cite-1")).toBeNull();
  });

  it("splits plain text with source lookup map safely", () => {
    const s1 = makeSource(1);
    const map = new Map<number, RetrievedSource>([[1, s1]]);
    const segments = splitTextCitations("Theo nguồn [1] và [2].", map);
    expect(segments.map((s) => s.type)).toEqual(["text", "citation", "text"]);
    expect(segments[1]?.source?.article_id).toBe("art-1");
  });
});
