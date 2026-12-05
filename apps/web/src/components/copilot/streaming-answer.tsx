"use client";

import * as React from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import { CitationHoverCard } from "@/components/copilot/citation-hover-card";
import { SafeExternalLink } from "@/components/shared/domain-badges";
import {
  extractCitationIdFromHref,
  injectCitationAnchorLinks,
} from "@/lib/citation-parser";
import { isSafeHttpUrl } from "@/lib/formatters";
import type { RetrievedSource } from "@/lib/schemas";
import { cn } from "@/lib/utils";

export function StreamingAnswer({
  content,
  sources,
  isStreaming = false,
  className,
}: {
  content: string;
  sources: readonly RetrievedSource[];
  isStreaming?: boolean;
  className?: string;
}) {
  const sourceMap = React.useMemo(() => {
    const map = new Map<number, RetrievedSource>();
    for (const src of sources) {
      map.set(src.citation_id, src);
    }
    return map;
  }, [sources]);

  const preparedMarkdown = React.useMemo(
    () => injectCitationAnchorLinks(content, sources),
    [content, sources]
  );

  const markdownComponents = React.useMemo<Components>(
    () => ({
      a: ({ href, children }) => {
        const citId = extractCitationIdFromHref(href);
        if (citId !== null) {
          const matchedSource = sourceMap.get(citId);
          if (matchedSource) {
            return <CitationHoverCard source={matchedSource} />;
          }
          return (
            <span className="font-mono text-xs text-muted-foreground">
              [{citId}]
            </span>
          );
        }

        if (href) {
          return (
            <SafeExternalLink
              href={href}
              data-prose-link="true"
              className="font-medium text-primary underline underline-offset-4 hover:text-primary/80"
            >
              {children}
            </SafeExternalLink>
          );
        }
        return <span>{children}</span>;
      },
      img: ({ src, alt }) => {
        // Never auto-fetch untrusted external images (prevents tracking beacons & CLS)
        if (typeof src === "string" && isSafeHttpUrl(src)) {
          return (
            <SafeExternalLink
              href={src}
              data-prose-link="true"
              className="inline-flex items-center gap-1 rounded border border-border bg-muted/50 px-2 py-0.5 text-xs font-medium text-primary hover:underline"
            >
              <span>[Hình minh họa ngoài{alt ? `: ${alt}` : ""}]</span>
            </SafeExternalLink>
          );
        }
        return null;
      },
      table: ({ children }) => (
        <div className="my-3 w-full overflow-x-auto">
          <table className="w-full border-collapse">{children}</table>
        </div>
      ),
      pre: ({ children }) => (
        <pre className="my-3 overflow-x-auto rounded-lg border border-border bg-muted/60 p-3 font-mono text-xs">
          {children}
        </pre>
      ),
      code: ({ children }) => (
        <code className="rounded bg-muted px-1 py-0.5 font-mono text-xs">
          {children}
        </code>
      ),
    }),
    [sourceMap]
  );

  if (!content.trim() && isStreaming) {
    return (
      <p className="shimmer text-sm font-medium">
        Đang tổng hợp phân tích song ngữ bằng Tiếng Việt…
      </p>
    );
  }

  return (
    <div
      className={cn(
        "max-w-[74ch] text-[15px] leading-[1.75] text-foreground [&_blockquote]:my-4 [&_blockquote]:border-l-2 [&_blockquote]:border-primary/40 [&_blockquote]:pl-4 [&_blockquote]:text-muted-foreground [&_h2]:font-editorial [&_h2]:mt-6 [&_h2]:mb-2.5 [&_h2]:text-[20px] [&_h2]:leading-[1.32] [&_h2]:font-semibold [&_h3]:font-editorial [&_h3]:mt-5 [&_h3]:mb-2 [&_h3]:text-[17px] [&_h3]:leading-[1.36] [&_h3]:font-semibold [&_li]:my-1.5 [&_ol]:my-3 [&_ol]:list-decimal [&_ol]:pl-5 [&_p]:my-3 [&_p:first-child]:mt-0 [&_p:last-child]:mb-0 [&_strong]:font-semibold [&_td]:border [&_td]:border-border [&_td]:px-3 [&_td]:py-2 [&_th]:border [&_th]:border-border [&_th]:bg-muted/60 [&_th]:px-3 [&_th]:py-2 [&_th]:text-left [&_th]:font-semibold [&_ul]:my-3 [&_ul]:list-disc [&_ul]:pl-5",
        className
      )}
    >
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={markdownComponents}
      >
        {preparedMarkdown}
      </ReactMarkdown>
      {isStreaming ? (
        <span
          aria-hidden="true"
          className="ml-1 inline-block h-4 w-1.5 animate-pulse rounded-xs bg-primary align-middle"
        />
      ) : null}
    </div>
  );
}
