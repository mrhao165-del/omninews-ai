import Link from "next/link";
import { ArrowUpRight, Layers, Sparkles } from "lucide-react";
import { Button } from "@/components/ui/button";
import { formatVietnamDateTime, getTopicLabelVi } from "@/lib/formatters";
import type { ArticleFeedItem, SentimentLabel } from "@/lib/schemas";
import { cn } from "@/lib/utils";

function getSentimentMeta(sentiment: SentimentLabel): {
  label: string;
  textClass: string;
} {
  if (sentiment === "positive") {
    return { label: "Tích cực", textClass: "text-sentiment-positive" };
  }
  if (sentiment === "negative") {
    return { label: "Tiêu cực", textClass: "text-sentiment-negative" };
  }
  return { label: "Trung lập", textClass: "text-muted-foreground" };
}

function formatCompactTime(iso: string): string {
  return formatVietnamDateTime(iso).replace(/\s*\(GMT\+7\)\s*$/i, "");
}

export function ArticleCard({
  article,
  className,
}: {
  article: ArticleFeedItem;
  className?: string;
}) {
  const sentiment = getSentimentMeta(article.sentiment_label);
  const fullTimestamp = formatVietnamDateTime(article.published_at);
  const displayTimestamp = formatCompactTime(article.published_at);
  const isVi = article.lang === "vi";

  const aiQuestion = `Tóm tắt những điểm chính và bối cảnh liên quan tới bài báo "${article.title}".`;
  const copilotHref = article.cluster_id
    ? `/research?cluster_id=${encodeURIComponent(article.cluster_id)}&q=${encodeURIComponent(aiQuestion)}`
    : `/research?q=${encodeURIComponent(aiQuestion)}`;

  return (
    <article
      data-testid="article-card"
      className={cn(
        "group flex flex-col rounded-xl border border-border bg-card p-5 transition-colors hover:border-foreground/20",
        className
      )}
    >
      <div className="flex flex-1 flex-col gap-2.5">
        <div className="flex items-center justify-between gap-2 text-xs">
          <div className="flex min-w-0 items-center gap-2">
            <span
              className={cn(
                "inline-flex shrink-0 items-center rounded-md border px-2 py-0.5 text-[11px] font-medium",
                isVi
                  ? "border-source-vi/25 bg-source-vi-subtle text-source-vi"
                  : "border-source-en/25 bg-source-en-subtle text-source-en"
              )}
            >
              {isVi ? "Việt Nam" : "Quốc tế"}
            </span>
            <span className="truncate text-[12px] text-muted-foreground">
              {getTopicLabelVi(article.topic)}
            </span>
          </div>

          <time
            dateTime={article.published_at}
            title={fullTimestamp}
            className="shrink-0 font-mono text-[11px] text-muted-foreground tabular-nums"
          >
            {displayTimestamp}
          </time>
        </div>

        <h2 className="font-editorial text-[18.5px] leading-[1.35] font-semibold text-foreground">
          <a
            href={article.canonical_url}
            target="_blank"
            rel="noopener noreferrer"
            data-prose-link="true"
            className="inline-flex items-baseline gap-1 transition-colors hover:text-primary focus-visible:underline"
          >
            <span>{article.title}</span>
            <ArrowUpRight
              aria-hidden="true"
              className="inline size-3.5 shrink-0 translate-y-[1px] text-muted-foreground opacity-70 transition-opacity group-hover:opacity-100"
            />
          </a>
        </h2>

        {article.lead_excerpt ? (
          <p className="line-clamp-3 text-[13.5px] leading-[1.66] text-muted-foreground">
            {article.lead_excerpt}
          </p>
        ) : null}
      </div>

      <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-border/70 pt-3">
        <div className="flex min-w-0 items-center gap-2 text-xs">
          <span className="truncate font-medium text-foreground/90">
            {article.source_name}
          </span>
          <span aria-hidden="true" className="text-border">
            |
          </span>
          <span className={cn("shrink-0 font-medium", sentiment.textClass)}>
            {sentiment.label}
          </span>
        </div>

        <div className="flex shrink-0 items-center gap-2">
          {article.cluster_id ? (
            <Button
              variant="ghost"
              size="sm"
              className="h-8 gap-1.5 rounded-lg px-2.5 text-xs font-medium text-muted-foreground hover:text-foreground max-lg:min-h-10"
              asChild
            >
              <Link
                href={`/events/${encodeURIComponent(article.cluster_id)}`}
                prefetch={false}
              >
                <Layers data-icon="inline-start" aria-hidden="true" />
                Cụm sự kiện
              </Link>
            </Button>
          ) : null}

          <Button
            variant="secondary"
            size="sm"
            className="h-8 shrink-0 gap-1.5 rounded-lg px-3 text-xs font-medium max-lg:min-h-10"
            asChild
          >
            <Link href={copilotHref} prefetch={false}>
              <Sparkles data-icon="inline-start" aria-hidden="true" />
              Hỏi AI
            </Link>
          </Button>
        </div>
      </div>
    </article>
  );
}
