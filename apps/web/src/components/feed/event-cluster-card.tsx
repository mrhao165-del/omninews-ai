import Link from "next/link";
import { Sparkles } from "lucide-react";
import { Button } from "@/components/ui/button";
import { formatVietnamDateTime, getTopicLabelVi } from "@/lib/formatters";
import type { EventClusterSummary } from "@/lib/schemas";
import { cn } from "@/lib/utils";

function cleanEditorialTitle(rawTitle: string): string {
  return rawTitle.replace(/^\[Quốc tế\]\s*/i, "").trim();
}

function getDominantSentiment(cluster: EventClusterSummary): {
  label: string;
  textClass: string;
} {
  const {
    sentiment_pos_count: pos,
    sentiment_neg_count: neg,
    sentiment_neu_count: neu,
  } = cluster;
  if (pos > neg && pos > neu) {
    return {
      label: "Tích cực",
      textClass: "text-sentiment-positive",
    };
  }
  if (neg > pos && neg > neu) {
    return {
      label: "Tiêu cực",
      textClass: "text-sentiment-negative",
    };
  }
  return {
    label: "Trung lập",
    textClass: "text-muted-foreground",
  };
}

function getCoverageMeta(
  coverage: EventClusterSummary["lang_coverage"],
  compact: boolean
): {
  label: string;
  badgeClass: string;
} {
  if (coverage === "bilingual") {
    return {
      label: compact ? "Song ngữ VI–EN" : "Song ngữ Việt & Quốc tế",
      badgeClass:
        "bg-source-bilingual-subtle text-source-bilingual border-source-bilingual/25",
    };
  }
  if (coverage === "en_only") {
    return {
      label: "Báo Quốc tế",
      badgeClass: "bg-source-en-subtle text-source-en border-source-en/25",
    };
  }
  return {
    label: "Báo Việt Nam",
    badgeClass: "bg-source-vi-subtle text-source-vi border-source-vi/25",
  };
}

function formatCompactTime(iso: string): string {
  return formatVietnamDateTime(iso).replace(/\s*\(GMT\+7\)\s*$/i, "");
}

function BilingualCoverageBar({
  viCount,
  enCount,
}: {
  viCount: number;
  enCount: number;
}) {
  const total = viCount + enCount;
  if (total <= 0) return null;
  const viPct = Math.round((viCount / total) * 100);
  const enPct = 100 - viPct;

  return (
    <div className="flex flex-col gap-1.5 pt-1">
      <div className="flex items-center justify-between text-[11.5px] font-medium">
        <span className="text-source-vi tabular-nums">
          Báo Việt: {viCount} ({viPct}%)
        </span>
        <span className="text-source-en tabular-nums">
          Quốc tế: {enCount} ({enPct}%)
        </span>
      </div>
      <div
        role="img"
        aria-label={`Tỷ lệ đưa tin ${viPct}% báo Việt Nam và ${enPct}% báo Quốc tế`}
        className="flex h-1.5 w-full overflow-hidden rounded-full bg-muted"
      >
        {viPct > 0 ? (
          <div style={{ width: `${viPct}%` }} className="bg-source-vi" />
        ) : null}
        {enPct > 0 ? (
          <div style={{ width: `${enPct}%` }} className="bg-source-en" />
        ) : null}
      </div>
    </div>
  );
}

export function EventClusterCard({
  cluster,
  variant = "standard",
  className,
}: {
  cluster: EventClusterSummary;
  variant?: "lead" | "standard";
  className?: string;
}) {
  const displayTitle = cleanEditorialTitle(cluster.canonical_title_vi);
  const aiQuestion = `Tóm tắt ngắn gọn sự kiện "${displayTitle}" và so sánh góc nhìn của báo chí trong nước với quốc tế.`;
  const copilotHref = `/research?cluster_id=${encodeURIComponent(cluster.cluster_id)}&q=${encodeURIComponent(aiQuestion)}`;
  const detailHref = `/events/${encodeURIComponent(cluster.cluster_id)}`;

  const isLead = variant === "lead";
  const coverage = getCoverageMeta(cluster.lang_coverage, !isLead);
  const sentiment = getDominantSentiment(cluster);
  const sourceNames = cluster.sources.slice(0, 3).map((s) => s.source_name);
  const extraSources = Math.max(0, cluster.sources.length - sourceNames.length);
  const fullTimestamp = formatVietnamDateTime(cluster.last_updated_at);
  const displayTimestamp = isLead
    ? fullTimestamp
    : formatCompactTime(cluster.last_updated_at);
  const showCoverageBar =
    cluster.lang_coverage === "bilingual" ||
    (isLead && cluster.total_articles > 1);

  return (
    <article
      className={cn(
        "group flex h-full flex-col rounded-xl border border-border bg-card transition-colors hover:border-foreground/20",
        isLead ? "p-5 sm:p-6" : "p-5",
        className
      )}
    >
      <div className="flex flex-1 flex-col gap-3">
        <div className="flex items-center justify-between gap-2 text-xs">
          <div className="flex min-w-0 items-center gap-2">
            <span
              className={cn(
                "inline-flex shrink-0 items-center rounded-md border px-2 py-0.5 text-[11.5px] font-medium",
                coverage.badgeClass
              )}
            >
              {coverage.label}
            </span>
            <span className="truncate text-[12px] text-muted-foreground">
              {getTopicLabelVi(cluster.primary_topic)}
            </span>
          </div>

          <time
            title={fullTimestamp}
            className="shrink-0 font-mono text-[11px] text-muted-foreground tabular-nums"
          >
            {displayTimestamp}
          </time>
        </div>

        <h2
          className={cn(
            "font-editorial font-semibold text-foreground",
            isLead
              ? "text-[22px] leading-[1.28] sm:text-[26px]"
              : "text-[18.5px] leading-[1.35]"
          )}
        >
          <Link
            href={detailHref}
            prefetch={false}
            data-prose-link="true"
            className="transition-colors hover:text-primary focus-visible:underline"
          >
            {displayTitle}
          </Link>
        </h2>

        {cluster.summary_vi ? (
          <p
            className={cn(
              "text-muted-foreground",
              isLead
                ? "line-clamp-3 text-[14.5px] leading-[1.68]"
                : "line-clamp-3 text-[13.5px] leading-[1.66]"
            )}
          >
            {cluster.summary_vi}
          </p>
        ) : null}

        {showCoverageBar ? (
          <BilingualCoverageBar
            viCount={cluster.vi_article_count}
            enCount={cluster.en_article_count}
          />
        ) : null}
      </div>

      <div className="mt-5 flex items-center justify-between gap-3 border-t border-border/70 pt-3.5">
        <div className="flex min-w-0 flex-col gap-0.5 text-xs">
          <span className="truncate font-medium text-foreground/90">
            {sourceNames.join(", ")}
            {extraSources > 0 ? ` +${extraSources}` : ""}
          </span>
          <div className="flex items-center gap-2 text-[11.5px] text-muted-foreground">
            <span className="font-mono tabular-nums">
              {cluster.total_articles} bài viết
            </span>
            <span aria-hidden="true" className="text-border">
              |
            </span>
            <span className={cn("font-medium", sentiment.textClass)}>
              {sentiment.label}
            </span>
          </div>
        </div>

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
    </article>
  );
}
