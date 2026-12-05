import { Globe2, Layers, Newspaper } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";
import {
  getLangCoverageLabelVi,
  getSentimentLabelVi,
  isSafeHttpUrl,
} from "@/lib/formatters";
import type { LangCode, LangCoverage, SentimentLabel } from "@/lib/schemas";

export function LangBadge({
  lang,
  className,
}: {
  lang: LangCode;
  className?: string;
}) {
  const isEn = lang === "en";
  return (
    <Badge
      variant="outline"
      className={cn(
        "gap-1 font-mono text-[11px] font-semibold uppercase tracking-wide tabular-nums",
        isEn
          ? "border-source-en/35 bg-source-en-subtle text-source-en"
          : "border-source-vi/35 bg-source-vi-subtle text-source-vi",
        className
      )}
    >
      {isEn ? (
        <Globe2 aria-hidden="true" className="size-3" />
      ) : (
        <Newspaper aria-hidden="true" className="size-3" />
      )}
      <span translate="no">{isEn ? "EN" : "VI"}</span>
    </Badge>
  );
}

export function LangCoverageBadge({
  coverage,
  className,
}: {
  coverage: LangCoverage;
  className?: string;
}) {
  return (
    <Badge
      variant="outline"
      className={cn(
        "gap-1 text-xs font-medium",
        coverage === "bilingual" &&
          "border-source-bilingual/35 bg-source-bilingual-subtle text-source-bilingual",
        coverage === "en_only" &&
          "border-source-en/35 bg-source-en-subtle text-source-en",
        coverage === "vi_only" &&
          "border-source-vi/35 bg-source-vi-subtle text-source-vi",
        className
      )}
    >
      <Layers aria-hidden="true" className="size-3" />
      {getLangCoverageLabelVi(coverage)}
    </Badge>
  );
}

export function SentimentBadge({
  sentiment,
  score,
  className,
}: {
  sentiment: SentimentLabel;
  score?: number;
  className?: string;
}) {
  return (
    <Badge
      variant="outline"
      className={cn(
        "gap-1 text-xs font-medium",
        sentiment === "positive" &&
          "border-sentiment-positive/35 bg-sentiment-positive-subtle text-sentiment-positive",
        sentiment === "negative" &&
          "border-sentiment-negative/35 bg-sentiment-negative-subtle text-sentiment-negative",
        sentiment === "neutral" &&
          "border-sentiment-neutral/35 bg-sentiment-neutral-subtle text-sentiment-neutral",
        className
      )}
    >
      {getSentimentLabelVi(sentiment)}
      {score !== undefined ? (
        <span className="font-mono text-[11px] tabular-nums">
          {(score * 100).toFixed(0)}%
        </span>
      ) : null}
    </Badge>
  );
}

export function SafeExternalLink({
  href,
  children,
  className,
}: {
  href: string;
  children: React.ReactNode;
  className?: string;
}) {
  if (!isSafeHttpUrl(href)) {
    return <span className={className}>{children}</span>;
  }
  return (
    <a
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      className={className}
    >
      {children}
    </a>
  );
}
