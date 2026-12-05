"use client";

import * as React from "react";
import { Calendar, ExternalLink } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import {
  LangBadge,
  SafeExternalLink,
  SentimentBadge,
} from "@/components/shared/domain-badges";
import { formatVietnamDateTime } from "@/lib/formatters";
import type { RetrievedSource } from "@/lib/schemas";
import { cn } from "@/lib/utils";

function SourcePreviewBody({ source }: { source: RetrievedSource }) {
  return (
    <div className="flex flex-col gap-2.5 text-left">
      <div className="flex flex-wrap items-center justify-between gap-1.5">
        <div className="flex flex-wrap items-center gap-1.5">
          <LangBadge lang={source.lang} />
          <Badge variant="secondary" className="text-[11px] font-medium">
            {source.source_name}
          </Badge>
          {source.origin === "web_fallback" ? (
            <Badge
              variant="outline"
              className="border-chart-5/40 bg-chart-5/10 text-[10px] text-chart-5"
            >
              Web Fallback
            </Badge>
          ) : null}
        </div>
        <span className="font-mono text-[11px] text-muted-foreground tabular-nums">
          Score {source.rerank_score.toFixed(3)}
        </span>
      </div>

      <h4 className="text-xs leading-snug font-semibold text-foreground">
        {source.title}
      </h4>

      <p className="line-clamp-3 text-xs leading-relaxed text-muted-foreground">
        {source.excerpt}
      </p>

      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border pt-2">
        <div className="flex items-center gap-2">
          <SentimentBadge sentiment={source.sentiment_label} />
          <span className="inline-flex items-center gap-1 font-mono text-[10px] text-muted-foreground tabular-nums">
            <Calendar aria-hidden="true" className="size-3" />
            {formatVietnamDateTime(source.published_at)}
          </span>
        </div>

        <SafeExternalLink
          href={source.url}
          className="inline-flex min-h-8 items-center gap-1 text-xs font-medium text-primary hover:underline max-lg:min-h-10"
        >
          <span>Mở bài gốc</span>
          <ExternalLink aria-hidden="true" className="size-3" />
        </SafeExternalLink>
      </div>
    </div>
  );
}

export function CitationHoverCard({ source }: { source: RetrievedSource }) {
  const [open, setOpen] = React.useState(false);
  const pinnedByClickRef = React.useRef(false);
  const openedViaHoverRef = React.useRef(false);
  const hoverOpenTimerRef = React.useRef<ReturnType<typeof setTimeout> | null>(
    null
  );
  const hoverCloseTimerRef = React.useRef<ReturnType<typeof setTimeout> | null>(
    null
  );

  const clearTimers = React.useCallback(() => {
    if (hoverOpenTimerRef.current !== null) {
      clearTimeout(hoverOpenTimerRef.current);
      hoverOpenTimerRef.current = null;
    }
    if (hoverCloseTimerRef.current !== null) {
      clearTimeout(hoverCloseTimerRef.current);
      hoverCloseTimerRef.current = null;
    }
  }, []);

  React.useEffect(() => clearTimers, [clearTimers]);

  const handleOpenChange = (nextOpen: boolean) => {
    clearTimers();
    if (!nextOpen) {
      pinnedByClickRef.current = false;
      openedViaHoverRef.current = false;
    } else if (!openedViaHoverRef.current) {
      // Opened via tap, click, or keyboard Enter/Space -> pin open until dismissed
      pinnedByClickRef.current = true;
    }
    setOpen(nextOpen);
  };

  const handleMouseEnter = (e: React.PointerEvent<HTMLElement>) => {
    if (e.pointerType !== "mouse") return;
    clearTimers();
    if (!open) {
      hoverOpenTimerRef.current = setTimeout(() => {
        openedViaHoverRef.current = true;
        setOpen(true);
      }, 120);
    }
  };

  const handleMouseLeave = (e: React.PointerEvent<HTMLElement>) => {
    if (e.pointerType !== "mouse" || pinnedByClickRef.current) return;
    clearTimers();
    hoverCloseTimerRef.current = setTimeout(() => {
      openedViaHoverRef.current = false;
      setOpen(false);
    }, 140);
  };

  const isEn = source.lang === "en";
  const pillClass = cn(
    "relative mx-0.5 inline-flex items-center gap-0.5 rounded-md border px-1.5 py-0.5 align-baseline font-mono text-[11px] font-semibold transition-colors after:absolute after:-inset-x-1 after:-inset-y-2 focus-visible:ring-2 focus-visible:ring-ring tabular-nums",
    isEn
      ? "border-source-en/40 bg-source-en-subtle text-source-en hover:bg-source-en/20"
      : "border-source-vi/40 bg-source-vi-subtle text-source-vi hover:bg-source-vi/20"
  );

  return (
    <Popover open={open} onOpenChange={handleOpenChange} modal={false}>
      <PopoverTrigger asChild>
        <button
          type="button"
          data-inline-citation="true"
          aria-label={`Nguồn trích dẫn số ${source.citation_id} từ ${source.source_name}`}
          onPointerEnter={handleMouseEnter}
          onPointerLeave={handleMouseLeave}
          onClick={() => {
            if (open && openedViaHoverRef.current && !pinnedByClickRef.current) {
              // Clicking while hover-previewed pins the card open instead of immediately closing
              pinnedByClickRef.current = true;
              openedViaHoverRef.current = false;
            }
          }}
          className={pillClass}
        >
          <span translate="no">
            {source.citation_id}·{source.lang.toUpperCase()}
          </span>
        </button>
      </PopoverTrigger>
      <PopoverContent
        className="w-80 max-w-[calc(100vw-2rem)] p-3"
        onPointerEnter={handleMouseEnter}
        onPointerLeave={handleMouseLeave}
        onOpenAutoFocus={(e) => {
          if (openedViaHoverRef.current) {
            e.preventDefault();
          }
        }}
      >
        <SourcePreviewBody source={source} />
      </PopoverContent>
    </Popover>
  );
}
