"use client";

import * as React from "react";
import { Flame } from "lucide-react";
import { useFeedNavigation } from "@/components/feed/feed-navigation-context";
import { getSentimentLabelVi } from "@/lib/formatters";
import type { PulseAnalyticsResponse } from "@/lib/schemas";
import { cn } from "@/lib/utils";

function getSentimentTextClass(sentiment: string): string {
  if (sentiment === "positive") return "text-sentiment-positive";
  if (sentiment === "negative") return "text-sentiment-negative";
  return "text-muted-foreground";
}

export function TrendingEntitiesStrip({
  entities,
  activeEntity,
  variant = "ranked",
}: {
  entities: PulseAnalyticsResponse["top_entities"];
  activeEntity?: string;
  variant?: "ranked" | "compact";
}) {
  const { pendingPatch, navigateWithFilters } = useFeedNavigation();

  if (entities.length === 0) {
    return null;
  }

  const effectiveEntity =
    pendingPatch && "entity" in pendingPatch
      ? (pendingPatch.entity ?? undefined)
      : activeEntity;

  if (variant === "compact") {
    return (
      <div className="flex flex-col gap-2">
        <div className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground">
          <Flame aria-hidden="true" className="size-3.5 text-chart-5" />
          <span>Thực thể nổi bật</span>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          {entities.map((ent) => {
            const selected =
              effectiveEntity !== undefined &&
              effectiveEntity.toLowerCase() === ent.canonical_name.toLowerCase();
            return (
              <button
                key={ent.normalized_key}
                type="button"
                aria-pressed={selected}
                title={`Lọc theo ${ent.canonical_name} (${ent.article_count} bài · ${getSentimentLabelVi(ent.dominant_sentiment)})`}
                onClick={() =>
                  navigateWithFilters({
                    entity: selected ? null : ent.canonical_name,
                  })
                }
                className={cn(
                  "inline-flex min-h-10 cursor-pointer items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs transition-colors focus-visible:ring-2 focus-visible:ring-ring",
                  selected
                    ? "border-primary/40 bg-primary/12 font-medium text-primary"
                    : "border-border bg-card text-muted-foreground hover:border-foreground/20 hover:text-foreground"
                )}
              >
                <span>{ent.canonical_name}</span>
                <span className="font-mono text-[11px] opacity-75 tabular-nums">
                  {ent.article_count}
                </span>
              </button>
            );
          })}
        </div>
      </div>
    );
  }

  return (
    <section
      aria-label="Thực thể được nhắc nhiều nhất"
      className="rounded-xl border border-border bg-card p-5"
    >
      <div className="mb-3 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Flame aria-hidden="true" className="size-4 text-chart-5" />
          <h2 className="font-editorial text-[17px] leading-snug font-semibold text-foreground">
            Thực thể nổi bật
          </h2>
        </div>
        <span className="text-[11px] text-muted-foreground">Nhấn để lọc</span>
      </div>

      <div className="flex flex-col divide-y divide-border/70">
        {entities.map((ent, index) => {
          const selected =
            effectiveEntity !== undefined &&
            effectiveEntity.toLowerCase() === ent.canonical_name.toLowerCase();
          return (
            <button
              key={ent.normalized_key}
              type="button"
              aria-pressed={selected}
              title={`Lọc theo ${ent.canonical_name} (${ent.article_count} bài · ${getSentimentLabelVi(ent.dominant_sentiment)})`}
              onClick={() =>
                navigateWithFilters({
                  entity: selected ? null : ent.canonical_name,
                })
              }
              className={cn(
                "group flex w-full min-h-10 cursor-pointer items-center justify-between gap-3 py-2.5 text-left transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                selected
                  ? "text-primary"
                  : "text-foreground hover:text-primary"
              )}
            >
              <div className="flex min-w-0 items-center gap-2.5">
                <span className="w-5 shrink-0 font-mono text-[11px] text-muted-foreground tabular-nums">
                  {String(index + 1).padStart(2, "0")}
                </span>
                <span
                  className={cn(
                    "truncate text-[13.5px] font-medium",
                    selected && "font-semibold text-primary"
                  )}
                >
                  {ent.canonical_name}
                </span>
              </div>

              <div className="flex shrink-0 items-center gap-2.5">
                <span
                  className={cn(
                    "text-[11px] font-medium",
                    getSentimentTextClass(ent.dominant_sentiment)
                  )}
                >
                  {getSentimentLabelVi(ent.dominant_sentiment)}
                </span>
                <span
                  className={cn(
                    "min-w-7 rounded-md px-1.5 py-0.5 text-right font-mono text-xs font-semibold tabular-nums",
                    selected
                      ? "bg-primary/14 text-primary"
                      : "bg-muted/70 text-foreground"
                  )}
                >
                  {ent.article_count}
                </span>
              </div>
            </button>
          );
        })}
      </div>
    </section>
  );
}
