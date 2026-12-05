import { BarChart3, ChevronDown } from "lucide-react";
import { SentimentTrendChart } from "@/components/analytics/sentiment-trend-chart";
import { TrendingEntitiesStrip } from "@/components/analytics/trending-entities-strip";
import { formatNumberVi, getTopicLabelVi } from "@/lib/formatters";
import type { PulseAnalyticsResponse } from "@/lib/schemas";

export type PulseWidgetSummary = Pick<
  PulseAnalyticsResponse,
  | "window_hours"
  | "window_days"
  | "total_articles"
  | "fastest_growing_topic"
  | "vi_breakdown"
  | "en_breakdown"
  | "sentiment_divergence_pct"
  | "hourly_series"
  | "daily_series"
  | "top_entities"
>;

function PulseAnalyticsBody({
  pulse,
  idPrefix,
}: {
  pulse: PulseWidgetSummary;
  idPrefix: string;
}) {
  const windowLabel =
    pulse.window_hours <= 6
      ? "6 giờ qua"
      : pulse.window_hours <= 24
        ? "24 giờ qua"
        : `${pulse.window_days} ngày qua`;

  return (
    <div className="flex flex-col gap-4">
      <div className="grid grid-cols-3 gap-2 rounded-lg border border-border/70 bg-muted/35 p-3">
        <div className="flex flex-col gap-0.5">
          <span className="text-[11px] text-muted-foreground">Việt Nam</span>
          <span className="font-mono text-base font-semibold text-source-vi tabular-nums">
            {formatNumberVi(pulse.vi_breakdown.total_articles)}
          </span>
        </div>
        <div className="flex flex-col gap-0.5 border-x border-border/70 px-2.5">
          <span className="text-[11px] text-muted-foreground">Quốc tế</span>
          <span className="font-mono text-base font-semibold text-source-en tabular-nums">
            {formatNumberVi(pulse.en_breakdown.total_articles)}
          </span>
        </div>
        <div className="flex flex-col gap-0.5 pl-1">
          <span className="text-[11px] text-muted-foreground">Độ lệch</span>
          <span className="font-mono text-base font-semibold text-foreground tabular-nums">
            {pulse.sentiment_divergence_pct.toFixed(1)}%
          </span>
        </div>
      </div>

      {pulse.fastest_growing_topic ? (
        <div className="flex items-center justify-between text-xs">
          <span className="text-muted-foreground">Chủ đề sôi động nhất</span>
          <span className="font-medium text-foreground">
            {getTopicLabelVi(pulse.fastest_growing_topic)}
          </span>
        </div>
      ) : null}

      <div className="flex flex-col gap-3 border-t border-border/70 pt-3.5 text-xs">
        <div className="flex flex-col gap-1.5">
          <div className="flex items-center justify-between">
            <span className="font-medium text-source-vi">Báo chí Việt Nam</span>
            <span className="font-mono text-[11px] text-muted-foreground tabular-nums">
              +{pulse.vi_breakdown.positive_pct.toFixed(0)}% / -
              {pulse.vi_breakdown.negative_pct.toFixed(0)}%
            </span>
          </div>
          <div className="flex h-1.5 w-full overflow-hidden rounded-full bg-muted">
            <div
              style={{ width: `${pulse.vi_breakdown.positive_pct}%` }}
              className="bg-sentiment-positive"
            />
            <div
              style={{ width: `${pulse.vi_breakdown.neutral_pct}%` }}
              className="bg-sentiment-neutral/45"
            />
            <div
              style={{ width: `${pulse.vi_breakdown.negative_pct}%` }}
              className="bg-sentiment-negative"
            />
          </div>
        </div>

        <div className="flex flex-col gap-1.5">
          <div className="flex items-center justify-between">
            <span className="font-medium text-source-en">Báo chí Quốc tế</span>
            <span className="font-mono text-[11px] text-muted-foreground tabular-nums">
              +{pulse.en_breakdown.positive_pct.toFixed(0)}% / -
              {pulse.en_breakdown.negative_pct.toFixed(0)}%
            </span>
          </div>
          <div className="flex h-1.5 w-full overflow-hidden rounded-full bg-muted">
            <div
              style={{ width: `${pulse.en_breakdown.positive_pct}%` }}
              className="bg-sentiment-positive"
            />
            <div
              style={{ width: `${pulse.en_breakdown.neutral_pct}%` }}
              className="bg-sentiment-neutral/45"
            />
            <div
              style={{ width: `${pulse.en_breakdown.negative_pct}%` }}
              className="bg-sentiment-negative"
            />
          </div>
        </div>
      </div>

      <div className="flex flex-col gap-2 border-t border-border/70 pt-3.5">
        <div className="flex items-center justify-between text-xs">
          <span className="font-medium text-foreground">
            Nhịp độ tin ({windowLabel})
          </span>
          <div className="flex items-center gap-2.5 font-mono text-[11px]">
            <span className="flex items-center gap-1 text-source-en">
              <span
                aria-hidden="true"
                className="size-1.5 rounded-full bg-source-en"
              />
              EN
            </span>
            <span className="flex items-center gap-1 text-source-vi">
              <span
                aria-hidden="true"
                className="size-1.5 rounded-full bg-source-vi"
              />
              VI
            </span>
          </div>
        </div>
        <SentimentTrendChart
          hourlySeries={pulse.hourly_series}
          dailySeries={pulse.daily_series}
          windowHours={pulse.window_hours}
          idPrefix={idPrefix}
          heightClass="h-[148px]"
        />
      </div>
    </div>
  );
}

export function CrossLingualPulseWidget({
  pulse,
  activeEntity,
  autoWidenedFrom24h = false,
  layout = "rail",
}: {
  pulse: PulseWidgetSummary;
  activeEntity?: string;
  autoWidenedFrom24h?: boolean;
  layout?: "rail" | "collapsible";
}) {
  const windowLabel =
    pulse.window_hours <= 6
      ? "6 giờ qua"
      : pulse.window_hours <= 24
        ? "24 giờ qua"
        : `${pulse.window_days} ngày qua`;

  const topEntities = pulse.top_entities.slice(0, 6);

  if (layout === "collapsible") {
    return (
      <section
        aria-label="Tổng quan nhanh xu hướng tin tức"
        className="flex flex-col gap-3"
      >
        <details className="group rounded-xl border border-border bg-card">
          <summary className="flex min-h-12 cursor-pointer list-none items-center justify-between gap-3 px-4 py-3 text-sm transition-colors hover:bg-muted/35 focus-visible:outline-2 focus-visible:outline-ring [&::-webkit-details-marker]:hidden">
            <div className="flex min-w-0 items-center gap-2">
              <BarChart3
                aria-hidden="true"
                className="size-4 shrink-0 text-primary"
              />
              <span className="truncate font-medium text-foreground">
                Nhịp đập đa ngữ
              </span>
              <span className="shrink-0 font-mono text-xs text-muted-foreground tabular-nums">
                ({windowLabel})
              </span>
            </div>

            <span className="inline-flex min-h-10 shrink-0 items-center gap-1 text-xs font-medium text-primary">
              <span className="group-open:hidden">Xem biểu đồ</span>
              <span className="hidden group-open:inline">Thu gọn</span>
              <ChevronDown
                aria-hidden="true"
                className="size-3.5 transition-transform duration-150 group-open:rotate-180"
              />
            </span>
          </summary>

          <div className="border-t border-border p-4">
            <PulseAnalyticsBody pulse={pulse} idPrefix="pulse-mobile" />
          </div>
        </details>

        <TrendingEntitiesStrip
          entities={topEntities}
          activeEntity={activeEntity}
          variant="compact"
        />
      </section>
    );
  }

  return (
    <div className="flex flex-col gap-5">
      <section
        aria-label="Tổng quan nhanh xu hướng tin tức"
        className="rounded-xl border border-border bg-card p-5"
      >
        <div className="mb-4 flex items-baseline justify-between gap-2">
          <h2 className="font-editorial text-[17px] leading-snug font-semibold text-foreground">
            Nhịp đập đa ngữ
          </h2>
          <span className="font-mono text-[11px] text-muted-foreground tabular-nums">
            {windowLabel}
            {autoWidenedFrom24h ? " · mở rộng" : ""}
          </span>
        </div>

        <PulseAnalyticsBody pulse={pulse} idPrefix="pulse-rail" />
      </section>

      <TrendingEntitiesStrip
        entities={topEntities}
        activeEntity={activeEntity}
        variant="ranked"
      />
    </div>
  );
}
