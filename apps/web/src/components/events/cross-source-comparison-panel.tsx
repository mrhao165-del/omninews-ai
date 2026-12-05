import Link from "next/link";
import { Clock, Scale, Sparkles, Tag } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardFooter,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Separator } from "@/components/ui/separator";
import { formatLagMinutes } from "@/lib/formatters";
import type {
  EventClusterDetailResponse,
  LangSentimentBreakdown,
} from "@/lib/schemas";

function SentimentBreakdownRow({
  title,
  breakdown,
  accentClass,
}: {
  title: string;
  breakdown: LangSentimentBreakdown;
  accentClass: string;
}) {
  return (
    <div className="flex flex-col gap-1.5">
      <div className="flex items-center justify-between text-xs">
        <span className={`font-semibold ${accentClass}`}>{title}</span>
        <span className="font-mono text-muted-foreground tabular-nums">
          {breakdown.total_articles} bài
        </span>
      </div>

      <div className="flex h-1.5 w-full overflow-hidden rounded-full bg-muted">
        <div
          style={{ width: `${breakdown.positive_pct}%` }}
          className="bg-sentiment-positive"
        />
        <div
          style={{ width: `${breakdown.neutral_pct}%` }}
          className="bg-sentiment-neutral/50"
        />
        <div
          style={{ width: `${breakdown.negative_pct}%` }}
          className="bg-sentiment-negative"
        />
      </div>
      <div className="flex items-center justify-between font-mono text-[11px] text-muted-foreground tabular-nums">
        <span className="text-sentiment-positive">
          Tích cực {breakdown.positive_pct.toFixed(0)}%
        </span>
        <span>Trung lập {breakdown.neutral_pct.toFixed(0)}%</span>
        <span className="text-sentiment-negative">
          Tiêu cực {breakdown.negative_pct.toFixed(0)}%
        </span>
      </div>
    </div>
  );
}

export function CrossSourceComparisonPanel({
  detail,
}: {
  detail: EventClusterDetailResponse;
}) {
  const { cluster, comparison } = detail;
  const hasEn = comparison.en_breakdown.total_articles > 0;
  const hasVi = comparison.vi_breakdown.total_articles > 0;
  const isBilingual = hasEn && hasVi;
  const lagText = formatLagMinutes(comparison.lag_minutes_between_en_and_vi);

  const cleanTitle = cluster.canonical_title_vi
    .replace(/^\[Quốc tế\]\s*/i, "")
    .trim();
  const aiQuery = `Tóm tắt chi tiết sự kiện "${cleanTitle}" và phân tích các điểm đáng chú ý nhất.`;
  const copilotHref = `/research?cluster_id=${encodeURIComponent(cluster.cluster_id)}&q=${encodeURIComponent(aiQuery)}`;

  return (
    <aside
      aria-label="So sánh góc nhìn đa nguồn"
      className="flex flex-col gap-4 lg:sticky lg:top-20"
    >
      <Card>
        <CardHeader>
          <CardTitle className="font-editorial flex items-center gap-2 text-[18px] leading-snug font-semibold">
            <Scale aria-hidden="true" className="size-4 text-primary" />
            So sánh góc nhìn
          </CardTitle>
          <CardDescription>
            {isBilingual
              ? "Đánh giá sắc thái giữa báo chí Việt Nam và quốc tế"
              : "Tóm tắt sắc thái nguồn tin hiện có cho sự kiện này"}
          </CardDescription>
        </CardHeader>

        <CardContent className="flex flex-col gap-4">
          {isBilingual ? (
            <div className="flex items-center justify-between rounded-lg bg-muted/40 px-3.5 py-2.5">
              <span className="text-xs text-muted-foreground">
                Mức chênh lệch sắc thái
              </span>
              <span className="font-mono text-lg font-bold text-foreground tabular-nums">
                {comparison.sentiment_divergence_pct.toFixed(1)}%
              </span>
            </div>
          ) : null}

          {hasEn ? (
            <SentimentBreakdownRow
              title="Báo chí Quốc tế"
              breakdown={comparison.en_breakdown}
              accentClass="text-source-en"
            />
          ) : null}

          {hasVi ? (
            <SentimentBreakdownRow
              title="Báo chí Việt Nam"
              breakdown={comparison.vi_breakdown}
              accentClass="text-source-vi"
            />
          ) : null}

          {!isBilingual ? (
            <p className="rounded-lg bg-muted/35 p-3 text-xs leading-relaxed text-muted-foreground">
              {hasEn
                ? "Sự kiện này hiện mới được báo chí Quốc tế đưa tin; chưa ghi nhận bài viết tương ứng từ báo chí Việt Nam."
                : "Sự kiện này hiện mới được báo chí Việt Nam đưa tin; chưa ghi nhận bài viết tương ứng từ báo chí Quốc tế."}
            </p>
          ) : lagText && comparison.earliest_source ? (
            <>
              <Separator />
              <div className="flex flex-col gap-1.5 text-xs">
                <div className="flex items-center gap-1.5 font-medium text-foreground">
                  <Clock aria-hidden="true" className="size-3.5 text-primary" />
                  <span>Thời gian lan truyền</span>
                </div>
                <p className="leading-relaxed text-muted-foreground">
                  <strong className="text-foreground">
                    {comparison.earliest_source}
                  </strong>{" "}
                  ({comparison.earliest_lang === "en" ? "Quốc tế" : "Việt Nam"})
                  đưa tin sớm hơn{" "}
                  <strong className="font-mono text-foreground tabular-nums">
                    {lagText}
                  </strong>
                  .
                </p>
              </div>
            </>
          ) : null}

          {comparison.shared_entities.length > 0 ? (
            <>
              <Separator />
              <div className="flex flex-col gap-2">
                <div className="flex items-center gap-1.5 text-xs font-medium text-foreground">
                  <Tag
                    aria-hidden="true"
                    className="size-3.5 text-source-bilingual"
                  />
                  <span>Thực thể cùng xuất hiện</span>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {comparison.shared_entities.map((ent) => (
                    <Badge
                      key={ent.normalized_key}
                      variant="secondary"
                      className="max-lg:min-h-10 max-lg:px-3"
                      asChild
                    >
                      <Link
                        href={`/?entity=${encodeURIComponent(ent.canonical_name)}`}
                      >
                        {ent.canonical_name}
                      </Link>
                    </Badge>
                  ))}
                </div>
              </div>
            </>
          ) : null}
        </CardContent>

        <CardFooter>
          <Button className="min-h-10 w-full" asChild>
            <Link href={copilotHref}>
              <Sparkles data-icon="inline-start" aria-hidden="true" />
              Hỏi Trợ lý AI về sự kiện này
            </Link>
          </Button>
        </CardFooter>
      </Card>
    </aside>
  );
}
