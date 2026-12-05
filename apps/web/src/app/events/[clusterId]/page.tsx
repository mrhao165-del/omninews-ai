import Link from "next/link";
import { notFound } from "next/navigation";
import { AlertTriangle, ArrowLeft, Clock } from "lucide-react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { ArticleTimeline } from "@/components/events/article-timeline";
import { CrossSourceComparisonPanel } from "@/components/events/cross-source-comparison-panel";
import { LangCoverageBadge } from "@/components/shared/domain-badges";
import { RetryRouteButton } from "@/components/shared/retry-route-button";
import { ApiHttpError, getEventClusterDetail } from "@/lib/api-client";
import { formatVietnamDateTime, getTopicLabelVi } from "@/lib/formatters";
import type { EventClusterDetailResponse } from "@/lib/schemas";

export const dynamic = "force-dynamic";

function cleanTitle(raw: string): string {
  return raw.replace(/^\[Quốc tế\]\s*/i, "").trim();
}

export default async function EventDetailPage({
  params,
}: {
  params: Promise<{ clusterId: string }>;
}) {
  const { clusterId } = await params;

  let detail: EventClusterDetailResponse | null = null;
  let errorMessage: string | null = null;

  try {
    detail = await getEventClusterDetail(clusterId);
  } catch (err: unknown) {
    if (
      err instanceof ApiHttpError &&
      (err.status === 404 || err.status === 422)
    ) {
      notFound();
    }
    errorMessage =
      err instanceof Error
        ? err.message
        : "Không thể tải chi tiết sự kiện từ máy chủ dữ liệu.";
  }

  if (errorMessage || !detail) {
    return (
      <div className="container-editorial flex flex-col gap-6 py-6 lg:py-8">
        <Link
          href="/"
          className="inline-flex min-h-10 w-fit items-center gap-1.5 text-sm font-medium text-muted-foreground transition-colors hover:text-foreground lg:min-h-0"
        >
          <ArrowLeft aria-hidden="true" className="size-4" />
          Quay lại danh sách tin
        </Link>

        <h1 className="font-editorial text-2xl font-semibold text-foreground">
          Chi tiết cụm sự kiện đa nguồn
        </h1>

        <Alert variant="destructive">
          <AlertTriangle aria-hidden="true" />
          <AlertTitle>Không thể tải chi tiết sự kiện</AlertTitle>
          <AlertDescription className="flex flex-wrap items-center justify-between gap-3">
            <span>{errorMessage}</span>
            <RetryRouteButton />
          </AlertDescription>
        </Alert>
      </div>
    );
  }

  const { cluster, articles, comparison } = detail;
  const displayTitle = cleanTitle(cluster.canonical_title_vi);

  return (
    <div className="container-editorial flex flex-col gap-6 py-6 lg:py-8">
      <div className="flex flex-col gap-3 border-b border-border pb-6">
        <Link
          href="/"
          className="inline-flex min-h-10 w-fit items-center gap-1.5 text-sm font-medium text-muted-foreground transition-colors hover:text-foreground focus-visible:underline lg:min-h-0"
        >
          <ArrowLeft aria-hidden="true" className="size-4" />
          Quay lại danh sách tin
        </Link>

        <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 text-xs">
          <LangCoverageBadge coverage={cluster.lang_coverage} />
          <span className="font-medium text-muted-foreground">
            {getTopicLabelVi(cluster.primary_topic)}
          </span>
          <span className="inline-flex items-center gap-1 font-mono text-[11.5px] text-muted-foreground tabular-nums">
            <Clock aria-hidden="true" className="size-3.5" />
            Cập nhật {formatVietnamDateTime(cluster.last_updated_at)}
          </span>
        </div>

        <h1 className="font-editorial max-w-4xl text-[26px] leading-[1.24] font-semibold text-foreground sm:text-[34px]">
          {displayTitle}
        </h1>

        {cluster.summary_vi ? (
          <p className="max-w-[68ch] text-[15px] leading-[1.7] text-muted-foreground">
            {cluster.summary_vi}
          </p>
        ) : null}
      </div>

      <div className="grid grid-cols-1 items-start gap-8 lg:grid-cols-12">
        <div className="min-w-0 lg:col-span-8">
          <ArticleTimeline
            articles={articles}
            earliestSource={comparison.earliest_source}
          />
        </div>
        <div className="min-w-0 lg:col-span-4">
          <CrossSourceComparisonPanel detail={detail} />
        </div>
      </div>
    </div>
  );
}
