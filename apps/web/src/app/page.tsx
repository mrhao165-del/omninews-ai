import Link from "next/link";
import { AlertTriangle, ChevronLeft, ChevronRight, Newspaper } from "lucide-react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import {
  Empty,
  EmptyContent,
  EmptyDescription,
  EmptyHeader,
  EmptyMedia,
  EmptyTitle,
} from "@/components/ui/empty";
import { CrossLingualPulseWidget } from "@/components/analytics/cross-lingual-pulse-widget";
import { EventClusterCard } from "@/components/feed/event-cluster-card";
import {
  FeedNavigationProvider,
  FeedTransitionContainer,
} from "@/components/feed/feed-navigation-context";
import { StickyFilterBar } from "@/components/feed/sticky-filter-bar";
import { RetryRouteButton } from "@/components/shared/retry-route-button";
import { getEventsList, getPulseAnalytics } from "@/lib/api-client";
import { formatNumberVi } from "@/lib/formatters";
import {
  LangCoverageSchema,
  SentimentLabelSchema,
  TopicSlugSchema,
  type EventClusterSummary,
  type EventListResponse,
  type LangCoverage,
  type PulseAnalyticsResponse,
  type SentimentLabel,
  type TopicSlug,
} from "@/lib/schemas";

export const dynamic = "force-dynamic";

function firstParam(val: string | string[] | undefined): string | undefined {
  if (Array.isArray(val)) return val[0];
  return val;
}

function buildPageHref(
  rawSearch: Record<string, string | string[] | undefined>,
  targetPage: number,
  effectiveHours: 6 | 24 | 168,
  autoWidenedFrom24h: boolean
): string {
  const qs = new URLSearchParams();
  for (const [k, v] of Object.entries(rawSearch)) {
    const first = firstParam(v);
    if (first && k !== "page") {
      qs.set(k, first);
    }
  }
  if (autoWidenedFrom24h && effectiveHours === 168 && !qs.has("hours")) {
    qs.set("hours", "168");
  }
  qs.set("page", String(targetPage));
  return `/?${qs.toString()}`;
}

function trimClusterForCard(
  cluster: EventClusterSummary,
  maxSummaryLen: number
): EventClusterSummary {
  return {
    ...cluster,
    sources: cluster.sources.slice(0, 6),
    top_entities: cluster.top_entities.slice(0, 4),
    summary_vi:
      cluster.summary_vi && cluster.summary_vi.length > maxSummaryLen
        ? `${cluster.summary_vi.slice(0, maxSummaryLen - 3)}…`
        : cluster.summary_vi,
  };
}

function EventFeedContent({
  events,
  eventsError,
  rawSearch,
  effectiveHours,
  autoWidenedFrom24h,
  showLeadStory,
}: {
  events: EventListResponse | null;
  eventsError: string | null;
  rawSearch: Record<string, string | string[] | undefined>;
  effectiveHours: 6 | 24 | 168;
  autoWidenedFrom24h: boolean;
  showLeadStory: boolean;
}) {
  if (eventsError || !events) {
    return (
      <Alert variant="destructive">
        <AlertTriangle aria-hidden="true" />
        <AlertTitle>Không thể tải danh sách tin tức</AlertTitle>
        <AlertDescription className="flex flex-wrap items-center justify-between gap-3">
          <span>
            {eventsError ?? "Không thể kết nối máy chủ dữ liệu."} Vui lòng kiểm
            tra kết nối API và thử lại.
          </span>
          <RetryRouteButton />
        </AlertDescription>
      </Alert>
    );
  }

  if (events.items.length === 0) {
    return (
      <Empty className="border border-border bg-card py-12">
        <EmptyHeader>
          <EmptyMedia variant="icon">
            <Newspaper aria-hidden="true" />
          </EmptyMedia>
          <EmptyTitle>Không tìm thấy sự kiện phù hợp</EmptyTitle>
          <EmptyDescription>
            Thử mở rộng khung thời gian sang 7 ngày hoặc xóa bớt bộ lọc để xem
            tất cả bản tin mới nhất.
          </EmptyDescription>
        </EmptyHeader>
        <EmptyContent>
          <Button variant="outline" className="max-lg:min-h-10" asChild>
            <Link href="/" prefetch={false}>
              Xem toàn bộ tin tức
            </Link>
          </Button>
        </EmptyContent>
      </Empty>
    );
  }

  const useEditorialRhythm = showLeadStory && events.items.length >= 2;

  return (
    <section
      aria-label="Danh sách sự kiện nổi bật"
      className="flex flex-col gap-5"
    >
      <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
        {events.items.map((cluster, index) => {
          const isLead = useEditorialRhythm && index === 0;
          const isClosingFeature =
            useEditorialRhythm &&
            events.items.length % 2 === 0 &&
            index === events.items.length - 1;
          return (
            <EventClusterCard
              key={cluster.cluster_id}
              variant={isLead ? "lead" : "standard"}
              className={
                isLead || isClosingFeature ? "md:col-span-2" : undefined
              }
              cluster={trimClusterForCard(cluster, isLead ? 240 : 170)}
            />
          );
        })}
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-border pt-4">
        <span className="text-xs text-muted-foreground">
          Hiển thị{" "}
          <strong className="font-mono font-medium text-foreground tabular-nums">
            {formatNumberVi(events.items.length)}
          </strong>{" "}
          /{" "}
          <strong className="font-mono font-medium text-foreground tabular-nums">
            {formatNumberVi(events.total)}
          </strong>{" "}
          sự kiện · Trang{" "}
          <span className="font-mono text-foreground tabular-nums">
            {events.page}
          </span>
        </span>

        {events.page > 1 || events.has_next ? (
          <div className="flex items-center gap-2">
            {events.page > 1 ? (
              <Button
                variant="outline"
                size="sm"
                className="max-lg:min-h-10"
                asChild
              >
                <Link
                  href={buildPageHref(
                    rawSearch,
                    events.page - 1,
                    effectiveHours,
                    autoWidenedFrom24h
                  )}
                  prefetch={false}
                >
                  <ChevronLeft data-icon="inline-start" aria-hidden="true" />
                  Trang trước
                </Link>
              </Button>
            ) : null}

            {events.has_next ? (
              <Button
                variant="outline"
                size="sm"
                className="max-lg:min-h-10"
                asChild
              >
                <Link
                  href={buildPageHref(
                    rawSearch,
                    events.page + 1,
                    effectiveHours,
                    autoWidenedFrom24h
                  )}
                  prefetch={false}
                >
                  Trang tiếp theo
                  <ChevronRight data-icon="inline-end" aria-hidden="true" />
                </Link>
              </Button>
            ) : null}
          </div>
        ) : null}
      </div>
    </section>
  );
}

export default async function BilingualPulseFeedPage({
  searchParams,
}: {
  searchParams: Promise<Record<string, string | string[] | undefined>>;
}) {
  const resolvedSearch = await searchParams;

  const topicParsed = TopicSlugSchema.safeParse(firstParam(resolvedSearch.topic));
  const topic: TopicSlug | undefined = topicParsed.success
    ? topicParsed.data
    : undefined;

  const rawCov = firstParam(resolvedSearch.lang_coverage);
  const covParsed = LangCoverageSchema.safeParse(rawCov);
  const langCoverage: LangCoverage | "all" = covParsed.success
    ? covParsed.data
    : "all";

  const sentParsed = SentimentLabelSchema.safeParse(
    firstParam(resolvedSearch.sentiment)
  );
  const sentiment: SentimentLabel | undefined = sentParsed.success
    ? sentParsed.data
    : undefined;

  const entity = firstParam(resolvedSearch.entity)?.trim() || undefined;
  const q = firstParam(resolvedSearch.q)?.trim() || "";

  const explicitHoursStr = firstParam(resolvedSearch.hours);
  const parsedExplicitHours = explicitHoursStr
    ? Number.parseInt(explicitHoursStr, 10)
    : Number.NaN;
  const hasExplicitHours =
    parsedExplicitHours === 6 ||
    parsedExplicitHours === 24 ||
    parsedExplicitHours === 168;

  let effectiveHours: 6 | 24 | 168 = hasExplicitHours
    ? parsedExplicitHours
    : 24;
  let autoWidenedFrom24h = false;

  const rawPage = Number.parseInt(firstParam(resolvedSearch.page) ?? "1", 10);
  const page = Number.isFinite(rawPage) && rawPage >= 1 ? rawPage : 1;

  const currentSearch: Record<string, string> = {};
  for (const [k, v] of Object.entries(resolvedSearch)) {
    const val = firstParam(v);
    if (val) currentSearch[k] = val;
  }
  const currentQueryString = new URLSearchParams(currentSearch).toString();

  let pulse: PulseAnalyticsResponse | null = null;
  let pulseError: string | null = null;
  let events: EventListResponse | null = null;
  let eventsError: string | null = null;

  const [pulseSettled, eventsSettled] = await Promise.allSettled([
    getPulseAnalytics({ hours: effectiveHours, topic, entity }),
    getEventsList({
      page,
      page_size: 6,
      topic,
      lang_coverage: langCoverage,
      sentiment,
      entity,
      hours: effectiveHours,
      q: q || undefined,
    }),
  ]);

  if (pulseSettled.status === "fulfilled") {
    pulse = pulseSettled.value;
  } else {
    pulseError =
      pulseSettled.reason instanceof Error
        ? pulseSettled.reason.message
        : "Không thể tải số liệu tổng quan.";
  }

  if (eventsSettled.status === "fulfilled") {
    events = eventsSettled.value;
  } else {
    eventsError =
      eventsSettled.reason instanceof Error
        ? eventsSettled.reason.message
        : "Không thể tải danh sách tin tức.";
  }

  if (
    !hasExplicitHours &&
    pulse &&
    pulse.total_articles === 0 &&
    (!events || events.items.length === 0)
  ) {
    const [widenedPulseRes, widenedEventsRes] = await Promise.allSettled([
      getPulseAnalytics({ hours: 168, topic, entity }),
      getEventsList({
        page,
        page_size: 6,
        topic,
        lang_coverage: langCoverage,
        sentiment,
        entity,
        hours: 168,
        q: q || undefined,
      }),
    ]);

    if (
      widenedPulseRes.status === "fulfilled" &&
      widenedPulseRes.value.total_articles > 0
    ) {
      pulse = widenedPulseRes.value;
      effectiveHours = 168;
      autoWidenedFrom24h = true;
      if (widenedEventsRes.status === "fulfilled") {
        events = widenedEventsRes.value;
        eventsError = null;
      }
    }
  }

  const pulseSummary = pulse
    ? {
        window_hours: pulse.window_hours,
        window_days: pulse.window_days,
        total_articles: pulse.total_articles,
        fastest_growing_topic: pulse.fastest_growing_topic,
        vi_breakdown: pulse.vi_breakdown,
        en_breakdown: pulse.en_breakdown,
        sentiment_divergence_pct: pulse.sentiment_divergence_pct,
        hourly_series: pulse.window_hours <= 48 ? pulse.hourly_series : [],
        daily_series: pulse.daily_series,
        top_entities: pulse.top_entities.slice(0, 6),
      }
    : null;

  const isDefaultFirstPage =
    page === 1 &&
    !topic &&
    !entity &&
    !q &&
    langCoverage === "all" &&
    !sentiment;

  return (
    <div className="container-editorial flex flex-col gap-6 py-6 lg:py-8">
      <FeedNavigationProvider
        currentQueryString={currentQueryString}
        effectiveHours={effectiveHours}
        autoWidenedFrom24h={autoWidenedFrom24h}
      >
        <StickyFilterBar
          heading={
            <div className="flex flex-col gap-1">
              <h1 className="font-editorial text-[26px] leading-[1.2] font-semibold text-foreground sm:text-[32px]">
                Tin tức Việt Nam &amp; Quốc tế
              </h1>
              <p className="text-[13.5px] leading-[1.6] text-muted-foreground">
                Tổng hợp sự kiện nổi bật và đối chiếu góc nhìn giữa báo chí
                trong nước với quốc tế.
              </p>
            </div>
          }
          initial={{
            topic,
            lang_coverage: langCoverage,
            sentiment,
            entity,
            hours: String(effectiveHours),
            hasExplicitHours,
            q,
            queryString: currentQueryString,
          }}
        />

        {pulseSummary ? (
          <div className="lg:hidden">
            <CrossLingualPulseWidget
              pulse={pulseSummary}
              activeEntity={entity}
              autoWidenedFrom24h={autoWidenedFrom24h}
              layout="collapsible"
            />
          </div>
        ) : null}

        <div className="grid grid-cols-1 items-start gap-8 lg:grid-cols-12">
          <div className="min-w-0 lg:col-span-8">
            <FeedTransitionContainer>
              <EventFeedContent
                events={events}
                eventsError={eventsError}
                rawSearch={resolvedSearch}
                effectiveHours={effectiveHours}
                autoWidenedFrom24h={autoWidenedFrom24h}
                showLeadStory={isDefaultFirstPage}
              />
            </FeedTransitionContainer>
          </div>

          <aside
            aria-label="Phân tích nhanh và thực thể nổi bật"
            className="hidden lg:sticky lg:top-20 lg:col-span-4 lg:flex lg:flex-col lg:gap-5"
          >
            {pulseSummary ? (
              <CrossLingualPulseWidget
                pulse={pulseSummary}
                activeEntity={entity}
                autoWidenedFrom24h={autoWidenedFrom24h}
                layout="rail"
              />
            ) : (
              <Alert variant="destructive">
                <AlertTriangle aria-hidden="true" />
                <AlertTitle>Chưa thể tải số liệu tổng quan</AlertTitle>
                <AlertDescription className="flex flex-wrap items-center justify-between gap-3">
                  <span>{pulseError}</span>
                  <RetryRouteButton />
                </AlertDescription>
              </Alert>
            )}
          </aside>
        </div>
      </FeedNavigationProvider>
    </div>
  );
}
