"use client";

import * as React from "react";
import {
  FilterX,
  Layers,
  Loader2,
  Newspaper,
  Search,
  SlidersHorizontal,
  X,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { Separator } from "@/components/ui/separator";
import { useFeedNavigation } from "@/components/feed/feed-navigation-context";
import type { FeedViewMode } from "@/lib/schemas";
import { cn } from "@/lib/utils";

export interface FeedFilterValues {
  view: FeedViewMode;
  topic?: string;
  lang: "all" | "vi" | "en";
  lang_coverage: "all" | "bilingual" | "en_only" | "vi_only";
  sentiment?: string;
  entity?: string;
  hours: string;
  q: string;
  queryString: string;
}

const TOPIC_OPTIONS: ReadonlyArray<{ value: string; label: string }> = [
  { value: "all", label: "Tất cả" },
  { value: "tech_ai", label: "Công nghệ & AI" },
  { value: "finance_macro", label: "Tài chính" },
  { value: "business", label: "Kinh doanh" },
  { value: "world", label: "Quốc tế" },
];

const ARTICLE_LANG_OPTIONS: ReadonlyArray<{ value: string; label: string }> = [
  { value: "all", label: "Mọi ngôn ngữ" },
  { value: "vi", label: "Tiếng Việt (VI)" },
  { value: "en", label: "Quốc tế (EN)" },
];

const COVERAGE_OPTIONS: ReadonlyArray<{ value: string; label: string }> = [
  { value: "all", label: "Mọi nguồn" },
  { value: "bilingual", label: "Song ngữ Việt + Quốc tế" },
  { value: "en_only", label: "Chỉ báo Quốc tế" },
  { value: "vi_only", label: "Chỉ báo Việt Nam" },
];

const SENTIMENT_OPTIONS: ReadonlyArray<{ value: string; label: string }> = [
  { value: "all", label: "Mọi sắc thái" },
  { value: "positive", label: "Tích cực" },
  { value: "neutral", label: "Trung lập" },
  { value: "negative", label: "Tiêu cực" },
];

const HOURS_OPTIONS: ReadonlyArray<{ value: string; label: string }> = [
  { value: "6", label: "6 giờ qua" },
  { value: "24", label: "24 giờ qua" },
  { value: "168", label: "7 ngày qua" },
];

export function StickyFilterBar({
  heading,
  initial,
}: {
  heading?: React.ReactNode;
  initial: FeedFilterValues;
}) {
  const { isPending, pendingPatch, navigateWithFilters } = useFeedNavigation();
  const [searchText, setSearchText] = React.useState(initial.q);
  const [filtersOpen, setFiltersOpen] = React.useState(false);

  const debounceTimerRef = React.useRef<number | null>(null);

  const cancelPendingDebounce = React.useCallback(() => {
    if (debounceTimerRef.current !== null) {
      window.clearTimeout(debounceTimerRef.current);
      debounceTimerRef.current = null;
    }
  }, []);

  React.useEffect(() => cancelPendingDebounce, [cancelPendingDebounce]);

  React.useEffect(() => {
    cancelPendingDebounce();
    setSearchText(initial.q);
  }, [cancelPendingDebounce, initial.q]);

  const updateParams = React.useCallback(
    (patch: Record<string, string | null>) => {
      cancelPendingDebounce();
      navigateWithFilters(patch);
    },
    [cancelPendingDebounce, navigateWithFilters]
  );

  const handleSearchChange = (nextValue: string) => {
    setSearchText(nextValue);
    cancelPendingDebounce();
    debounceTimerRef.current = window.setTimeout(() => {
      debounceTimerRef.current = null;
      const trimmed = nextValue.trim();
      updateParams({ q: trimmed || null });
    }, 350);
  };

  const activeView: FeedViewMode =
    pendingPatch && "view" in pendingPatch
      ? pendingPatch.view === "events"
        ? "events"
        : "articles"
      : initial.view;

  const activeTopic =
    pendingPatch && "topic" in pendingPatch
      ? (pendingPatch.topic ?? "all")
      : (initial.topic ?? "all");

  const activeLang =
    pendingPatch && "lang" in pendingPatch
      ? (pendingPatch.lang ?? "all")
      : initial.lang;

  const activeCoverage =
    pendingPatch && "lang_coverage" in pendingPatch
      ? (pendingPatch.lang_coverage ?? "all")
      : initial.lang_coverage;

  const activeSentiment =
    pendingPatch && "sentiment" in pendingPatch
      ? (pendingPatch.sentiment ?? "all")
      : (initial.sentiment ?? "all");

  const activeHours =
    pendingPatch && "hours" in pendingPatch
      ? (pendingPatch.hours ?? "168")
      : initial.hours;

  const activeEntity =
    pendingPatch && "entity" in pendingPatch
      ? (pendingPatch.entity ?? undefined)
      : initial.entity;

  const handleSwitchView = (targetView: FeedViewMode) => {
    if (targetView === activeView) return;
    if (targetView === "articles") {
      // Preserve shared filters (hours, topic, sentiment, entity, q); clear event-only lang_coverage
      const mappedLang =
        activeCoverage === "vi_only"
          ? "vi"
          : activeCoverage === "en_only"
            ? "en"
            : null;
      updateParams({
        view: "articles",
        lang_coverage: null,
        lang: mappedLang,
      });
    } else {
      // Preserve shared filters; clear article-only lang (map vi/en -> vi_only/en_only cleanly)
      const mappedCoverage =
        activeLang === "vi"
          ? "vi_only"
          : activeLang === "en"
            ? "en_only"
            : null;
      updateParams({
        view: "events",
        lang: null,
        lang_coverage: mappedCoverage,
      });
    }
  };

  const isNonDefaultHours = activeHours !== "168";
  const activeLanguageFilterCount =
    activeView === "articles"
      ? activeLang !== "all"
        ? 1
        : 0
      : activeCoverage !== "all"
        ? 1
        : 0;

  const secondaryFilterCount =
    activeLanguageFilterCount +
    (activeSentiment !== "all" ? 1 : 0) +
    (isNonDefaultHours ? 1 : 0);

  const hasActiveFilters = Boolean(
    activeTopic !== "all" ||
      activeEntity ||
      initial.q ||
      secondaryFilterCount > 0
  );

  const handleReset = () => {
    cancelPendingDebounce();
    setSearchText("");
    setFiltersOpen(false);
    navigateWithFilters({}, { resetAll: true });
  };

  return (
    <section
      aria-label="Tìm kiếm và lọc tin tức"
      className="flex flex-col gap-4"
    >
      <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
        {heading ? <div className="min-w-0 flex-1">{heading}</div> : null}

        <div className="flex shrink-0 items-center gap-2">
          <div className="relative flex-1 lg:w-68">
            <Search
              aria-hidden="true"
              className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-muted-foreground"
            />
            <Input
              type="search"
              name="q"
              autoComplete="off"
              aria-label={
                activeView === "articles"
                  ? "Tìm kiếm bài báo theo từ khóa"
                  : "Tìm kiếm cụm sự kiện theo từ khóa"
              }
              placeholder={
                activeView === "articles"
                  ? "Tìm bài báo, chủ đề…"
                  : "Tìm sự kiện, chủ đề…"
              }
              value={searchText}
              onChange={(e) => handleSearchChange(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  updateParams({ q: searchText.trim() || null });
                }
              }}
              className="min-h-10 rounded-lg bg-card pl-9"
            />
          </div>

          <Popover open={filtersOpen} onOpenChange={setFiltersOpen}>
            <PopoverTrigger asChild>
              <Button
                type="button"
                variant="outline"
                className="min-h-10 shrink-0 gap-1.5 rounded-lg bg-card"
                aria-label="Mở bộ lọc nâng cao"
              >
                <SlidersHorizontal
                  data-icon="inline-start"
                  aria-hidden="true"
                />
                <span>Bộ lọc</span>
                {secondaryFilterCount > 0 ? (
                  <Badge
                    variant="secondary"
                    className="h-5 px-1.5 font-mono text-[11px] tabular-nums"
                  >
                    {secondaryFilterCount}
                  </Badge>
                ) : null}
              </Button>
            </PopoverTrigger>

            <PopoverContent
              align="end"
              className="w-80 max-w-[calc(100vw-2rem)] p-4"
            >
              <div className="flex flex-col gap-4 text-xs">
                <div className="flex items-center justify-between">
                  <span className="text-sm font-semibold text-foreground">
                    Lọc tin tức
                  </span>
                  {hasActiveFilters ? (
                    <Button
                      type="button"
                      variant="ghost"
                      size="sm"
                      className="h-8 text-xs text-muted-foreground"
                      onClick={handleReset}
                    >
                      Đặt lại
                    </Button>
                  ) : null}
                </div>

                {activeView === "articles" ? (
                  <div className="flex flex-col gap-1.5">
                    <span className="font-medium text-muted-foreground">
                      Ngôn ngữ bài báo
                    </span>
                    <div className="grid grid-cols-1 gap-1">
                      {ARTICLE_LANG_OPTIONS.map((opt) => {
                        const active = activeLang === opt.value;
                        return (
                          <button
                            key={opt.value}
                            type="button"
                            aria-pressed={active}
                            onClick={() =>
                              updateParams({
                                lang: opt.value === "all" ? null : opt.value,
                              })
                            }
                            className={cn(
                              "flex min-h-9 cursor-pointer items-center justify-between rounded-md px-2.5 text-left text-xs font-medium transition-colors",
                              active
                                ? "bg-primary/14 text-primary"
                                : "text-foreground hover:bg-muted"
                            )}
                          >
                            <span>{opt.label}</span>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                ) : (
                  <div className="flex flex-col gap-1.5">
                    <span className="font-medium text-muted-foreground">
                      Nguồn đưa tin
                    </span>
                    <div className="grid grid-cols-1 gap-1">
                      {COVERAGE_OPTIONS.map((opt) => {
                        const active = activeCoverage === opt.value;
                        return (
                          <button
                            key={opt.value}
                            type="button"
                            aria-pressed={active}
                            onClick={() =>
                              updateParams({
                                lang_coverage:
                                  opt.value === "all" ? null : opt.value,
                              })
                            }
                            className={cn(
                              "flex min-h-9 cursor-pointer items-center justify-between rounded-md px-2.5 text-left text-xs font-medium transition-colors",
                              active
                                ? "bg-primary/14 text-primary"
                                : "text-foreground hover:bg-muted"
                            )}
                          >
                            <span>{opt.label}</span>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}

                <Separator />

                <div className="flex flex-col gap-1.5">
                  <span className="font-medium text-muted-foreground">
                    Khung thời gian
                  </span>
                  <div className="grid grid-cols-3 gap-1.5">
                    {HOURS_OPTIONS.map((opt) => {
                      const active = activeHours === opt.value;
                      return (
                        <button
                          key={opt.value}
                          type="button"
                          aria-pressed={active}
                          onClick={() => updateParams({ hours: opt.value })}
                          className={cn(
                            "flex min-h-9 cursor-pointer items-center justify-center rounded-md border text-xs font-medium transition-colors",
                            active
                              ? "border-primary/40 bg-primary/14 text-primary"
                              : "border-border text-muted-foreground hover:bg-muted hover:text-foreground"
                          )}
                        >
                          {opt.label}
                        </button>
                      );
                    })}
                  </div>
                </div>

                <Separator />

                <div className="flex flex-col gap-1.5">
                  <span className="font-medium text-muted-foreground">
                    Sắc thái cảm xúc
                  </span>
                  <div className="grid grid-cols-2 gap-1.5">
                    {SENTIMENT_OPTIONS.map((opt) => {
                      const active = activeSentiment === opt.value;
                      return (
                        <button
                          key={opt.value}
                          type="button"
                          aria-pressed={active}
                          onClick={() =>
                            updateParams({
                              sentiment:
                                opt.value === "all" ? null : opt.value,
                            })
                          }
                          className={cn(
                            "flex min-h-9 cursor-pointer items-center justify-center rounded-md border text-xs font-medium transition-colors",
                            active
                              ? "border-primary/40 bg-primary/14 text-primary"
                              : "border-border text-muted-foreground hover:bg-muted hover:text-foreground"
                          )}
                        >
                          {opt.label}
                        </button>
                      );
                    })}
                  </div>
                </div>
              </div>
            </PopoverContent>
          </Popover>

          {hasActiveFilters ? (
            <Button
              type="button"
              variant="ghost"
              size="sm"
              onClick={handleReset}
              className="min-h-10 shrink-0 text-muted-foreground hover:text-foreground"
            >
              <FilterX data-icon="inline-start" aria-hidden="true" />
              <span className="hidden sm:inline">Xóa lọc</span>
            </Button>
          ) : null}
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border">
        <div
          role="group"
          aria-label="Lọc theo chủ đề"
          className="flex min-w-0 items-center gap-5 overflow-x-auto sm:gap-6"
        >
          {TOPIC_OPTIONS.map((opt) => {
            const active = activeTopic === opt.value;
            return (
              <button
                key={opt.value}
                type="button"
                aria-pressed={active}
                onClick={() =>
                  updateParams({
                    topic: opt.value === "all" ? null : opt.value,
                  })
                }
                className={cn(
                  "relative inline-flex min-h-10 shrink-0 cursor-pointer items-center px-0 pt-1 pb-2.5 text-[14px] font-medium whitespace-nowrap transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                  active
                    ? "text-foreground"
                    : "text-muted-foreground hover:text-foreground"
                )}
              >
                <span>{opt.label}</span>
                {active ? (
                  <span
                    aria-hidden="true"
                    className="absolute right-0 bottom-0 left-0 h-[2px] rounded-t-full bg-primary"
                  />
                ) : null}
              </button>
            );
          })}

          {isPending ? (
            <span
              role="status"
              aria-live="polite"
              className="inline-flex shrink-0 items-center gap-1 pb-2 text-xs text-muted-foreground"
            >
              <Loader2 aria-hidden="true" className="size-3.5 animate-spin" />
              <span className="sr-only">Đang tải danh sách tin tức</span>
            </span>
          ) : null}
        </div>

        <div
          role="group"
          aria-label="Chế độ hiển thị bảng tin"
          className="mb-2 inline-flex shrink-0 items-center rounded-lg border border-border bg-muted/40 p-0.5 text-xs"
        >
          <button
            type="button"
            aria-pressed={activeView === "articles"}
            onClick={() => handleSwitchView("articles")}
            className={cn(
              "inline-flex min-h-8 cursor-pointer items-center gap-1.5 rounded-md px-2.5 font-medium transition-colors",
              activeView === "articles"
                ? "bg-card text-foreground shadow-xs"
                : "text-muted-foreground hover:text-foreground"
            )}
          >
            <Newspaper aria-hidden="true" className="size-3.5" />
            <span>Tất cả bài báo</span>
          </button>
          <button
            type="button"
            aria-pressed={activeView === "events"}
            onClick={() => handleSwitchView("events")}
            className={cn(
              "inline-flex min-h-8 cursor-pointer items-center gap-1.5 rounded-md px-2.5 font-medium transition-colors",
              activeView === "events"
                ? "bg-card text-foreground shadow-xs"
                : "text-muted-foreground hover:text-foreground"
            )}
          >
            <Layers aria-hidden="true" className="size-3.5" />
            <span>Theo sự kiện</span>
          </button>
        </div>
      </div>

      {activeEntity ? (
        <div className="flex items-center gap-2 text-xs">
          <span className="text-muted-foreground">Đang lọc theo chủ đề:</span>
          <Button
            type="button"
            variant="secondary"
            size="sm"
            className="min-h-10 gap-1 rounded-full px-3 lg:min-h-7"
            onClick={() => updateParams({ entity: null })}
            aria-label={`Bỏ lọc thực thể ${activeEntity}`}
          >
            <span>{activeEntity}</span>
            <X aria-hidden="true" className="size-3" />
          </Button>
        </div>
      ) : null}
    </section>
  );
}
