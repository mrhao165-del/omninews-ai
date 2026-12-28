"use client";

import * as React from "react";
import { usePathname, useRouter } from "next/navigation";
import { useTheme } from "next-themes";
import {
  ArrowDownToLine,
  CheckCircle2,
  Clock,
  Loader2,
  Moon,
  RefreshCw,
  ShieldCheck,
  Sun,
  WifiOff,
  X,
} from "lucide-react";
import { toast } from "sonner";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { Separator } from "@/components/ui/separator";
import { ApiAbortError, getSystemHealth } from "@/lib/api-client";
import { isEvaluationSystemEnabled } from "@/lib/features";
import {
  formatNumberVi,
  formatRejectionReasonVi,
  formatVietnamDateTime,
} from "@/lib/formatters";
import {
  ManualIngestTriggerResponseSchema,
  type SystemHealthResponse,
} from "@/lib/schemas";
import { cn } from "@/lib/utils";

const HEALTH_POLL_INTERVAL_MS = 30_000;

export function TopSystemStatusBar({
  mobileMenuTrigger,
}: {
  mobileMenuTrigger?: React.ReactNode;
}) {
  const pathname = usePathname();
  const router = useRouter();
  const { theme, setTheme } = useTheme();
  const [mounted, setMounted] = React.useState(false);
  const [health, setHealth] = React.useState<SystemHealthResponse | null>(null);
  const [offline, setOffline] = React.useState(false);
  const [warmingUp, setWarmingUp] = React.useState(false);
  const [refreshing, setRefreshing] = React.useState(false);
  const [triggeringIngest, setTriggeringIngest] = React.useState(false);
  const [pendingFreshCount, setPendingFreshCount] = React.useState(0);
  const [statusOpen, setStatusOpen] = React.useState(false);

  const inFlightControllerRef = React.useRef<AbortController | null>(null);
  const lastSeenRunIdRef = React.useRef<string | null>(null);
  const pathnameRef = React.useRef(pathname);
  pathnameRef.current = pathname;

  const handleDetectedNewArticles = React.useCallback(
    (data: SystemHealthResponse) => {
      const currentRunId = data.last_ingestion?.run_id ?? null;
      if (!currentRunId) return;

      if (lastSeenRunIdRef.current === null) {
        lastSeenRunIdRef.current = currentRunId;
        return;
      }
      if (lastSeenRunIdRef.current === currentRunId) {
        return;
      }

      lastSeenRunIdRef.current = currentRunId;
      const inserted = data.last_ingestion?.articles_inserted ?? 0;
      if (inserted <= 0) return;

      const curPath = pathnameRef.current;
      if (
        curPath === "/" ||
        (isEvaluationSystemEnabled() && curPath.startsWith("/system"))
      ) {
        const activeTag = document.activeElement?.tagName;
        const isTyping = activeTag === "INPUT" || activeTag === "TEXTAREA";
        if (window.scrollY < 120 && !isTyping) {
          router.refresh();
          toast.success(
            `Đã tự động cập nhật +${inserted} bài báo mới đã kiểm duyệt.`
          );
          setPendingFreshCount(0);
        } else if (curPath === "/") {
          setPendingFreshCount((prev) => prev + inserted);
        }
      }
    },
    [router]
  );

  const loadHealth = React.useCallback(async () => {
    inFlightControllerRef.current?.abort();
    const controller = new AbortController();
    inFlightControllerRef.current = controller;

    setRefreshing(true);
    try {
      const data = await getSystemHealth(controller.signal);
      if (controller.signal.aborted) return;
      setHealth(data);
      setOffline(false);
      setWarmingUp(false);
      handleDetectedNewArticles(data);
    } catch (err: unknown) {
      if (err instanceof ApiAbortError || controller.signal.aborted) {
        return;
      }
      // Single quiet retry during serverless cold-start wake-up before surfacing Offline
      if (lastSeenRunIdRef.current === null) {
        setWarmingUp(true);
        await new Promise<void>((resolve) => {
          const t = window.setTimeout(resolve, 1_500);
          controller.signal.addEventListener(
            "abort",
            () => {
              window.clearTimeout(t);
              resolve();
            },
            { once: true }
          );
        });
        if (controller.signal.aborted) return;
        try {
          const retryData = await getSystemHealth(controller.signal);
          if (controller.signal.aborted) return;
          setHealth(retryData);
          setOffline(false);
          setWarmingUp(false);
          handleDetectedNewArticles(retryData);
          return;
        } catch (retryErr: unknown) {
          if (retryErr instanceof ApiAbortError || controller.signal.aborted) {
            return;
          }
        }
      }
      setWarmingUp(false);
      setOffline(true);
    } finally {
      if (inFlightControllerRef.current === controller) {
        setRefreshing(false);
      }
    }
  }, [handleDetectedNewArticles]);

  React.useEffect(() => {
    setMounted(true);
    void loadHealth();

    const timer = window.setInterval(() => {
      if (document.visibilityState === "visible") {
        void loadHealth();
      }
    }, HEALTH_POLL_INTERVAL_MS);

    const handleVisibilityChange = () => {
      if (document.visibilityState === "visible") {
        void loadHealth();
      }
    };
    document.addEventListener("visibilitychange", handleVisibilityChange);

    return () => {
      inFlightControllerRef.current?.abort();
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", handleVisibilityChange);
    };
  }, [loadHealth]);

  React.useEffect(() => {
    if (pathname !== "/") {
      setPendingFreshCount(0);
    }
  }, [pathname]);

  const handleManualIngest = async () => {
    if (triggeringIngest) return;
    setTriggeringIngest(true);
    try {
      const resp = await fetch("/api/ingest/trigger", {
        method: "POST",
        headers: { Accept: "application/json" },
      });
      const json: unknown = await resp.json().catch(() => null);
      const parsed = ManualIngestTriggerResponseSchema.safeParse(json);
      const message = parsed.success
        ? parsed.data.message
        : "Không thể kích hoạt quét tin mới.";

      if (!resp.ok) {
        if (resp.status === 409) {
          toast.info(message);
        } else {
          toast.error(message);
        }
        return;
      }

      if (parsed.success && parsed.data.run_id) {
        lastSeenRunIdRef.current = parsed.data.run_id;
      }
      if (parsed.success && parsed.data.articles_inserted > 0) {
        toast.success(message);
        setPendingFreshCount(0);
        router.refresh();
      } else {
        toast.info(message);
      }
      void loadHealth();
    } catch {
      toast.error("Không thể gửi yêu cầu quét tin mới tới máy chủ.");
    } finally {
      setTriggeringIngest(false);
    }
  };

  const applyPendingBanner = () => {
    setPendingFreshCount(0);
    router.refresh();
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const onnxLoadedCount = health
    ? Object.values(health.nlp.models).filter((m) => m.loaded).length
    : 0;
  const onnxTotalCount = health ? Object.keys(health.nlp.models).length : 4;
  const autoIngest = health?.auto_ingest ?? null;
  const isIngestRunning = Boolean(autoIngest?.running || triggeringIngest);
  const lastRejectionEntries = Object.entries(
    health?.last_ingestion?.rejection_reasons ??
      autoIngest?.last_rejection_reasons ??
      {}
  ).slice(0, 4);

  const sectionLabel = React.useMemo(() => {
    if (pathname.startsWith("/research")) return "Trợ lý nghiên cứu AI";
    if (pathname.startsWith("/events")) return "Chi tiết sự kiện";
    if (isEvaluationSystemEnabled() && pathname.startsWith("/system")) {
      return "Hệ thống & Kiểm định";
    }
    return "Bảng tin đa ngữ";
  }, [pathname]);

  return (
    <>
      <header className="sticky top-0 z-30 h-13 border-b border-border bg-background/92 backdrop-blur-md">
        <div
          data-testid="top-bar-inner"
          className="container-editorial flex h-full items-center justify-between gap-3"
        >
          <div className="flex min-w-0 items-center gap-2.5">
            {mobileMenuTrigger}
            <span className="truncate text-[13px] font-medium text-muted-foreground">
              {sectionLabel}
            </span>
          </div>

          <div className="flex shrink-0 items-center gap-1.5 sm:gap-2">
            {offline ? (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-sentiment-negative/35 bg-sentiment-negative-subtle px-2.5 py-1 text-xs font-medium text-sentiment-negative">
                <WifiOff aria-hidden="true" className="size-3.5" />
                <span>Backend Offline</span>
              </span>
            ) : health ? (
              <Popover open={statusOpen} onOpenChange={setStatusOpen}>
                <PopoverTrigger asChild>
                  <button
                    type="button"
                    aria-label="Trạng thái tự động cập nhật tin tức"
                    className="inline-flex min-h-8 max-lg:min-h-10 cursor-pointer items-center gap-2 rounded-full border border-border/80 bg-card/70 px-2.5 py-1 text-xs text-muted-foreground transition-colors hover:border-foreground/25 hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                  >
                    {isIngestRunning ? (
                      <Loader2
                        aria-hidden="true"
                        className="size-3 animate-spin text-primary"
                      />
                    ) : (
                      <span
                        aria-hidden="true"
                        className={cn(
                          "size-1.5 rounded-full",
                          health.status === "ok"
                            ? "bg-source-bilingual"
                            : "bg-chart-5"
                        )}
                      />
                    )}
                    <span className="font-medium text-foreground">
                      {isIngestRunning
                        ? "Đang quét tin…"
                        : health.status === "ok"
                          ? "Trực tuyến"
                          : "Đang tải"}
                    </span>
                    <span className="hidden font-mono text-[11px] text-muted-foreground sm:inline tabular-nums">
                      {formatNumberVi(health.total_articles)} bài
                    </span>
                  </button>
                </PopoverTrigger>

                <PopoverContent
                  align="end"
                  className="w-80 max-w-[calc(100vw-2rem)] p-4 text-xs"
                >
                  <div className="flex flex-col gap-3">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-editorial text-sm font-semibold text-foreground">
                        Tự động cập nhật &amp; Kiểm duyệt
                      </span>
                      <Badge
                        variant="outline"
                        className={cn(
                          "font-mono text-[10px]",
                          autoIngest?.enabled
                            ? "border-sentiment-positive/40 bg-sentiment-positive-subtle text-sentiment-positive"
                            : "text-muted-foreground"
                        )}
                      >
                        {autoIngest?.enabled
                          ? `Mỗi ${autoIngest.interval_minutes}p`
                          : "Thủ công"}
                      </Badge>
                    </div>

                    <div className="grid grid-cols-2 gap-2 rounded-lg border border-border/70 bg-muted/35 p-2.5 font-mono text-[11px] tabular-nums">
                      <div>
                        <span className="text-muted-foreground">Kho tin sạch</span>
                        <p className="mt-0.5 font-semibold text-foreground">
                          {formatNumberVi(health.articles_by_lang.vi ?? 0)} VI ·{" "}
                          {formatNumberVi(health.articles_by_lang.en ?? 0)} EN
                        </p>
                      </div>
                      <div>
                        <span className="text-muted-foreground">Hạ tầng AI</span>
                        <p className="mt-0.5 font-semibold text-foreground">
                          ONNX {onnxLoadedCount}/{onnxTotalCount} ·{" "}
                          {health.process_rss_mb.toFixed(0)} MB
                        </p>
                      </div>
                    </div>

                    {health.last_ingestion ? (
                      <div className="flex flex-col gap-1.5 rounded-lg border border-border/70 bg-card p-2.5">
                        <div className="flex items-center justify-between text-[11px]">
                          <span className="inline-flex items-center gap-1 font-medium text-foreground">
                            <CheckCircle2
                              aria-hidden="true"
                              className="size-3.5 text-sentiment-positive"
                            />
                            Đợt quét gần nhất
                          </span>
                          <span className="font-mono text-muted-foreground tabular-nums">
                            {formatVietnamDateTime(
                              health.last_ingestion.started_at
                            ).replace(/\s*\(GMT\+7\)\s*$/i, "")}
                          </span>
                        </div>
                        <p className="font-mono text-[11px] text-muted-foreground tabular-nums">
                          Nhận{" "}
                          <strong className="text-foreground">
                            +{health.last_ingestion.articles_inserted}
                          </strong>{" "}
                          bài đạt chuẩn · Lọc bỏ{" "}
                          <strong className="text-foreground">
                            {health.last_ingestion.rejected_short_or_invalid}
                          </strong>{" "}
                          bài không đạt
                        </p>

                        {lastRejectionEntries.length > 0 ? (
                          <div className="flex flex-wrap gap-1 pt-0.5">
                            {lastRejectionEntries.map(([reasonKey, count]) => (
                              <span
                                key={reasonKey}
                                className="rounded bg-muted px-1.5 py-0.5 text-[10px] text-muted-foreground"
                              >
                                {formatRejectionReasonVi(reasonKey)}: {count}
                              </span>
                            ))}
                          </div>
                        ) : null}
                      </div>
                    ) : null}

                    {autoIngest?.next_run_at ? (
                      <div className="flex items-center justify-between text-[11px] text-muted-foreground">
                        <span className="inline-flex items-center gap-1">
                          <Clock aria-hidden="true" className="size-3" />
                          Lần quét tự động kế tiếp
                        </span>
                        <span className="font-mono text-foreground tabular-nums">
                          {formatVietnamDateTime(autoIngest.next_run_at).replace(
                            /\s*\(GMT\+7\)\s*$/i,
                            ""
                          )}
                        </span>
                      </div>
                    ) : null}

                    <Separator />

                    <Button
                      type="button"
                      size="sm"
                      disabled={isIngestRunning}
                      onClick={() => void handleManualIngest()}
                      className="min-h-9 max-lg:min-h-10 w-full gap-1.5"
                    >
                      {isIngestRunning ? (
                        <Loader2
                          aria-hidden="true"
                          className="size-3.5 animate-spin"
                        />
                      ) : (
                        <ShieldCheck aria-hidden="true" className="size-3.5" />
                      )}
                      {isIngestRunning
                        ? "Đang quét & kiểm định 8 tầng…"
                        : "Quét tin mới ngay"}
                    </Button>
                  </div>
                </PopoverContent>
              </Popover>
            ) : (
              <span className="inline-flex items-center gap-2 text-xs text-muted-foreground">
                <span
                  aria-hidden="true"
                  className={cn(
                    "size-1.5 rounded-full",
                    warmingUp ? "animate-pulse bg-primary" : "bg-muted-foreground/40"
                  )}
                />
                <span className="hidden sm:inline">
                  {warmingUp ? "Đang đánh thức máy chủ…" : "Đang đồng bộ…"}
                </span>
              </span>
            )}

            <div className="flex items-center gap-0.5">
              <Button
                variant="ghost"
                size="icon"
                className="size-9 max-lg:size-10 text-muted-foreground hover:text-foreground"
                onClick={() => void loadHealth()}
                disabled={refreshing}
                aria-label="Làm mới trạng thái máy chủ API"
                title="Làm mới trạng thái dữ liệu"
              >
                <RefreshCw
                  aria-hidden="true"
                  className={cn("size-4", refreshing && "animate-spin")}
                />
              </Button>

              <Button
                variant="ghost"
                size="icon"
                className="size-9 max-lg:size-10 text-muted-foreground hover:text-foreground"
                onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
                aria-label="Chuyển đổi giao diện Sáng / Tối"
                title="Chuyển giao diện Sáng / Tối"
              >
                {mounted && theme === "light" ? (
                  <Moon aria-hidden="true" className="size-4" />
                ) : (
                  <Sun aria-hidden="true" className="size-4" />
                )}
              </Button>
            </div>
          </div>
        </div>
      </header>

      {pendingFreshCount > 0 && pathname === "/" ? (
        <div
          role="status"
          aria-live="polite"
          className="fixed top-15 left-1/2 z-30 flex max-w-[calc(100vw-2rem)] -translate-x-1/2 items-center gap-2 rounded-full border border-primary/40 bg-card/95 px-3.5 py-1.5 text-xs shadow-lg backdrop-blur-md"
        >
          <button
            type="button"
            onClick={applyPendingBanner}
            className="inline-flex min-h-8 max-lg:min-h-10 cursor-pointer items-center gap-1.5 font-medium text-primary hover:underline"
          >
            <ArrowDownToLine aria-hidden="true" className="size-3.5" />
            <span>
              Có {formatNumberVi(pendingFreshCount)} bài báo mới đã kiểm duyệt ·
              Tải ngay
            </span>
          </button>
          <button
            type="button"
            aria-label="Ẩn thông báo bài mới"
            onClick={() => setPendingFreshCount(0)}
            className="inline-flex size-6 cursor-pointer items-center justify-center rounded-full text-muted-foreground hover:bg-muted hover:text-foreground"
          >
            <X aria-hidden="true" className="size-3.5" />
          </button>
        </div>
      ) : null}
    </>
  );
}
