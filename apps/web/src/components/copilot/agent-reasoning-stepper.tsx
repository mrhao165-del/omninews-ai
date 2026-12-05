"use client";

import * as React from "react";
import {
  Ban,
  CheckCircle2,
  ChevronDown,
  Compass,
  RefreshCw,
  Scale,
  Search,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from "@/components/ui/collapsible";
import { Spinner } from "@/components/ui/spinner";
import { formatDurationMs } from "@/lib/formatters";
import type {
  AgentStepEvent,
  DoneEvent,
  ValidationReport,
} from "@/lib/schemas";
import { cn } from "@/lib/utils";

export interface CollapsedStepEntry {
  key: string;
  node: string;
  status: "started" | "completed";
  duration_ms: number;
  detail: Record<string, unknown>;
}

const NODE_LABELS: Record<
  string,
  {
    title: string;
    icon: React.ComponentType<{ className?: string }>;
  }
> = {
  IntentAndBilingualQuery: {
    title: "Hiểu câu hỏi & mở rộng từ khóa Việt – Anh",
    icon: Compass,
  },
  HybridRetrieveAndRerank: {
    title: "Tìm kiếm & chọn lọc bài báo liên quan",
    icon: Search,
  },
  RelevanceGrader: {
    title: "Đánh giá độ đầy đủ của nguồn tin",
    icon: Scale,
  },
  QueryRewriteAndWebFallback: {
    title: "Mở rộng tìm kiếm nguồn bổ sung",
    icon: RefreshCw,
  },
  VietnameseSynthesizer: {
    title: "Tổng hợp câu trả lời bằng Tiếng Việt",
    icon: Sparkles,
  },
  CitationAndLanguageValidator: {
    title: "Kiểm chứng trích dẫn & đường dẫn gốc",
    icon: ShieldCheck,
  },
  PoliteRefusal: {
    title: "Kiểm tra phạm vi tin tức",
    icon: Ban,
  },
};

export function collapseAgentSteps(
  events: readonly AgentStepEvent[]
): CollapsedStepEntry[] {
  const entries: CollapsedStepEntry[] = [];

  for (const evt of events) {
    if (evt.status === "started") {
      entries.push({
        key: `${evt.node}-${entries.length}`,
        node: evt.node,
        status: "started",
        duration_ms: 0,
        detail: evt.detail,
      });
      continue;
    }

    const activeIdx = [...entries]
      .reverse()
      .findIndex((e) => e.node === evt.node && e.status === "started");
    if (activeIdx >= 0) {
      const targetIdx = entries.length - 1 - activeIdx;
      const prev = entries[targetIdx];
      if (prev) {
        entries[targetIdx] = {
          ...prev,
          status: "completed",
          duration_ms: evt.duration_ms,
          detail: evt.detail,
        };
      }
    } else {
      entries.push({
        key: `${evt.node}-${entries.length}`,
        node: evt.node,
        status: "completed",
        duration_ms: evt.duration_ms,
        detail: evt.detail,
      });
    }
  }
  return entries;
}

function StepDetailSummary({ entry }: { entry: CollapsedStepEntry }) {
  const { node, detail } = entry;

  if (node === "IntentAndBilingualQuery") {
    const fastPath = detail.fast_path === true;
    const queryVi = typeof detail.query_vi === "string" ? detail.query_vi : "";
    const queryEn = typeof detail.query_en === "string" ? detail.query_en : "";

    if (fastPath) {
      return (
        <p className="mt-0.5 text-xs text-muted-foreground">
          Tra cứu trực tiếp trong cụm sự kiện đã chọn
        </p>
      );
    }

    return (
      <div className="mt-0.5 flex flex-col gap-0.5 text-xs text-muted-foreground">
        {queryVi ? (
          <span>
            <strong className="font-mono text-source-vi">VI:</strong> {queryVi}
          </span>
        ) : null}
        {queryEn ? (
          <span>
            <strong className="font-mono text-source-en">EN:</strong> {queryEn}
          </span>
        ) : null}
      </div>
    );
  }

  if (node === "HybridRetrieveAndRerank") {
    const viCand =
      typeof detail.vi_candidates === "number" ? detail.vi_candidates : null;
    const enCand =
      typeof detail.en_candidates === "number" ? detail.en_candidates : null;
    const selected =
      typeof detail.selected_count === "number"
        ? detail.selected_count
        : typeof detail.sources_count === "number"
          ? detail.sources_count
          : null;

    if (selected === null) return null;
    return (
      <p className="mt-0.5 text-xs text-muted-foreground tabular-nums">
        Chọn {selected} đoạn chuẩn nhất từ {viCand ?? 0} nguồn Việt &amp;{" "}
        {enCand ?? 0} nguồn Quốc tế
      </p>
    );
  }

  if (node === "RelevanceGrader") {
    const verdict = typeof detail.verdict === "string" ? detail.verdict : "";
    const verdictVi =
      verdict === "sufficient"
        ? "Đủ bằng chứng để tổng hợp"
        : verdict === "insufficient_rewrite"
          ? "Mở rộng từ khóa để tìm thêm bằng chứng"
          : verdict === "insufficient_web"
            ? "Đang tìm thêm nguồn tin từ Internet"
            : verdict;
    return <p className="mt-0.5 text-xs text-muted-foreground">{verdictVi}</p>;
  }

  if (node === "QueryRewriteAndWebFallback") {
    const loop = typeof detail.loop_count === "number" ? detail.loop_count : 0;
    const webUsed = detail.web_fallback_used === true;
    return (
      <p className="mt-0.5 text-xs text-muted-foreground tabular-nums">
        Vòng bổ sung #{loop}
        {webUsed ? " · Đã thêm nguồn web mới" : ""}
      </p>
    );
  }

  return null;
}

export function AgentReasoningStepper({
  steps,
  isStreaming,
  validationReport,
  doneTelemetry,
}: {
  steps: readonly AgentStepEvent[];
  isStreaming: boolean;
  validationReport: ValidationReport | null;
  doneTelemetry: DoneEvent | null;
}) {
  const collapsed = React.useMemo(() => collapseAgentSteps(steps), [steps]);
  const [open, setOpen] = React.useState(isStreaming);

  React.useEffect(() => {
    if (isStreaming) {
      setOpen(true);
    } else if (doneTelemetry) {
      setOpen(false);
    }
  }, [doneTelemetry, isStreaming]);

  if (collapsed.length === 0 && !isStreaming) {
    return null;
  }

  return (
    <Collapsible
      open={open}
      onOpenChange={setOpen}
      className="rounded-lg border border-border bg-muted/25"
    >
      <CollapsibleTrigger asChild>
        <button
          type="button"
          className="flex min-h-10 w-full items-center justify-between gap-3 px-3.5 py-2 text-left text-xs text-muted-foreground transition-colors hover:bg-muted/45 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring"
        >
          <div className="flex flex-wrap items-center gap-2">
            {isStreaming ? (
              <Spinner className="size-3.5 text-primary" />
            ) : validationReport?.verification_passed ? (
              <ShieldCheck
                aria-hidden="true"
                className="size-4 text-sentiment-positive"
              />
            ) : validationReport ? (
              <ShieldAlert aria-hidden="true" className="size-4 text-chart-5" />
            ) : (
              <CheckCircle2 aria-hidden="true" className="size-4 text-primary" />
            )}

            <span className="font-medium text-foreground">
              {isStreaming
                ? "Đang tra cứu và tổng hợp thông tin…"
                : validationReport?.verification_passed
                  ? "Đã kiểm chứng trích dẫn bài gốc"
                  : `Hoàn tất phân tích (${collapsed.length} bước)`}
            </span>

            {doneTelemetry ? (
              <span className="font-mono text-[11px] text-muted-foreground tabular-nums">
                · {formatDurationMs(doneTelemetry.total_latency_ms)}
              </span>
            ) : null}
          </div>

          <span className="inline-flex shrink-0 items-center gap-1 text-[11px] text-muted-foreground">
            <span className="hidden sm:inline">
              {open ? "Ẩn chi tiết" : "Xem quá trình"}
            </span>
            <ChevronDown
              aria-hidden="true"
              className={cn(
                "size-3.5 transition-transform duration-150",
                open && "rotate-180"
              )}
            />
          </span>
        </button>
      </CollapsibleTrigger>

      <CollapsibleContent className="border-t border-border px-3.5 py-3">
        <ol className="flex flex-col gap-2.5">
          {collapsed.map((entry) => {
            const meta = NODE_LABELS[entry.node] ?? {
              title: entry.node,
              icon: Sparkles,
            };
            const Icon = meta.icon;
            const active = entry.status === "started";

            return (
              <li
                key={entry.key}
                className="flex items-start justify-between gap-3 text-xs"
              >
                <div className="flex min-w-0 items-start gap-2.5">
                  <div className="mt-0.5 shrink-0">
                    {active ? (
                      <Spinner className="size-3.5 text-primary" />
                    ) : (
                      <Icon
                        aria-hidden="true"
                        className="size-3.5 text-primary"
                      />
                    )}
                  </div>
                  <div className="min-w-0 flex-1">
                    <p className="font-medium text-foreground">{meta.title}</p>
                    <StepDetailSummary entry={entry} />
                  </div>
                </div>

                {entry.status === "completed" ? (
                  <span className="shrink-0 font-mono text-[11px] text-muted-foreground tabular-nums">
                    {formatDurationMs(entry.duration_ms)}
                  </span>
                ) : (
                  <span className="shimmer shrink-0 font-mono text-[11px]">
                    Đang xử lý…
                  </span>
                )}
              </li>
            );
          })}
        </ol>
      </CollapsibleContent>
    </Collapsible>
  );
}
