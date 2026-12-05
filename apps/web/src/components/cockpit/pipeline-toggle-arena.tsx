"use client";

import * as React from "react";
import dynamic from "next/dynamic";
import {
  AlertTriangle,
  GitCompareArrows,
  Play,
  RefreshCw,
} from "lucide-react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import { Spinner } from "@/components/ui/spinner";
import { ApiAbortError, compareRagPipelines } from "@/lib/api-client";
import { formatDurationMs } from "@/lib/formatters";
import type { EvalCompareResponse, EvalPipelineRun } from "@/lib/schemas";

const LatencyWaterfall = dynamic(
  () =>
    import("@/components/cockpit/latency-waterfall").then(
      (mod) => mod.LatencyWaterfall
    ),
  {
    ssr: false,
    loading: () => <Skeleton className="h-[240px] w-full rounded-xl" />,
  }
);

const StreamingAnswer = dynamic(
  () =>
    import("@/components/copilot/streaming-answer").then(
      (mod) => mod.StreamingAnswer
    ),
  {
    ssr: false,
    loading: () => <Skeleton className="h-24 w-full rounded-lg" />,
  }
);

const PRESET_QUESTIONS = [
  "Các công ty AI và bán dẫn toàn cầu đang đầu tư hạ tầng chip thế nào trong tuần qua?",
  "Thị trường tài chính phản ứng ra sao trước các tín hiệu chính sách tiền tệ và lạm phát gần đây?",
];

function ArenaBranchCard({
  title,
  subtitle,
  run,
  highlight = false,
}: {
  title: string;
  subtitle: string;
  run: EvalPipelineRun;
  highlight?: boolean;
}) {
  const enCount = run.sources.filter((s) => s.lang === "en").length;
  const viCount = run.sources.filter((s) => s.lang === "vi").length;

  return (
    <Card className={highlight ? "border-primary/40" : undefined}>
      <CardHeader className="gap-2 border-b border-border pb-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <CardTitle className="font-editorial text-[17px] leading-snug font-semibold">
            {title}
          </CardTitle>
          <Badge variant="secondary" className="font-mono text-xs tabular-nums">
            {formatDurationMs(run.total_latency_ms)}
          </Badge>
        </div>
        <CardDescription>{subtitle}</CardDescription>
        <div className="flex flex-wrap items-center gap-1.5 pt-1 font-mono text-[11px] tabular-nums">
          <Badge
            variant="outline"
            className="border-source-en/35 bg-source-en-subtle text-source-en"
          >
            EN: {enCount} nguồn
          </Badge>
          <Badge
            variant="outline"
            className="border-source-vi/35 bg-source-vi-subtle text-source-vi"
          >
            VI: {viCount} nguồn
          </Badge>
          {run.validation_report ? (
            <Badge variant="outline">
              Trích dẫn {(run.validation_report.valid_citation_rate * 100).toFixed(0)}%
            </Badge>
          ) : null}
          {run.loop_count > 0 ? (
            <Badge
              variant="outline"
              className="border-source-bilingual/35 bg-source-bilingual-subtle text-source-bilingual"
            >
              Self-Correct ×{run.loop_count}
            </Badge>
          ) : null}
        </div>
      </CardHeader>

      <CardContent className="pt-4">
        <StreamingAnswer
          content={run.answer_vi}
          sources={run.sources}
          className="text-sm"
        />
      </CardContent>
    </Card>
  );
}

export function PipelineToggleArena() {
  const [question, setQuestion] = React.useState(PRESET_QUESTIONS[0] ?? "");
  const [loading, setLoading] = React.useState(false);
  const [result, setResult] = React.useState<EvalCompareResponse | null>(null);
  const [errorMsg, setErrorMsg] = React.useState<string | null>(null);

  const mountedRef = React.useRef(true);
  const runningRef = React.useRef(false);
  const abortControllerRef = React.useRef<AbortController | null>(null);

  React.useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      abortControllerRef.current?.abort();
    };
  }, []);

  const runCompare = async (targetQ?: string) => {
    const cleanQ = (targetQ ?? question).trim();
    if (!cleanQ || loading || runningRef.current) return;
    if (targetQ) setQuestion(targetQ);

    runningRef.current = true;
    abortControllerRef.current?.abort();
    const controller = new AbortController();
    abortControllerRef.current = controller;

    setLoading(true);
    setErrorMsg(null);
    try {
      const data = await compareRagPipelines(
        { question: cleanQ },
        controller.signal
      );
      if (!mountedRef.current || controller.signal.aborted) return;
      setResult(data);
    } catch (err: unknown) {
      if (
        err instanceof ApiAbortError ||
        controller.signal.aborted ||
        !mountedRef.current
      ) {
        return;
      }
      setErrorMsg(
        err instanceof Error
          ? err.message
          : "Không thể chạy so sánh RAG Arena qua Backend API."
      );
    } finally {
      runningRef.current = false;
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
      }
      if (mountedRef.current) {
        setLoading(false);
      }
    }
  };

  return (
    <Card>
      <CardHeader>
        <CardTitle className="font-editorial flex items-center gap-2 text-[19px] leading-snug font-semibold">
          <GitCompareArrows aria-hidden="true" className="size-4 text-primary" />
          So sánh tìm kiếm cơ bản (Config A) vs Đa nguồn Agentic (Config D)
        </CardTitle>
        <CardDescription>
          Nhập một câu hỏi để xem sự khác biệt về độ đầy đủ nguồn tin và độ
          chính xác trích dẫn giữa hai phiên bản.
        </CardDescription>
      </CardHeader>

      <CardContent className="flex flex-col gap-5">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void runCompare();
          }}
          className="flex flex-col gap-3"
        >
          <div className="flex flex-col gap-2 sm:flex-row">
            <Input
              name="eval_question"
              aria-label="Câu hỏi benchmark cho RAG Arena"
              placeholder="Nhập câu hỏi song ngữ để đối chiếu Config A vs Config D…"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              className="min-h-10 flex-1"
            />
            <Button
              type="submit"
              disabled={loading || !question.trim()}
              className="min-h-10 shrink-0"
            >
              {loading ? (
                <Spinner data-icon="inline-start" />
              ) : (
                <Play data-icon="inline-start" aria-hidden="true" />
              )}
              {loading ? "Đang chạy A vs D…" : "Chạy đối chiếu"}
            </Button>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs text-muted-foreground">Mẫu thử nhanh:</span>
            {PRESET_QUESTIONS.map((preset) => (
              <Button
                key={preset}
                type="button"
                variant="outline"
                size="sm"
                disabled={loading}
                onClick={() => void runCompare(preset)}
                className="h-auto min-h-10 max-w-full shrink whitespace-normal py-1.5 text-left text-xs leading-snug lg:min-h-8"
              >
                {preset}
              </Button>
            ))}
          </div>
        </form>

        {errorMsg ? (
          <Alert variant="destructive">
            <AlertTriangle aria-hidden="true" />
            <AlertTitle>Chưa thể hoàn tất phép thử đối chiếu</AlertTitle>
            <AlertDescription className="flex flex-wrap items-center justify-between gap-2">
              <span>{errorMsg}</span>
              <Button
                type="button"
                variant="outline"
                size="sm"
                className="max-lg:min-h-10"
                onClick={() => void runCompare()}
              >
                <RefreshCw data-icon="inline-start" aria-hidden="true" />
                Thử lại
              </Button>
            </AlertDescription>
          </Alert>
        ) : null}

        {loading ? (
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <Skeleton className="h-72 rounded-xl" />
            <Skeleton className="h-72 rounded-xl" />
          </div>
        ) : result ? (
          <div className="flex flex-col gap-5">
            <div className="grid grid-cols-2 gap-3 rounded-xl border border-border bg-muted/30 p-3 md:grid-cols-4">
              <div>
                <p className="text-xs text-muted-foreground">
                  Chênh lệch nguồn [EN]
                </p>
                <p className="font-mono text-lg font-bold text-source-en tabular-nums">
                  {result.delta_summary.en_sources_delta >= 0 ? "+" : ""}
                  {result.delta_summary.en_sources_delta} bài
                </p>
              </div>
              <div>
                <p className="text-xs text-muted-foreground">
                  Tổng nguồn bổ sung
                </p>
                <p className="font-mono text-lg font-bold text-foreground tabular-nums">
                  {result.delta_summary.total_sources_delta >= 0 ? "+" : ""}
                  {result.delta_summary.total_sources_delta} đoạn
                </p>
              </div>
              <div>
                <p className="text-xs text-muted-foreground">
                  Độ chuẩn trích dẫn
                </p>
                <p className="font-mono text-lg font-bold text-sentiment-positive tabular-nums">
                  {result.delta_summary.citation_rate_delta >= 0 ? "+" : ""}
                  {(result.delta_summary.citation_rate_delta * 100).toFixed(1)}%
                </p>
              </div>
              <div>
                <p className="text-xs text-muted-foreground">
                  Chênh lệch độ trễ
                </p>
                <p className="font-mono text-lg font-bold text-foreground tabular-nums">
                  {result.delta_summary.latency_delta_ms >= 0 ? "+" : ""}
                  {Math.round(result.delta_summary.latency_delta_ms)} ms
                </p>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              <ArenaBranchCard
                title="Config A — Naive Dense Baseline"
                subtitle="Chỉ dùng Dense cosine search đơn nhánh, tắt vòng tự sửa lỗi"
                run={result.naive}
              />
              <ArenaBranchCard
                title="Config D — Full OmniNews Agentic"
                subtitle="BGE-M3 Hybrid RRF + ONNX Reranker + Corrective Loop"
                run={result.agentic}
                highlight
              />
            </div>

            <div className="rounded-xl border border-border bg-card p-4">
              <h3 className="mb-3 text-sm font-semibold">
                Biểu Đồ Thác Nước Độ Trễ Từng Bước (Latency Waterfall)
              </h3>
              <LatencyWaterfall naive={result.naive} agentic={result.agentic} />
            </div>
          </div>
        ) : (
          <div className="rounded-xl border border-dashed border-border p-6 text-center text-xs text-muted-foreground">
            Nhấn <strong>&ldquo;Chạy đối chiếu&rdquo;</strong> để thực thi so
            sánh trực tiếp hai cấu hình RAG trên dữ liệu tin tức thời gian thực.
          </div>
        )}
      </CardContent>
    </Card>
  );
}
