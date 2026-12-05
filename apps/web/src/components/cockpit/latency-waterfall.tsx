"use client";

import * as React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Skeleton } from "@/components/ui/skeleton";
import type { EvalPipelineRun } from "@/lib/schemas";

interface StageTimingPoint {
  stage: string;
  naiveMs: number;
  agenticMs: number;
}

const STAGE_ORDER: ReadonlyArray<{ key: string; label: string }> = [
  { key: "IntentAndBilingualQuery", label: "Intent & Query" },
  { key: "HybridRetrieveAndRerank", label: "Retrieval + Rerank" },
  { key: "RelevanceGrader", label: "Grader" },
  { key: "QueryRewriteAndWebFallback", label: "Rewrite / Web" },
  { key: "VietnameseSynthesizer", label: "Synthesis VI" },
  { key: "CitationAndLanguageValidator", label: "Validator" },
  { key: "PoliteRefusal", label: "Scope Guard" },
];

function roundStageMs(raw: number | undefined): number {
  if (raw === undefined || raw <= 0) return 0;
  return Math.max(1, Math.round(raw));
}

function buildWaterfallData(
  naive: EvalPipelineRun,
  agentic: EvalPipelineRun
): StageTimingPoint[] {
  return STAGE_ORDER.map(({ key, label }) => ({
    stage: label,
    naiveMs: roundStageMs(naive.step_timings_ms[key]),
    agenticMs: roundStageMs(agentic.step_timings_ms[key]),
  })).filter((pt) => pt.naiveMs > 0 || pt.agenticMs > 0);
}

interface WaterfallTooltipProps {
  active?: boolean;
  label?: string;
  payload?: ReadonlyArray<{
    name?: string;
    value?: number;
  }>;
}

function WaterfallTooltip({ active, label, payload }: WaterfallTooltipProps) {
  if (!active || !payload || payload.length === 0) return null;
  return (
    <div className="rounded-lg border border-border bg-popover px-3 py-2 text-xs text-popover-foreground shadow-md">
      <p className="mb-1 font-semibold text-foreground">{label}</p>
      <div className="flex flex-col gap-1 font-mono tabular-nums">
        {payload.map((entry) => (
          <div
            key={entry.name}
            className="flex items-center justify-between gap-4"
          >
            <span className="text-muted-foreground">{entry.name}</span>
            <span className="font-semibold text-foreground">
              {entry.value ?? 0} ms
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

export function LatencyWaterfall({
  naive,
  agentic,
}: {
  naive: EvalPipelineRun;
  agentic: EvalPipelineRun;
}) {
  const [mounted, setMounted] = React.useState(false);

  React.useEffect(() => {
    setMounted(true);
  }, []);

  const data = React.useMemo(
    () => buildWaterfallData(naive, agentic),
    [naive, agentic]
  );

  if (!mounted) {
    return <Skeleton className="h-[240px] w-full rounded-xl" />;
  }

  return (
    <div className="flex flex-col gap-4">
      {data.length === 0 ? (
        <div className="flex h-[160px] w-full items-center justify-center rounded-lg border border-dashed border-border text-xs text-muted-foreground">
          Không có bước suy luận chi tiết để vẽ thác nước độ trễ cho truy vấn này.
        </div>
      ) : (
        <div className="h-[240px] w-full min-w-0">
          <ResponsiveContainer width="100%" height={240}>
            <BarChart
              data={data}
              layout="vertical"
              margin={{ top: 8, right: 16, left: 24, bottom: 8 }}
            >
              <CartesianGrid
                strokeDasharray="3 3"
                stroke="var(--border)"
                horizontal={false}
              />
              <XAxis
                type="number"
                unit=" ms"
                stroke="var(--muted-foreground)"
                tick={{ fontSize: 11, fill: "var(--muted-foreground)" }}
                tickLine={false}
                axisLine={false}
              />
              <YAxis
                type="category"
                dataKey="stage"
                width={116}
                stroke="var(--muted-foreground)"
                tick={{ fontSize: 11, fill: "var(--muted-foreground)" }}
                tickLine={false}
                axisLine={false}
              />
              <Tooltip content={<WaterfallTooltip />} />
              <Legend wrapperStyle={{ fontSize: "12px" }} />
              <Bar
                dataKey="naiveMs"
                name="Config A (Naive Dense)"
                fill="var(--sentiment-neutral)"
                radius={[0, 4, 4, 0]}
                isAnimationActive={false}
              />
              <Bar
                dataKey="agenticMs"
                name="Config D (Agentic Hybrid)"
                fill="var(--primary)"
                radius={[0, 4, 4, 0]}
                isAnimationActive={false}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}

      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        {[
          { label: "Config A — Phễu truy xuất Naive", run: naive },
          { label: "Config D — Phễu truy xuất Full Hybrid + Rerank", run: agentic },
        ].map(({ label, run }) => {
          const tel = run.retrieval_telemetry;
          return (
            <div
              key={label}
              className="rounded-lg border border-border bg-muted/30 p-3 font-mono text-xs tabular-nums"
            >
              <p className="mb-1.5 font-sans font-medium text-foreground">
                {label}
              </p>
              {tel ? (
                <div className="flex flex-wrap gap-x-4 gap-y-1 text-muted-foreground">
                  <span>Embed: {Math.round(tel.embed_ms)} ms</span>
                  <span>Qdrant RRF: {Math.round(tel.qdrant_rrf_ms)} ms</span>
                  <span>Rerank: {Math.round(tel.rerank_ms)} ms</span>
                  <span>
                    Chọn: {tel.vi_selected} VI + {tel.en_selected} EN
                  </span>
                </div>
              ) : (
                <span className="text-muted-foreground">
                  Không có telemetry truy xuất chi tiết.
                </span>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
