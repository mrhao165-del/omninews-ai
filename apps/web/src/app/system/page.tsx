import { notFound } from "next/navigation";
import { AlertTriangle, Cpu, GitCompareArrows } from "lucide-react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { EvaluationScorecards } from "@/components/cockpit/evaluation-scorecards";
import { PipelineToggleArena } from "@/components/cockpit/pipeline-toggle-arena";
import { SystemTelemetryPanel } from "@/components/cockpit/system-telemetry-panel";
import { RetryRouteButton } from "@/components/shared/retry-route-button";
import { getEvalBenchmark, getSystemHealth } from "@/lib/api-client";
import { isEvaluationSystemEnabled } from "@/lib/features";
import type { EvalBenchmarkResponse, SystemHealthResponse } from "@/lib/schemas";

export const dynamic = "force-dynamic";

export default async function SystemCockpitPage() {
  if (!isEvaluationSystemEnabled()) {
    notFound();
  }
  let health: SystemHealthResponse | null = null;
  let healthError: string | null = null;
  let benchmark: EvalBenchmarkResponse | null = null;

  const [healthRes, benchRes] = await Promise.allSettled([
    getSystemHealth(),
    getEvalBenchmark(),
  ]);

  if (healthRes.status === "fulfilled") {
    health = healthRes.value;
  } else {
    healthError =
      healthRes.reason instanceof Error
        ? healthRes.reason.message
        : "Không thể kết nối tới /api/v1/system/health.";
  }

  if (benchRes.status === "fulfilled") {
    benchmark = benchRes.value;
  }

  return (
    <div className="container-editorial flex flex-col gap-6 py-6 lg:py-8">
      <div className="flex flex-col gap-1 border-b border-border pb-5">
        <h1 className="font-editorial text-[26px] leading-[1.2] font-semibold text-foreground sm:text-[32px]">
          Hệ thống &amp; Đánh giá AI
        </h1>
        <p className="max-w-2xl text-[13.5px] leading-[1.6] text-muted-foreground">
          Khu vực kỹ thuật dành cho việc kiểm thử so sánh hai cấu hình tìm kiếm
          và theo dõi trạng thái vận hành các mô hình AI.
        </p>
      </div>

      <Tabs defaultValue="arena" className="gap-5">
        <TabsList className="h-auto w-full flex-wrap justify-start gap-1 p-1 group-data-horizontal/tabs:h-auto sm:w-fit">
          <TabsTrigger
            value="arena"
            className="h-auto min-h-10 gap-1.5 px-3.5 py-2 text-xs sm:text-sm lg:min-h-9"
          >
            <GitCompareArrows aria-hidden="true" className="size-4" />
            So sánh chất lượng AI (A vs D)
          </TabsTrigger>
          <TabsTrigger
            value="telemetry"
            className="h-auto min-h-10 gap-1.5 px-3.5 py-2 text-xs sm:text-sm lg:min-h-9"
          >
            <Cpu aria-hidden="true" className="size-4" />
            Hạ tầng &amp; Chỉ số kiểm định
          </TabsTrigger>
        </TabsList>

        <TabsContent value="arena">
          <PipelineToggleArena />
        </TabsContent>

        <TabsContent value="telemetry" className="flex flex-col gap-6">
          {health ? (
            <SystemTelemetryPanel health={health} />
          ) : (
            <Alert variant="destructive">
              <AlertTriangle aria-hidden="true" />
              <AlertTitle>Chưa thể tải thông số hạ tầng thời gian thực</AlertTitle>
              <AlertDescription className="flex flex-wrap items-center justify-between gap-3">
                <span>{healthError}</span>
                <RetryRouteButton />
              </AlertDescription>
            </Alert>
          )}
          <EvaluationScorecards benchmark={benchmark} />
        </TabsContent>
      </Tabs>
    </div>
  );
}
