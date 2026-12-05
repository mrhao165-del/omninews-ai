import { Cpu, Database, HardDrive, Server, ShieldCheck } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { Separator } from "@/components/ui/separator";
import { ManualIngestButton } from "@/components/cockpit/manual-ingest-button";
import {
  formatNumberVi,
  formatRejectionReasonVi,
  formatVietnamDateTime,
} from "@/lib/formatters";
import type { SystemHealthResponse } from "@/lib/schemas";

const LOCAL_RAM_BUDGET_MB = 6144;
const PROD_RAM_BUDGET_MB = 16384;

export function SystemTelemetryPanel({
  health,
}: {
  health: SystemHealthResponse;
}) {
  const ramBudgetMb =
    health.app_env === "production" ? PROD_RAM_BUDGET_MB : LOCAL_RAM_BUDGET_MB;
  const ramPct = Math.min(
    100,
    Math.round((health.process_rss_mb / ramBudgetMb) * 100)
  );
  const models = Object.values(health.nlp.models);

  return (
    <section
      aria-label="Giám sát hạ tầng và ONNX Runtime"
      className="grid grid-cols-1 gap-4 lg:grid-cols-12"
    >
      <Card className="lg:col-span-5">
        <CardHeader>
          <CardTitle className="font-editorial flex items-center gap-2 text-[18px] leading-snug font-semibold">
            <HardDrive aria-hidden="true" className="size-4 text-primary" />
            Tài Nguyên Tiến Trình &amp; Hạ Tầng
          </CardTitle>
          <CardDescription>
            {health.app_env === "production"
              ? "Định mức Production Hugging Face Spaces 16 GB RAM"
              : "Định mức RAM tối đa local 6 GB (Production HF Spaces 16 GB)"}
          </CardDescription>
        </CardHeader>

        <CardContent className="flex flex-col gap-4 text-xs">
          <div className="flex flex-col gap-2">
            <div className="flex items-center justify-between font-mono tabular-nums">
              <span className="text-muted-foreground">Process RSS Live</span>
              <span className="font-semibold text-foreground">
                {health.process_rss_mb.toFixed(1)} MB / {ramBudgetMb} MB
              </span>
            </div>
            <Progress value={ramPct} aria-label="Mức tiêu thụ RAM tiến trình" />
          </div>

          <Separator />

          <div className="grid grid-cols-2 gap-3 font-mono tabular-nums">
            <div className="rounded-lg border border-border bg-muted/30 p-2.5">
              <span className="text-[11px] text-muted-foreground">PostgreSQL</span>
              <p className="mt-0.5 font-semibold text-foreground">
                {health.postgres_connected ? "Đã kết nối" : "Mất kết nối"}
              </p>
              <p className="mt-0.5 text-[11px] text-muted-foreground">
                {formatNumberVi(health.total_articles)} bài •{" "}
                {formatNumberVi(health.total_clusters)} cụm
              </p>
            </div>

            <div className="rounded-lg border border-border bg-muted/30 p-2.5">
              <span className="text-[11px] text-muted-foreground">Qdrant Hybrid</span>
              <p className="mt-0.5 font-semibold text-foreground">
                {health.qdrant.points_count} chunks
              </p>
              <p className="mt-0.5 text-[11px] text-muted-foreground">
                {health.qdrant.vectors.join("+")} /{" "}
                {health.qdrant.sparse_vectors.join("+") || "sparse"}
              </p>
            </div>
          </div>

          <div className="flex flex-col gap-1.5">
            <div className="flex items-center gap-1.5 font-medium text-foreground">
              <Server aria-hidden="true" className="size-3.5 text-primary" />
              <span>Chuỗi LLM Failover Cascade</span>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {health.llm_providers.map((provider, idx) => (
                <Badge
                  key={provider}
                  variant={idx === 0 ? "default" : "secondary"}
                  className="font-mono text-[11px]"
                >
                  {idx + 1}. {provider}
                </Badge>
              ))}
            </div>
          </div>

          {health.last_ingestion ? (
            <div className="flex flex-col gap-2.5 rounded-lg border border-border bg-background/60 p-3 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 font-medium text-foreground">
                  <ShieldCheck aria-hidden="true" className="size-3.5 text-primary" />
                  Tự động cập nhật &amp; Bộ lọc 8 tầng
                </span>
                <div className="flex items-center gap-1.5">
                  <Badge
                    variant="outline"
                    className={
                      health.auto_ingest?.enabled
                        ? "border-sentiment-positive/40 bg-sentiment-positive-subtle text-[10px] text-sentiment-positive"
                        : "text-[10px]"
                    }
                  >
                    {health.auto_ingest?.running
                      ? "ĐANG QUÉT"
                      : health.auto_ingest?.enabled
                        ? `Mỗi ${health.auto_ingest.interval_minutes}p`
                        : "Thủ công"}
                  </Badge>
                  <ManualIngestButton
                    initialRunning={Boolean(health.auto_ingest?.running)}
                  />
                </div>
              </div>

              <p className="font-mono text-[11px] text-muted-foreground tabular-nums">
                Đợt gần nhất:{" "}
                <strong className="text-foreground">
                  +{health.last_ingestion.articles_inserted} bài đạt chuẩn
                </strong>{" "}
                • Đã chặn{" "}
                <strong className="text-foreground">
                  {health.last_ingestion.rejected_short_or_invalid} bài rác/lỗi
                </strong>{" "}
                (Parse{" "}
                {(health.last_ingestion.parse_success_rate * 100).toFixed(1)}%)
                lúc {formatVietnamDateTime(health.last_ingestion.started_at)}
              </p>

              {Object.keys(health.last_ingestion.rejection_reasons).length > 0 ? (
                <div className="flex flex-wrap gap-1.5">
                  {Object.entries(health.last_ingestion.rejection_reasons).map(
                    ([reasonKey, count]) => (
                      <Badge
                        key={reasonKey}
                        variant="secondary"
                        className="font-mono text-[10px] tabular-nums"
                      >
                        {formatRejectionReasonVi(reasonKey)}: {count}
                      </Badge>
                    )
                  )}
                </div>
              ) : null}

              {health.auto_ingest?.next_run_at ? (
                <p className="font-mono text-[11px] text-muted-foreground tabular-nums">
                  Lần quét tự động kế tiếp:{" "}
                  <span className="text-foreground">
                    {formatVietnamDateTime(health.auto_ingest.next_run_at)}
                  </span>
                </p>
              ) : null}
            </div>
          ) : (
            <div className="flex items-center justify-between gap-2 rounded-lg border border-border bg-background/60 p-3 text-xs">
              <span className="text-muted-foreground">
                Chưa ghi nhận đợt quét nào.
              </span>
              <ManualIngestButton
                initialRunning={Boolean(health.auto_ingest?.running)}
              />
            </div>
          )}
        </CardContent>
      </Card>

      <Card className="lg:col-span-7">
        <CardHeader>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <CardTitle className="font-editorial flex items-center gap-2 text-[18px] leading-snug font-semibold">
                <Cpu aria-hidden="true" className="size-4 text-source-bilingual" />
                ONNX Runtime INT8 Multilingual Models
              </CardTitle>
              <CardDescription>
                Suy luận CPU không cần GPU ({health.nlp.intra_op_threads} luồng
                ONNX • {health.nlp.worker_concurrency} worker pool)
              </CardDescription>
            </div>
            <Badge variant="outline" className="gap-1 font-mono text-xs">
              <Database aria-hidden="true" className="size-3.5" />
              Checkpointer: {health.checkpointer_backend}
            </Badge>
          </div>
        </CardHeader>

        <CardContent>
          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
            {models.map((mdl) => (
              <div
                key={mdl.name}
                className="flex flex-col justify-between gap-2 rounded-lg border border-border bg-muted/30 p-3 text-xs"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="truncate font-mono font-semibold text-foreground">
                    {mdl.name}
                  </span>
                  <Badge
                    variant="outline"
                    className={
                      mdl.loaded
                        ? "border-sentiment-positive/40 bg-sentiment-positive-subtle text-[10px] text-sentiment-positive"
                        : "border-sentiment-negative/40 bg-sentiment-negative-subtle text-[10px] text-sentiment-negative"
                    }
                  >
                    {mdl.loaded ? "LOADED" : "UNLOADED"}
                  </Badge>
                </div>

                <div className="flex items-center justify-between font-mono text-[11px] text-muted-foreground tabular-nums">
                  <span>{mdl.quantized_int8 ? "INT8 Quantized" : "FP32/FP16"}</span>
                  <span>{mdl.size_mb.toFixed(1)} MB</span>
                </div>
              </div>
            ))}
          </div>
        </CardContent>
      </Card>
    </section>
  );
}
