"use client";

import * as React from "react";
import type { SearchScopeDays } from "@/lib/schemas";
import { z } from "zod";
import {
  AlertTriangle,
  ArrowUpRight,
  ChevronDown,
  ExternalLink,
  History,
  Layers,
  MessageSquarePlus,
  RotateCcw,
  SendHorizontal,
  SlidersHorizontal,
  Square,
  X,
} from "lucide-react";
import { toast } from "sonner";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
  SheetTrigger,
} from "@/components/ui/sheet";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import { AgentReasoningStepper } from "@/components/copilot/agent-reasoning-stepper";
import { StreamingAnswer } from "@/components/copilot/streaming-answer";
import { ThreadSidebar } from "@/components/copilot/thread-sidebar";
import { LangBadge, SafeExternalLink } from "@/components/shared/domain-badges";
import { ApiAbortError, getThreadHistory } from "@/lib/api-client";
import { consumeChatSseStream } from "@/lib/sse-stream";
import {
  loadSavedThreads,
  removeSavedThread,
  upsertSavedThread,
  type SavedThreadSummary,
} from "@/lib/thread-storage";
import type {
  AgentStepEvent,
  DoneEvent,
  RetrievalMode,
  RetrievedSource,
  ValidationReport,
} from "@/lib/schemas";

const ClusterUuidSchema = z.string().uuid();

function sanitizeClusterUuid(
  candidate: string | null | undefined
): string | null {
  if (!candidate) return null;
  const parsed = ClusterUuidSchema.safeParse(candidate.trim());
  return parsed.success ? parsed.data : null;
}

interface AssistantTurnState {
  id: string;
  role: "user" | "assistant";
  content: string;
  steps: AgentStepEvent[];
  sources: RetrievedSource[];
  validationReport: ValidationReport | null;
  doneTelemetry: DoneEvent | null;
  isStreaming: boolean;
  errorMessage: string | null;
}

const STARTER_PROMPTS = [
  "Diễn biến mới nhất về AI, bán dẫn và chính sách chip tuần qua là gì?",
  "Báo chí quốc tế và Việt Nam đánh giá thế nào về lãi suất Fed và tỷ giá?",
  "Tóm tắt những sự kiện kinh tế và công nghệ nổi bật nhất gần đây.",
];

export function CopilotWorkspace({
  scopes = [7],
  initialQuestion = "",
  initialClusterId = null,
  invalidClusterParam = false,
}: {
  scopes?: readonly SearchScopeDays[];
  initialQuestion?: string;
  initialClusterId?: string | null;
  invalidClusterParam?: boolean;
}) {
  const [scopeDays, setScopeDays] = React.useState<SearchScopeDays>(7);
  const [questionInput, setQuestionInput] = React.useState(initialQuestion);
  const [activeClusterId, setActiveClusterId] = React.useState<string | null>(
    () => sanitizeClusterUuid(initialClusterId)
  );
  const [showInvalidClusterNotice, setShowInvalidClusterNotice] =
    React.useState(invalidClusterParam);
  const [retrievalMode, setRetrievalMode] =
    React.useState<RetrievalMode>("full_hybrid_rerank");
  const [enableCorrectiveLoop, setEnableCorrectiveLoop] = React.useState(true);
  const [historyOpen, setHistoryOpen] = React.useState(false);

  const [threadId, setThreadId] = React.useState<string | null>(null);
  const [savedThreads, setSavedThreads] = React.useState<SavedThreadSummary[]>(
    []
  );
  const [loadingThreadId, setLoadingThreadId] = React.useState<string | null>(
    null
  );
  const [turns, setTurns] = React.useState<AssistantTurnState[]>([]);
  const [expandedSourceTurns, setExpandedSourceTurns] = React.useState<
    Record<string, boolean>
  >({});
  const [isStreaming, setIsStreaming] = React.useState(false);

  const mountedRef = React.useRef(true);
  const submittingRef = React.useRef(false);
  const abortControllerRef = React.useRef<AbortController | null>(null);
  const threadLoadAbortRef = React.useRef<AbortController | null>(null);
  const threadLoadSeqRef = React.useRef(0);
  const lastSubmittedQuestionRef = React.useRef<string>("");
  const endOfMessagesRef = React.useRef<HTMLDivElement | null>(null);

  React.useEffect(() => {
    mountedRef.current = true;
    setSavedThreads(loadSavedThreads());
    return () => {
      mountedRef.current = false;
      abortControllerRef.current?.abort();
      threadLoadAbortRef.current?.abort();
    };
  }, []);

  React.useEffect(() => {
    setQuestionInput(initialQuestion);
  }, [initialQuestion]);

  React.useEffect(() => {
    setActiveClusterId(sanitizeClusterUuid(initialClusterId));
    setShowInvalidClusterNotice(invalidClusterParam);
  }, [initialClusterId, invalidClusterParam]);

  React.useEffect(() => {
    endOfMessagesRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [turns.length]);

  const handleStopStreaming = React.useCallback(() => {
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    submittingRef.current = false;
    setIsStreaming(false);
    setTurns((prev) =>
      prev.map((turn) =>
        turn.isStreaming ? { ...turn, isStreaming: false } : turn
      )
    );
  }, []);

  const handleSubmitQuestion = React.useCallback(
    async (rawQuestion?: string) => {
      const cleanQ = (rawQuestion ?? questionInput).trim();
      if (!cleanQ || isStreaming || submittingRef.current) return;

      submittingRef.current = true;
      lastSubmittedQuestionRef.current = cleanQ;

      // Cancel pending historical thread load so it cannot overwrite the new turn
      threadLoadAbortRef.current?.abort();
      threadLoadSeqRef.current += 1;
      setLoadingThreadId(null);

      const safeClusterId = sanitizeClusterUuid(activeClusterId);
      const targetThreadId =
        threadId ??
        (typeof crypto !== "undefined" && "randomUUID" in crypto
          ? crypto.randomUUID()
          : `thread-${Date.now()}`);
      setThreadId(targetThreadId);

      if (!rawQuestion) {
        setQuestionInput("");
      }

      const now = Date.now();
      const userTurnId = `u-${now}`;
      const assistantTurnId = `a-${now + 1}`;

      setTurns((prev) => [
        ...prev,
        {
          id: userTurnId,
          role: "user",
          content: cleanQ,
          steps: [],
          sources: [],
          validationReport: null,
          doneTelemetry: null,
          isStreaming: false,
          errorMessage: null,
        },
        {
          id: assistantTurnId,
          role: "assistant",
          content: "",
          steps: [],
          sources: [],
          validationReport: null,
          doneTelemetry: null,
          isStreaming: true,
          errorMessage: null,
        },
      ]);

      setIsStreaming(true);
      const controller = new AbortController();
      abortControllerRef.current = controller;

      const patchAssistantTurn = (
        updater: (current: AssistantTurnState) => AssistantTurnState
      ) => {
        if (!mountedRef.current) return;
        setTurns((prev) =>
          prev.map((turn) =>
            turn.id === assistantTurnId ? updater(turn) : turn
          )
        );
      };

      try {
        const summary = await consumeChatSseStream({
          payload: {
            question: cleanQ,
            thread_id: targetThreadId,
            search_scope_days: scopeDays,
            retrieval_mode: retrievalMode,
            enable_corrective_loop: enableCorrectiveLoop,
            cluster_id: safeClusterId,
          },
          signal: controller.signal,
          onEvent: (evt) => {
            if (!mountedRef.current) return;
            if (evt.type === "agent_step") {
              patchAssistantTurn((turn) => ({
                ...turn,
                steps: [...turn.steps, evt],
              }));
            } else if (evt.type === "sources_selected") {
              patchAssistantTurn((turn) => ({
                ...turn,
                sources: evt.sources,
              }));
            } else if (evt.type === "token_delta") {
              patchAssistantTurn((turn) => ({
                ...turn,
                content: `${turn.content}${evt.delta}`,
              }));
            } else if (evt.type === "verification_report") {
              patchAssistantTurn((turn) => ({
                ...turn,
                validationReport: evt.report,
              }));
            } else if (evt.type === "done") {
              setThreadId(evt.thread_id);
              const updatedList = upsertSavedThread({
                thread_id: evt.thread_id,
                title: cleanQ.slice(0, 80),
                updated_at: new Date().toISOString(),
                cluster_id: safeClusterId,
              });
              setSavedThreads(updatedList);

              patchAssistantTurn((turn) => ({
                ...turn,
                content: evt.final_answer_vi.trim()
                  ? evt.final_answer_vi
                  : turn.content,
                doneTelemetry: evt,
                isStreaming: false,
              }));
            } else if (evt.type === "error") {
              patchAssistantTurn((turn) => ({
                ...turn,
                isStreaming: false,
                errorMessage: `[${evt.code}] ${evt.message}`,
              }));
            }
          },
        });

        if (mountedRef.current && summary.interrupted) {
          const interruptMsg =
            "Kết nối bị gián đoạn trước khi hoàn tất bước kiểm chứng trích dẫn.";
          patchAssistantTurn((turn) => ({
            ...turn,
            isStreaming: false,
            errorMessage: interruptMsg,
          }));
          toast.error(interruptMsg);
        }
      } catch (err: unknown) {
        if (!mountedRef.current || controller.signal.aborted) {
          return;
        }
        const msg =
          err instanceof Error
            ? err.message
            : "Đã mất kết nối tới Trợ lý AI.";
        patchAssistantTurn((turn) => ({
          ...turn,
          isStreaming: false,
          errorMessage: msg,
        }));
        toast.error(msg);
      } finally {
        submittingRef.current = false;
        if (abortControllerRef.current === controller) {
          abortControllerRef.current = null;
        }
        if (mountedRef.current) {
          setIsStreaming(false);
          patchAssistantTurn((turn) =>
            turn.isStreaming ? { ...turn, isStreaming: false } : turn
          );
        }
      }
    },
    [
      activeClusterId,
      enableCorrectiveLoop,
      isStreaming,
      questionInput,
      retrievalMode,
      scopeDays,
      threadId,
    ]
  );

  const handleSelectThread = async (selectedId: string) => {
    if (isStreaming) {
      handleStopStreaming();
    }

    threadLoadAbortRef.current?.abort();
    const controller = new AbortController();
    threadLoadAbortRef.current = controller;
    const reqSeq = ++threadLoadSeqRef.current;

    const savedMeta = savedThreads.find((t) => t.thread_id === selectedId);
    setLoadingThreadId(selectedId);

    try {
      const history = await getThreadHistory(selectedId, controller.signal);
      if (
        !mountedRef.current ||
        controller.signal.aborted ||
        reqSeq !== threadLoadSeqRef.current
      ) {
        return;
      }

      const lastAssistantIndex = [...history.messages]
        .reverse()
        .findIndex((m) => m.role === "assistant");
      const targetAssistantIdx =
        lastAssistantIndex >= 0
          ? history.messages.length - 1 - lastAssistantIndex
          : -1;

      const restoredTurns: AssistantTurnState[] = history.messages.map(
        (m, idx) => ({
          id: `restored-${selectedId}-${idx}`,
          role: m.role,
          content: m.content,
          steps: [],
          sources: idx === targetAssistantIdx ? history.last_sources : [],
          validationReport: null,
          doneTelemetry: null,
          isStreaming: false,
          errorMessage: null,
        })
      );

      setScopeDays(7);
      setThreadId(history.thread_id);
      setActiveClusterId(sanitizeClusterUuid(savedMeta?.cluster_id));
      setShowInvalidClusterNotice(false);
      setTurns(restoredTurns);
      setHistoryOpen(false);
    } catch (err: unknown) {
      if (
        err instanceof ApiAbortError ||
        controller.signal.aborted ||
        !mountedRef.current
      ) {
        return;
      }
      toast.error(
        err instanceof Error
          ? err.message
          : "Không thể khôi phục lịch sử cuộc trò chuyện."
      );
    } finally {
      if (mountedRef.current && reqSeq === threadLoadSeqRef.current) {
        setLoadingThreadId(null);
      }
    }
  };

  const handleNewThread = () => {
    if (isStreaming) handleStopStreaming();
    threadLoadAbortRef.current?.abort();
    threadLoadSeqRef.current += 1;
    setLoadingThreadId(null);
    setScopeDays(7);
    setThreadId(null);
    setActiveClusterId(null);
    setShowInvalidClusterNotice(false);
    setTurns([]);
    setQuestionInput("");
    setHistoryOpen(false);
  };

  const handleDeleteThread = (targetId: string) => {
    const next = removeSavedThread(targetId);
    setSavedThreads(next);
    if (threadId === targetId) {
      handleNewThread();
    }
  };

  const isCustomAdvancedConfig =
    retrievalMode !== "full_hybrid_rerank" || !enableCorrectiveLoop;

  const composerForm = (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        void handleSubmitQuestion();
      }}
      className="flex flex-col gap-2.5 rounded-2xl border border-border bg-card p-3.5 shadow-sm transition-colors focus-within:border-primary/55 focus-within:ring-2 focus-within:ring-primary/15"
    >
      <Textarea
        name="question"
        aria-label="Nhập câu hỏi nghiên cứu tin tức đa ngữ"
        placeholder="Hỏi bất kỳ điều gì về tin tức Việt Nam & Quốc tế…"
        value={questionInput}
        onChange={(e) => setQuestionInput(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            void handleSubmitQuestion();
          }
        }}
        rows={turns.length === 0 ? 3 : 2}
        className="min-h-14 resize-none border-0 bg-transparent p-1 text-[15px] leading-[1.6] shadow-none focus-visible:ring-0"
      />

      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border/70 pt-2.5">
        <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
          {scopes.length > 1 ? (
            <Select
              value={String(scopeDays)}
              onValueChange={(value) =>
                setScopeDays(scopes.find((days) => String(days) === value) ?? 7)
              }
              disabled={isStreaming}
            >
              <SelectTrigger aria-label="Phạm vi tìm kiếm" className="min-h-9 text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent position="popper">
                <SelectGroup>
                  {scopes.map((days) => (
                    <SelectItem key={days} value={String(days)}>
                      {days} ngày qua
                    </SelectItem>
                  ))}
                </SelectGroup>
              </SelectContent>
            </Select>
          ) : (
            <span>7 ngày qua</span>
          )}
          <span>
            {scopeDays > 7
              ? "Chỉ tìm các bài quan trọng còn lưu trữ ngoài 7 ngày gần nhất."
              : "Nhấn Enter để gửi"}
          </span>
        </div>

        {isStreaming ? (
          <Button
            type="button"
            variant="destructive"
            size="sm"
            className="min-h-10 rounded-lg lg:min-h-9"
            onClick={handleStopStreaming}
          >
            <Square data-icon="inline-start" aria-hidden="true" />
            Dừng lại
          </Button>
        ) : (
          <Button
            type="submit"
            size="sm"
            className="min-h-10 rounded-lg px-4 lg:min-h-9"
            disabled={!questionInput.trim()}
          >
            <SendHorizontal data-icon="inline-start" aria-hidden="true" />
            Hỏi ngay
          </Button>
        )}
      </div>
    </form>
  );

  return (
    <div className="container-reading flex min-h-[calc(100vh-3.25rem)] flex-col py-5 lg:py-7">
      <div
        className={
          turns.length > 0
            ? "mb-5 flex items-center justify-between gap-2 border-b border-border/70 pb-3"
            : "flex items-center justify-between gap-2 pb-2"
        }
      >
        <div className="flex items-center gap-2">
          <Sheet open={historyOpen} onOpenChange={setHistoryOpen}>
            <SheetTrigger asChild>
              <Button
                type="button"
                variant="outline"
                size="sm"
                className="min-h-10 gap-1.5 lg:min-h-9"
              >
                <History data-icon="inline-start" aria-hidden="true" />
                <span>Lịch sử</span>
                {savedThreads.length > 0 ? (
                  <Badge
                    variant="secondary"
                    className="h-5 px-1.5 font-mono text-[11px] tabular-nums"
                  >
                    {savedThreads.length}
                  </Badge>
                ) : null}
              </Button>
            </SheetTrigger>
            <SheetContent side="left" className="flex w-80 flex-col p-4">
              <SheetHeader className="pb-2 text-left">
                <SheetTitle className="text-base">
                  Lịch sử cuộc trò chuyện
                </SheetTitle>
                <SheetDescription className="text-xs">
                  Chọn lại phiên hỏi đáp trước đó để tiếp tục theo dõi.
                </SheetDescription>
              </SheetHeader>
              <div className="min-h-0 flex-1 pt-2">
                <ThreadSidebar
                  threads={savedThreads}
                  activeThreadId={threadId}
                  loadingThreadId={loadingThreadId}
                  onSelectThread={(id) => void handleSelectThread(id)}
                  onNewThread={handleNewThread}
                  onDeleteThread={handleDeleteThread}
                />
              </div>
            </SheetContent>
          </Sheet>

          {turns.length > 0 ? (
            <Button
              type="button"
              variant="ghost"
              size="sm"
              className="min-h-10 text-muted-foreground hover:text-foreground lg:min-h-9"
              onClick={handleNewThread}
            >
              <MessageSquarePlus data-icon="inline-start" aria-hidden="true" />
              Cuộc trò chuyện mới
            </Button>
          ) : null}
        </div>

        <Popover>
          <PopoverTrigger asChild>
            <Button
              type="button"
              variant="ghost"
              size="sm"
              className="min-h-10 gap-1.5 text-muted-foreground hover:text-foreground lg:min-h-9"
              aria-label="Mở cài đặt tìm kiếm nâng cao"
            >
              <SlidersHorizontal data-icon="inline-start" aria-hidden="true" />
              <span>Cài đặt</span>
              {isCustomAdvancedConfig ? (
                <span
                  aria-hidden="true"
                  className="size-1.5 rounded-full bg-primary"
                />
              ) : null}
            </Button>
          </PopoverTrigger>
          <PopoverContent
            align="end"
            className="w-80 max-w-[calc(100vw-2rem)] p-4"
          >
            <div className="flex flex-col gap-4">
              <div>
                <p className="text-sm font-semibold text-foreground">
                  Tùy chọn truy xuất nâng cao
                </p>
                <p className="mt-0.5 text-xs text-muted-foreground">
                  Mặc định hệ thống đã tối ưu sẵn cho độ chính xác cao nhất.
                </p>
              </div>

              <div className="flex flex-col gap-1.5">
                <span className="text-xs font-medium text-muted-foreground">
                  Chiến lược tìm nguồn tin
                </span>
                <Select
                  value={retrievalMode}
                  onValueChange={(v) => setRetrievalMode(v as RetrievalMode)}
                  disabled={isStreaming}
                >
                  <SelectTrigger
                    className="min-h-10 w-full text-xs"
                    aria-label="Chọn chiến lược truy xuất"
                  >
                    <SelectValue placeholder="Chế độ truy xuất" />
                  </SelectTrigger>
                  <SelectContent position="popper">
                    <SelectGroup>
                      <SelectItem value="full_hybrid_rerank">
                        Full Hybrid + ONNX Rerank (Khuyên dùng)
                      </SelectItem>
                      <SelectItem value="bilingual_hybrid_rrf">
                        Bilingual Hybrid RRF
                      </SelectItem>
                      <SelectItem value="naive_dense">
                        Naive Dense (Cơ bản)
                      </SelectItem>
                    </SelectGroup>
                  </SelectContent>
                </Select>
              </div>

              <Separator />

              <label
                htmlFor="corrective-rag-switch"
                className="flex min-h-10 cursor-pointer items-center justify-between gap-3 text-xs"
              >
                <div className="flex flex-col gap-0.5">
                  <span className="font-medium text-foreground">
                    Tự kiểm tra &amp; tìm thêm nguồn Web
                  </span>
                  <span className="text-muted-foreground">
                    Corrective RAG tự bổ sung khi thiếu bằng chứng
                  </span>
                </div>
                <Switch
                  id="corrective-rag-switch"
                  checked={enableCorrectiveLoop}
                  onCheckedChange={setEnableCorrectiveLoop}
                  disabled={isStreaming}
                />
              </label>
            </div>
          </PopoverContent>
        </Popover>
      </div>

      {showInvalidClusterNotice ? (
        <Alert className="mb-4">
          <AlertTriangle aria-hidden="true" />
          <AlertTitle>Đã bỏ qua mã cụm sự kiện không hợp lệ</AlertTitle>
          <AlertDescription className="flex flex-wrap items-center justify-between gap-2">
            <span>
              Đường dẫn chứa mã sự kiện không hợp lệ nên hệ thống đã tự chuyển
              sang chế độ tra cứu toàn bộ tin tức.
            </span>
            <Button
              type="button"
              variant="ghost"
              size="sm"
              className="max-lg:min-h-10"
              onClick={() => setShowInvalidClusterNotice(false)}
            >
              Đã hiểu
            </Button>
          </AlertDescription>
        </Alert>
      ) : null}

      {activeClusterId ? (
        <div className="mb-4 flex items-center justify-between gap-2 rounded-xl border border-source-bilingual/35 bg-source-bilingual-subtle px-3.5 py-2 text-xs text-foreground">
          <div className="flex items-center gap-2">
            <Layers
              aria-hidden="true"
              className="size-3.5 text-source-bilingual"
            />
            <span>
              Đang tập trung hỏi đáp trong cụm sự kiện{" "}
              <code className="font-mono font-semibold">
                {activeClusterId.slice(0, 8)}…
              </code>
            </span>
          </div>
          <Button
            type="button"
            variant="ghost"
            size="icon"
            className="size-10 lg:size-8"
            aria-label="Gỡ neo cụm sự kiện"
            onClick={() => setActiveClusterId(null)}
          >
            <X aria-hidden="true" />
          </Button>
        </div>
      ) : null}

      {turns.length === 0 ? (
        <section
          aria-label="Bắt đầu hỏi đáp cùng Trợ lý AI"
          className="my-auto flex flex-col gap-7 py-8 sm:py-12"
        >
          <div className="flex flex-col gap-2.5 text-center">
            <h1 className="font-editorial text-[28px] leading-[1.2] font-semibold text-foreground sm:text-[36px]">
              Hỏi đáp tin tức Việt Nam &amp; Quốc tế
            </h1>
            <p className="mx-auto max-w-[54ch] text-[14.5px] leading-[1.68] text-muted-foreground">
              Đặt câu hỏi bằng tiếng Việt — trợ lý sẽ đối chiếu nhiều tờ báo
              trong nước và quốc tế, rồi tổng hợp mạch lạc kèm trích dẫn bài gốc.
            </p>
          </div>

          {composerForm}

          <div className="flex flex-col gap-2.5">
            <span className="text-xs font-medium text-muted-foreground">
              Gợi ý câu hỏi nhanh
            </span>
            <div className="flex flex-col divide-y divide-border/70 overflow-hidden rounded-xl border border-border bg-card/65">
              {STARTER_PROMPTS.map((prompt) => (
                <button
                  key={prompt}
                  type="button"
                  onClick={() => void handleSubmitQuestion(prompt)}
                  className="group flex min-h-12 w-full cursor-pointer items-center justify-between gap-3 px-4 py-3 text-left text-[13.5px] leading-[1.55] text-foreground transition-colors hover:bg-muted/50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                >
                  <span>{prompt}</span>
                  <ArrowUpRight
                    aria-hidden="true"
                    className="size-4 shrink-0 text-muted-foreground transition-colors group-hover:text-primary"
                  />
                </button>
              ))}
            </div>
          </div>
        </section>
      ) : (
        <section
          aria-label="Nội dung cuộc trò chuyện"
          className="flex flex-1 flex-col justify-between gap-8"
        >
          <h1 className="sr-only">Hỏi đáp tin tức Việt Nam &amp; Quốc tế</h1>
          <div className="flex flex-col gap-8">
            {turns.map((turn, index) =>
              turn.role === "user" ? (
                <div
                  key={turn.id}
                  className={
                    index > 0 ? "border-t border-border/70 pt-6" : undefined
                  }
                >
                  <h2 className="font-editorial text-[22px] leading-[1.3] font-semibold text-foreground sm:text-[26px]">
                    {turn.content}
                  </h2>
                </div>
              ) : (
                <div key={turn.id} className="flex flex-col gap-5">
                  <AgentReasoningStepper
                    steps={turn.steps}
                    isStreaming={turn.isStreaming}
                    validationReport={turn.validationReport}
                    doneTelemetry={turn.doneTelemetry}
                  />

                  {turn.sources.length > 0 ? (
                    <div className="flex flex-col gap-2.5">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-foreground">
                          Nguồn báo chí đối chiếu ({turn.sources.length})
                        </span>
                        {turn.sources.length > 4 ? (
                          <button
                            type="button"
                            onClick={() =>
                              setExpandedSourceTurns((prev) => ({
                                ...prev,
                                [turn.id]: !prev[turn.id],
                              }))
                            }
                            className="inline-flex min-h-8 cursor-pointer items-center gap-1 text-xs font-medium text-primary hover:underline"
                          >
                            <span>
                              {expandedSourceTurns[turn.id]
                                ? "Thu gọn"
                                : `Xem tất cả ${turn.sources.length} nguồn`}
                            </span>
                            <ChevronDown
                              aria-hidden="true"
                              className={`size-3.5 transition-transform ${
                                expandedSourceTurns[turn.id] ? "rotate-180" : ""
                              }`}
                            />
                          </button>
                        ) : null}
                      </div>

                      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                        {(expandedSourceTurns[turn.id]
                          ? turn.sources
                          : turn.sources.slice(0, 4)
                        ).map((src) => (
                          <div
                            key={`${src.citation_id}-${src.article_id}-${src.chunk_index}`}
                            className="flex items-start justify-between gap-2 rounded-xl border border-border bg-card/85 px-3 py-2.5 text-xs transition-colors hover:border-foreground/20"
                          >
                            <div className="min-w-0 flex-1">
                              <div className="flex items-center gap-1.5">
                                <span className="font-mono text-[11px] font-semibold text-muted-foreground tabular-nums">
                                  [{src.citation_id}]
                                </span>
                                <LangBadge lang={src.lang} />
                                <span className="truncate font-medium text-foreground">
                                  {src.source_name}
                                </span>
                              </div>
                              <p className="mt-1 line-clamp-1 text-muted-foreground">
                                {src.title}
                              </p>
                            </div>

                            <SafeExternalLink
                              href={src.url}
                              className="inline-flex size-10 shrink-0 items-center justify-center rounded-md text-primary hover:bg-muted lg:size-8"
                            >
                              <ExternalLink
                                aria-hidden="true"
                                className="size-3.5"
                              />
                              <span className="sr-only">Mở {src.title}</span>
                            </SafeExternalLink>
                          </div>
                        ))}
                      </div>
                    </div>
                  ) : null}

                  <div className="flex flex-col gap-4">
                    <StreamingAnswer
                      content={turn.content}
                      sources={turn.sources}
                      isStreaming={turn.isStreaming}
                    />

                    {turn.errorMessage ? (
                      <Alert variant="destructive">
                        <AlertTriangle aria-hidden="true" />
                        <AlertTitle>Phản hồi bị gián đoạn</AlertTitle>
                        <AlertDescription className="flex flex-wrap items-center justify-between gap-2">
                          <span>
                            {turn.errorMessage} Nội dung đã hiển thị phía trên
                            vẫn được giữ nguyên.
                          </span>
                          <Button
                            type="button"
                            size="sm"
                            variant="outline"
                            className="max-lg:min-h-10"
                            onClick={() =>
                              void handleSubmitQuestion(
                                lastSubmittedQuestionRef.current
                              )
                            }
                          >
                            <RotateCcw
                              data-icon="inline-start"
                              aria-hidden="true"
                            />
                            Thử gửi lại
                          </Button>
                        </AlertDescription>
                      </Alert>
                    ) : null}
                  </div>
                </div>
              )
            )}

            <div ref={endOfMessagesRef} />
          </div>

          <div className="sticky bottom-3 pt-2">{composerForm}</div>
        </section>
      )}
    </div>
  );
}
