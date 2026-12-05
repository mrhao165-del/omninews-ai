"use client";

import * as React from "react";
import { MessageSquarePlus, Trash2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { ScrollArea } from "@/components/ui/scroll-area";
import { formatVietnamDateTime } from "@/lib/formatters";
import type { SavedThreadSummary } from "@/lib/thread-storage";
import { cn } from "@/lib/utils";

export function ThreadSidebar({
  threads,
  activeThreadId,
  loadingThreadId,
  onSelectThread,
  onNewThread,
  onDeleteThread,
}: {
  threads: readonly SavedThreadSummary[];
  activeThreadId: string | null;
  loadingThreadId: string | null;
  onSelectThread: (threadId: string) => void;
  onNewThread: () => void;
  onDeleteThread: (threadId: string) => void;
}) {
  return (
    <div className="flex h-full flex-col gap-3">
      <Button
        type="button"
        variant="outline"
        className="min-h-10 w-full justify-start"
        onClick={onNewThread}
      >
        <MessageSquarePlus data-icon="inline-start" aria-hidden="true" />
        Cuộc trò chuyện mới
      </Button>

      <ScrollArea className="flex-1 pr-2">
        {threads.length === 0 ? (
          <p className="rounded-lg border border-dashed border-border p-4 text-xs leading-relaxed text-muted-foreground">
            Chưa có cuộc trò chuyện nào được lưu. Khi bạn đặt câu hỏi, lịch sử
            sẽ tự động lưu lại tại đây để tiện xem lại sau.
          </p>
        ) : (
          <ul className="flex flex-col gap-1.5">
            {threads.map((item) => {
              const active = activeThreadId === item.thread_id;
              const isLoading = loadingThreadId === item.thread_id;
              return (
                <li
                  key={item.thread_id}
                  className={cn(
                    "group flex items-center justify-between gap-1 rounded-lg border p-2 transition-colors",
                    active
                      ? "border-primary/40 bg-primary/10"
                      : "border-transparent hover:bg-muted/60"
                  )}
                >
                  <button
                    type="button"
                    disabled={isLoading}
                    onClick={() => onSelectThread(item.thread_id)}
                    className="flex min-h-10 min-w-0 flex-1 flex-col justify-center gap-0.5 text-left focus-visible:ring-2 focus-visible:ring-ring"
                  >
                    <span className="line-clamp-2 text-xs font-medium text-foreground">
                      {item.title}
                    </span>
                    <span className="text-[11px] text-muted-foreground tabular-nums">
                      {isLoading
                        ? "Đang tải…"
                        : formatVietnamDateTime(item.updated_at)}
                    </span>
                  </button>

                  <Button
                    type="button"
                    variant="ghost"
                    size="icon"
                    aria-label={`Xóa lịch sử phiên ${item.title}`}
                    onClick={() => onDeleteThread(item.thread_id)}
                    className="size-10 shrink-0 text-muted-foreground opacity-75 hover:text-destructive group-hover:opacity-100 lg:size-8"
                  >
                    <Trash2 aria-hidden="true" />
                  </Button>
                </li>
              );
            })}
          </ul>
        )}
      </ScrollArea>
    </div>
  );
}
