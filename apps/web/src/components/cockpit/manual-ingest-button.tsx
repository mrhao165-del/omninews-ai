"use client";

import * as React from "react";
import { useRouter } from "next/navigation";
import { Loader2, ShieldCheck } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { ManualIngestTriggerResponseSchema } from "@/lib/schemas";

export function ManualIngestButton({
  initialRunning = false,
}: {
  initialRunning?: boolean;
}) {
  const router = useRouter();
  const [running, setRunning] = React.useState(initialRunning);

  const handleClick = async () => {
    if (running) return;
    setRunning(true);
    try {
      const resp = await fetch("/api/ingest/trigger", {
        method: "POST",
        headers: { Accept: "application/json" },
      });
      const raw: unknown = await resp.json().catch(() => null);
      const parsed = ManualIngestTriggerResponseSchema.safeParse(raw);
      const msg = parsed.success
        ? parsed.data.message
        : "Không thể kích hoạt quét tin mới.";

      if (!resp.ok) {
        if (resp.status === 409) {
          toast.info(msg);
        } else {
          toast.error(msg);
        }
        return;
      }

      if (parsed.success && parsed.data.articles_inserted > 0) {
        toast.success(msg);
      } else {
        toast.info(msg);
      }
      router.refresh();
    } catch {
      toast.error("Không thể kết nối tới máy chủ để quét tin mới.");
    } finally {
      setRunning(false);
    }
  };

  return (
    <Button
      type="button"
      size="sm"
      variant="outline"
      disabled={running}
      onClick={() => void handleClick()}
      className="min-h-9 max-lg:min-h-10 gap-1.5"
    >
      {running ? (
        <Loader2 aria-hidden="true" className="size-3.5 animate-spin" />
      ) : (
        <ShieldCheck aria-hidden="true" className="size-3.5 text-primary" />
      )}
      {running ? "Đang quét & kiểm định…" : "Quét tin mới ngay"}
    </Button>
  );
}
