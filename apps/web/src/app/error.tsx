"use client";

import * as React from "react";
import Link from "next/link";
import { AlertTriangle, RotateCcw } from "lucide-react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";

export default function GlobalErrorBoundary({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  return (
    <div className="mx-auto flex min-h-[60vh] max-w-2xl flex-col items-center justify-center gap-6 px-4 py-12">
      <Alert variant="destructive">
        <AlertTriangle aria-hidden="true" />
        <AlertTitle>Đã xảy ra sự cố hiển thị dữ liệu</AlertTitle>
        <AlertDescription>
          {error.message ||
            "Không thể kết nối hoặc xử lý dữ liệu từ OmniNews API. Vui lòng kiểm tra kết nối máy chủ Backend và thử lại."}
        </AlertDescription>
      </Alert>

      <div className="flex flex-wrap items-center gap-3">
        <Button type="button" className="max-lg:min-h-10" onClick={reset}>
          <RotateCcw data-icon="inline-start" aria-hidden="true" />
          Thử tải lại
        </Button>
        <Button variant="outline" className="max-lg:min-h-10" asChild>
          <Link href="/">Về Bản Tin Song Ngữ</Link>
        </Button>
      </div>
    </div>
  );
}
