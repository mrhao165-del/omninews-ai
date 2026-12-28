import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { revalidatePath, revalidateTag } from "next/cache";
import { NextResponse } from "next/server";

export const maxDuration = 60;

const INSECURE_PLACEHOLDERS = new Set([
  "dev-local-ingest-secret",
  "changeme",
  "secret",
  "password",
]);

function resolveServerIngestSecret(): string {
  const fromEnv = process.env.INGEST_SECRET?.trim();
  if (fromEnv) return fromEnv;

  // Monorepo dev fallback: mirror apps/api env_file=("../../.env", ".env") strictly server-side
  const candidates = [
    path.resolve(process.cwd(), ".env"),
    path.resolve(process.cwd(), "../../.env"),
  ];
  for (const filePath of candidates) {
    if (!existsSync(filePath)) continue;
    try {
      const content = readFileSync(filePath, "utf-8");
      for (const line of content.split(/\r?\n/)) {
        const match = /^INGEST_SECRET=(.*)$/.exec(line.trim());
        if (match && match[1]) {
          const cleaned = match[1].trim().replace(/^['"]|['"]$/g, "");
          if (cleaned) return cleaned;
        }
      }
    } catch {
      // Ignore unreadable env file
    }
  }
  return "";
}

function resolveApiBaseUrl(): string {
  const configured =
    process.env.API_INTERNAL_BASE_URL?.trim() ||
    process.env.NEXT_PUBLIC_API_BASE_URL?.trim() ||
    "http://127.0.0.1:8000";
  return configured.replace(/\/+$/, "");
}

function isWebManualIngestAllowed(): boolean {
  const flag = process.env.ENABLE_WEB_MANUAL_INGEST?.trim().toLowerCase();
  if (flag === "false" || flag === "0" || flag === "no") {
    return false;
  }
  if (flag === "true" || flag === "1" || flag === "yes") {
    return true;
  }
  return process.env.NODE_ENV !== "production";
}

function isSameOriginRequest(request: Request): boolean {
  const secFetchSite = request.headers.get("sec-fetch-site")?.toLowerCase();
  if (secFetchSite && secFetchSite !== "same-origin" && secFetchSite !== "none") {
    return false;
  }

  const host = (
    request.headers.get("x-forwarded-host") ||
    request.headers.get("host") ||
    ""
  ).toLowerCase();
  const origin = request.headers.get("origin");
  if (origin && host) {
    try {
      const parsedOrigin = new URL(origin);
      if (parsedOrigin.host.toLowerCase() !== host) {
        return false;
      }
    } catch {
      return false;
    }
  }
  return true;
}

export async function POST(request: Request) {
  if (!isWebManualIngestAllowed()) {
    return NextResponse.json(
      {
        status: "forbidden",
        articles_inserted: 0,
        rejected_short_or_invalid: 0,
        duplicates_skipped: 0,
        rejection_reasons: {},
        message: "Chức năng kích hoạt quét tin từ Web đã bị tắt bởi cấu hình máy chủ.",
      },
      { status: 403 }
    );
  }

  if (!isSameOriginRequest(request)) {
    return NextResponse.json(
      {
        status: "forbidden",
        articles_inserted: 0,
        rejected_short_or_invalid: 0,
        duplicates_skipped: 0,
        rejection_reasons: {},
        message: "Yêu cầu không hợp lệ (khác nguồn gốc).",
      },
      { status: 403 }
    );
  }

  const secret = resolveServerIngestSecret();
  if (
    !secret ||
    (process.env.NODE_ENV === "production" &&
      INSECURE_PLACEHOLDERS.has(secret.toLowerCase()))
  ) {
    return NextResponse.json(
      {
        status: "unavailable",
        articles_inserted: 0,
        rejected_short_or_invalid: 0,
        duplicates_skipped: 0,
        rejection_reasons: {},
        message: "Chưa cấu hình INGEST_SECRET an toàn trên máy chủ Web.",
      },
      { status: 503 }
    );
  }

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 55_000);

  try {
    const upstream = await fetch(`${resolveApiBaseUrl()}/api/v1/admin/ingest`, {
      method: "POST",
      signal: controller.signal,
      redirect: "follow",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
        "X-Ingest-Secret": secret,
      },
      body: JSON.stringify({
        max_per_source: 6,
        max_new_articles: 4,
        respect_schedule: false,
        force: true,
      }),
    });

    if (upstream.status === 409) {
      return NextResponse.json(
        {
          status: "already_running",
          articles_inserted: 0,
          rejected_short_or_invalid: 0,
          duplicates_skipped: 0,
          rejection_reasons: {},
          message: "Hệ thống đang trong đợt quét tin mới, vui lòng đợi giây lát.",
        },
        { status: 409 }
      );
    }

    if (!upstream.ok) {
      const errText = await upstream.text().catch(() => "");
      return NextResponse.json(
        {
          status: "error",
          articles_inserted: 0,
          rejected_short_or_invalid: 0,
          duplicates_skipped: 0,
          rejection_reasons: {},
          message:
            upstream.status === 401
              ? "Xác thực INGEST_SECRET giữa Web và API không khớp."
              : `Máy chủ API trả về lỗi (${upstream.status})${errText ? "." : "."}`,
        },
        { status: upstream.status >= 500 ? 502 : upstream.status }
      );
    }

    const report = (await upstream.json()) as {
      run_id?: string;
      status?: string;
      articles_inserted?: number;
      rejected_short_or_invalid?: number;
      duplicates_skipped?: number;
      rejection_reasons?: Record<string, number>;
    };

    const inserted = report.articles_inserted ?? 0;
    const rejected = report.rejected_short_or_invalid ?? 0;
    const dupes = report.duplicates_skipped ?? 0;

    revalidateTag("news-feed");
    revalidatePath("/");
    revalidatePath("/trends");

    return NextResponse.json({
      status: report.status ?? "completed",
      run_id: report.run_id,
      articles_inserted: inserted,
      rejected_short_or_invalid: rejected,
      duplicates_skipped: dupes,
      rejection_reasons: report.rejection_reasons ?? {},
      message:
        inserted > 0
          ? `Đã cập nhật +${inserted} bài đạt chuẩn (lọc bỏ ${rejected} bài không đạt, bỏ qua ${dupes} bài trùng).`
          : `Nguồn tin chưa có bài mới (đã lọc ${rejected} bài không đạt, ${dupes} bài trùng).`,
    });
  } catch {
    return NextResponse.json(
      {
        status: "offline",
        articles_inserted: 0,
        rejected_short_or_invalid: 0,
        duplicates_skipped: 0,
        rejection_reasons: {},
        message: "Không thể kết nối tới máy chủ Backend API để quét tin mới.",
      },
      { status: 502 }
    );
  } finally {
    clearTimeout(timeout);
  }
}
