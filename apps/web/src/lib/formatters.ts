import type { LangCode, LangCoverage, SentimentLabel } from "@/lib/schemas";

const VN_DATE_TIME_FORMATTER = new Intl.DateTimeFormat("vi-VN", {
  timeZone: "Asia/Ho_Chi_Minh",
  day: "2-digit",
  month: "2-digit",
  hour: "2-digit",
  minute: "2-digit",
  hour12: false,
});

const VN_FULL_DATE_FORMATTER = new Intl.DateTimeFormat("vi-VN", {
  timeZone: "Asia/Ho_Chi_Minh",
  year: "numeric",
  month: "2-digit",
  day: "2-digit",
  hour: "2-digit",
  minute: "2-digit",
  hour12: false,
});

const VN_HOUR_FORMATTER = new Intl.DateTimeFormat("vi-VN", {
  timeZone: "Asia/Ho_Chi_Minh",
  day: "2-digit",
  month: "2-digit",
  hour: "2-digit",
  minute: "2-digit",
  hour12: false,
});

const VN_NUMBER_FORMATTER = new Intl.NumberFormat("vi-VN");

export function formatNumberVi(value: number): string {
  return VN_NUMBER_FORMATTER.format(value);
}

export function formatVietnamDateTime(iso: string): string {
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) {
    return iso;
  }
  return `${VN_DATE_TIME_FORMATTER.format(parsed)} (GMT+7)`;
}

export function formatVietnamFullDateTime(iso: string): string {
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) {
    return iso;
  }
  return `${VN_FULL_DATE_FORMATTER.format(parsed)} (GMT+7)`;
}

export function formatHourLabelVi(iso: string): string {
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) {
    return iso;
  }
  return VN_HOUR_FORMATTER.format(parsed);
}

export function formatDurationMs(ms: number): string {
  if (!Number.isFinite(ms) || ms < 0) return "0 ms";
  if (ms >= 1000) {
    return `${(ms / 1000).toFixed(2)}s`;
  }
  return `${Math.round(ms)} ms`;
}

export function formatLagMinutes(minutes: number | null): string | null {
  if (minutes === null || !Number.isFinite(minutes)) return null;
  if (minutes < 1) return "Dưới 1 phút";
  if (minutes < 60) return `${Math.round(minutes)} phút`;
  const hours = Math.floor(minutes / 60);
  const remMins = Math.round(minutes % 60);
  return remMins > 0 ? `${hours} giờ ${remMins} phút` : `${hours} giờ`;
}

const TOPIC_LABELS: Record<string, string> = {
  tech_ai: "Công nghệ & AI",
  finance_macro: "Tài chính & Vĩ mô",
  business: "Kinh doanh & Thị trường",
  world: "Thời sự Quốc tế",
};

export function getTopicLabelVi(topic: string): string {
  return TOPIC_LABELS[topic] ?? topic;
}

export function getSentimentLabelVi(label: SentimentLabel): string {
  switch (label) {
    case "positive":
      return "Tích cực";
    case "negative":
      return "Tiêu cực";
    default:
      return "Trung lập";
  }
}

export function getLangCoverageLabelVi(coverage: LangCoverage): string {
  switch (coverage) {
    case "bilingual":
      return "Song ngữ Việt & Quốc tế";
    case "en_only":
      return "Báo Quốc tế";
    default:
      return "Báo Việt Nam";
  }
}

export function getLangBadgeLabel(lang: LangCode): string {
  return lang === "en" ? "EN" : "VI";
}

const ENTITY_TYPE_LABELS: Record<string, string> = {
  organization: "Tổ chức",
  person: "Nhân vật",
  location: "Địa điểm",
  product_tech: "Công nghệ / Sản phẩm",
  financial_metric: "Chỉ số tài chính",
};

export function getEntityTypeLabelVi(entityType: string): string {
  return ENTITY_TYPE_LABELS[entityType] ?? entityType;
}

const REJECTION_REASON_LABELS: Record<string, string> = {
  http_error: "Lỗi HTTP nguồn tin",
  invalid_content_type: "Sai định dạng HTML",
  response_too_large: "Trang vượt quá 2 MB",
  unsafe_or_media_redirect: "Chặn redirect rác/bảo mật",
  extraction_empty: "Không trích xuất được nội dung",
  encoding_corrupted: "Lỗi font / mã hóa",
  paywall_or_bot_block: "Tường phí / Soft-404 / Captcha",
  invalid_title: "Tiêu đề rỗng hoặc lỗi",
  too_short: "Quá ngắn (< 400 ký tự / 65 từ)",
  low_prose_quality: "Ít câu / Toàn bảng số hoặc link",
  wrong_language: "Không phải tiếng Việt / Anh chuẩn",
  invalid_or_stale_date: "Ngày đăng lỗi hoặc quá 14 ngày",
  title_body_mismatch: "Lạc đề tiêu đề & nội dung",
  near_duplicate: "Tin trùng lặp gần (SimHash)",
  enrichment_failed: "Lỗi phân tích NLP / Vector",
  rejected_short: "Nội dung không đạt chuẩn",
};

export function formatRejectionReasonVi(reason: string): string {
  return REJECTION_REASON_LABELS[reason] ?? reason;
}

export function isSafeHttpUrl(rawUrl: string): boolean {
  try {
    const parsed = new URL(rawUrl.trim());
    return parsed.protocol === "http:" || parsed.protocol === "https:";
  } catch {
    return false;
  }
}
