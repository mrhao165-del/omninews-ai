import Link from "next/link";
import { AlertTriangle, ChevronLeft, ChevronRight, Newspaper } from "lucide-react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import {
  Empty,
  EmptyContent,
  EmptyDescription,
  EmptyHeader,
  EmptyMedia,
  EmptyTitle,
} from "@/components/ui/empty";
import { ArticleCard } from "@/components/feed/article-card";
import { RetryRouteButton } from "@/components/shared/retry-route-button";
import { formatNumberVi } from "@/lib/formatters";
import type { ArticleListResponse } from "@/lib/schemas";

export function ArticleList({
  articles,
  error,
  buildPageHref,
}: {
  articles: ArticleListResponse | null;
  error: string | null;
  buildPageHref: (targetPage: number) => string;
}) {
  if (error || !articles) {
    return (
      <Alert variant="destructive">
        <AlertTriangle aria-hidden="true" />
        <AlertTitle>Không thể tải danh sách bài báo</AlertTitle>
        <AlertDescription className="flex flex-wrap items-center justify-between gap-3">
          <span>
            {error ?? "Không thể kết nối máy chủ dữ liệu."} Vui lòng kiểm tra
            kết nối API và thử lại.
          </span>
          <RetryRouteButton />
        </AlertDescription>
      </Alert>
    );
  }

  if (articles.items.length === 0) {
    return (
      <Empty className="border border-border bg-card py-12">
        <EmptyHeader>
          <EmptyMedia variant="icon">
            <Newspaper aria-hidden="true" />
          </EmptyMedia>
          <EmptyTitle>Không tìm thấy bài báo phù hợp</EmptyTitle>
          <EmptyDescription>
            Thử mở rộng khung thời gian sang 7 ngày hoặc xóa bớt bộ lọc để xem
            toàn bộ bản tin mới nhất.
          </EmptyDescription>
        </EmptyHeader>
        <EmptyContent>
          <Button variant="outline" className="max-lg:min-h-10" asChild>
            <Link href="/" prefetch={false}>
              Xem toàn bộ tin 7 ngày
            </Link>
          </Button>
        </EmptyContent>
      </Empty>
    );
  }

  return (
    <section
      aria-label="Danh sách bài báo trong 7 ngày gần nhất"
      className="flex flex-col gap-5"
    >
      <div className="flex flex-col gap-4">
        {articles.items.map((article) => (
          <ArticleCard key={article.id} article={article} />
        ))}
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-border pt-4">
        <span className="text-xs text-muted-foreground">
          Hiển thị{" "}
          <strong className="font-mono font-medium text-foreground tabular-nums">
            {formatNumberVi(articles.items.length)}
          </strong>{" "}
          /{" "}
          <strong className="font-mono font-medium text-foreground tabular-nums">
            {formatNumberVi(articles.total)}
          </strong>{" "}
          bài báo · Trang{" "}
          <span className="font-mono text-foreground tabular-nums">
            {articles.page}
          </span>
        </span>

        {articles.page > 1 || articles.has_next ? (
          <div className="flex items-center gap-2">
            {articles.page > 1 ? (
              <Button
                variant="outline"
                size="sm"
                className="max-lg:min-h-10"
                asChild
              >
                <Link
                  href={buildPageHref(articles.page - 1)}
                  prefetch={false}
                >
                  <ChevronLeft data-icon="inline-start" aria-hidden="true" />
                  Trang trước
                </Link>
              </Button>
            ) : null}

            {articles.has_next ? (
              <Button
                variant="outline"
                size="sm"
                className="max-lg:min-h-10"
                asChild
              >
                <Link
                  href={buildPageHref(articles.page + 1)}
                  prefetch={false}
                >
                  Trang tiếp theo
                  <ChevronRight data-icon="inline-end" aria-hidden="true" />
                </Link>
              </Button>
            ) : null}
          </div>
        ) : null}
      </div>
    </section>
  );
}
