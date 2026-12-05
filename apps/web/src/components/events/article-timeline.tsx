import { Clock, ExternalLink, Flag } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import {
  LangBadge,
  SafeExternalLink,
  SentimentBadge,
} from "@/components/shared/domain-badges";
import { formatVietnamFullDateTime } from "@/lib/formatters";
import type { EventArticleItem } from "@/lib/schemas";

export function ArticleTimeline({
  articles,
  earliestSource,
}: {
  articles: readonly EventArticleItem[];
  earliestSource: string | null;
}) {
  const isMultiArticle = articles.length > 1;

  return (
    <section
      aria-label="Danh sách bài báo trong sự kiện"
      className="flex flex-col gap-4"
    >
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2 className="font-editorial text-[20px] leading-snug font-semibold text-foreground">
          {isMultiArticle
            ? `Diễn biến từ ${articles.length} bài báo`
            : "Bài báo nguồn"}
        </h2>
        {isMultiArticle ? (
          <span className="text-xs text-muted-foreground">
            Sắp xếp từ sớm nhất đến mới nhất
          </span>
        ) : null}
      </div>

      <ol
        className={
          isMultiArticle
            ? "relative flex flex-col gap-4 before:absolute before:top-6 before:bottom-6 before:left-[5px] before:w-[2px] before:bg-border before:content-['']"
            : "flex flex-col gap-4"
        }
      >
        {articles.map((article, idx) => {
          const isEarliest =
            isMultiArticle &&
            idx === 0 &&
            earliestSource !== null &&
            article.source_name === earliestSource;

          return (
            <li
              key={article.article_id}
              className={isMultiArticle ? "relative pl-7" : "relative"}
            >
              {isMultiArticle ? (
                <span
                  aria-hidden="true"
                  className={`absolute top-6 left-0 size-3 rounded-full border-2 border-background ${
                    article.lang === "en" ? "bg-source-en" : "bg-source-vi"
                  }`}
                />
              ) : null}

              <article className="flex flex-col gap-3 rounded-xl border border-border bg-card p-5">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <div className="flex flex-wrap items-center gap-2">
                    <LangBadge lang={article.lang} />
                    <span className="font-medium text-foreground">
                      {article.source_name}
                    </span>
                    <SentimentBadge
                      sentiment={article.sentiment_label}
                      score={article.sentiment_score}
                    />
                    {isEarliest ? (
                      <Badge
                        variant="outline"
                        className="gap-1 border-source-bilingual/35 bg-source-bilingual-subtle text-source-bilingual"
                      >
                        <Flag aria-hidden="true" className="size-3" />
                        Đưa tin sớm nhất
                      </Badge>
                    ) : null}
                  </div>

                  <span className="inline-flex items-center gap-1 text-muted-foreground tabular-nums">
                    <Clock aria-hidden="true" className="size-3" />
                    {formatVietnamFullDateTime(article.published_at)}
                  </span>
                </div>

                <h3 className="font-editorial text-[18px] leading-[1.36] font-semibold text-foreground">
                  <SafeExternalLink
                    href={article.url}
                    className="inline-flex min-h-10 items-center gap-1.5 transition-colors hover:text-primary lg:min-h-0 lg:items-start"
                  >
                    <span>{article.title}</span>
                    <ExternalLink
                      aria-hidden="true"
                      className="mt-1.5 size-3.5 shrink-0 opacity-70"
                    />
                  </SafeExternalLink>
                </h3>

                {article.lead_excerpt ? (
                  <p className="max-w-[68ch] text-[14.5px] leading-[1.68] text-muted-foreground">
                    {article.lead_excerpt}
                  </p>
                ) : null}

                {article.entities.length > 0 || article.author ? (
                  <div className="flex flex-wrap items-center justify-between gap-2 pt-1 text-xs text-muted-foreground">
                    <div className="flex flex-wrap items-center gap-1.5">
                      {article.entities.slice(0, 4).map((ent) => (
                        <span
                          key={`${article.article_id}-${ent.normalized_key}`}
                          className="rounded-md bg-muted/60 px-2 py-0.5 text-[11px] text-muted-foreground"
                        >
                          {ent.canonical_name}
                        </span>
                      ))}
                    </div>

                    {article.author ? <span>Tác giả: {article.author}</span> : null}
                  </div>
                ) : null}
              </article>
            </li>
          );
        })}
      </ol>
    </section>
  );
}
