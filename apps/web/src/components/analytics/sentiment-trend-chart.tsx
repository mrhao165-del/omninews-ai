import { formatHourLabelVi } from "@/lib/formatters";
import type { DailyVolumeBucket, HourlySentimentBucket } from "@/lib/schemas";

interface ChartPoint {
  label: string;
  vi: number;
  en: number;
  total: number;
}

function buildChartPoints(
  hourlySeries: readonly HourlySentimentBucket[],
  dailySeries: readonly DailyVolumeBucket[],
  windowHours: number
): ChartPoint[] {
  if (windowHours <= 48 && hourlySeries.length > 0) {
    return hourlySeries.map((bucket) => ({
      label: formatHourLabelVi(bucket.hour_utc).slice(-5),
      vi: bucket.vi_articles,
      en: bucket.en_articles,
      total: bucket.total_articles,
    }));
  }
  if (dailySeries.length > 0) {
    return dailySeries.map((bucket) => ({
      label: bucket.date_utc.slice(5),
      vi: bucket.vi_articles,
      en: bucket.en_articles,
      total: bucket.total_articles,
    }));
  }
  return hourlySeries.map((bucket) => ({
    label: formatHourLabelVi(bucket.hour_utc).slice(-5),
    vi: bucket.vi_articles,
    en: bucket.en_articles,
    total: bucket.total_articles,
  }));
}

interface Coord {
  x: number;
  y: number;
}

function buildSmoothPaths(
  coords: readonly Coord[],
  baselineY: number
): {
  linePath: string;
  areaPath: string;
} {
  if (coords.length === 0) {
    return { linePath: "", areaPath: "" };
  }
  const first = coords[0];
  const last = coords[coords.length - 1];
  if (!first || !last) {
    return { linePath: "", areaPath: "" };
  }
  if (coords.length === 1) {
    const linePath = `M ${first.x - 4} ${first.y} L ${first.x + 4} ${first.y}`;
    const areaPath = `${linePath} L ${first.x + 4} ${baselineY} L ${first.x - 4} ${baselineY} Z`;
    return { linePath, areaPath };
  }

  let d = `M ${first.x.toFixed(1)} ${first.y.toFixed(1)}`;
  for (let i = 1; i < coords.length; i += 1) {
    const prev = coords[i - 1];
    const curr = coords[i];
    if (!prev || !curr) continue;
    const midX = ((prev.x + curr.x) / 2).toFixed(1);
    d += ` C ${midX} ${prev.y.toFixed(1)}, ${midX} ${curr.y.toFixed(1)}, ${curr.x.toFixed(1)} ${curr.y.toFixed(1)}`;
  }

  const areaPath = `${d} L ${last.x.toFixed(1)} ${baselineY.toFixed(1)} L ${first.x.toFixed(1)} ${baselineY.toFixed(1)} Z`;
  return { linePath: d, areaPath };
}

export function SentimentTrendChart({
  hourlySeries,
  dailySeries,
  windowHours,
  idPrefix = "pulse",
  heightClass = "h-[164px]",
}: {
  hourlySeries: readonly HourlySentimentBucket[];
  dailySeries: readonly DailyVolumeBucket[];
  windowHours: number;
  idPrefix?: string;
  heightClass?: string;
}) {
  const data = buildChartPoints(hourlySeries, dailySeries, windowHours);
  const enGradId = `${idPrefix}-en-grad`;
  const viGradId = `${idPrefix}-vi-grad`;

  if (data.length === 0) {
    return (
      <div
        className={`flex ${heightClass} w-full items-center justify-center rounded-lg border border-dashed border-border text-xs text-muted-foreground`}
      >
        Chưa có chuỗi thời gian bài viết trong khung giờ này.
      </div>
    );
  }

  const width = 480;
  const height = 176;
  const padLeft = 28;
  const padRight = 12;
  const padTop = 24;
  const padBottom = 24;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;
  const baselineY = padTop + plotH;

  const maxY = Math.max(1, ...data.map((pt) => Math.max(pt.vi, pt.en)));
  const niceMaxY = Math.ceil(maxY * 1.15);

  const getX = (idx: number) =>
    data.length === 1
      ? padLeft + plotW / 2
      : padLeft + (idx / (data.length - 1)) * plotW;

  const getY = (val: number) =>
    baselineY - (Math.max(0, val) / niceMaxY) * plotH;

  const enCoords: Coord[] = data.map((pt, idx) => ({
    x: getX(idx),
    y: getY(pt.en),
  }));
  const viCoords: Coord[] = data.map((pt, idx) => ({
    x: getX(idx),
    y: getY(pt.vi),
  }));

  const enPaths = buildSmoothPaths(enCoords, baselineY);
  const viPaths = buildSmoothPaths(viCoords, baselineY);

  const yTicks = [0, Math.round(niceMaxY / 2), niceMaxY];
  const xTickIndices =
    data.length <= 2
      ? data.map((_, idx) => idx)
      : [0, Math.floor((data.length - 1) / 2), data.length - 1];

  const latestPoint = data[data.length - 1] ?? null;

  return (
    <div className={`relative ${heightClass} w-full min-w-0 select-none`}>
      {latestPoint ? (
        <div className="pointer-events-none absolute top-0 right-1 flex items-center gap-2 font-mono text-[11px] tabular-nums">
          <span className="text-muted-foreground">{latestPoint.label}</span>
          <span className="text-source-en">EN {latestPoint.en}</span>
          <span className="text-source-vi">VI {latestPoint.vi}</span>
        </div>
      ) : null}

      <svg
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label="Biểu đồ nhịp độ đưa tin song ngữ Việt và Anh theo thời gian"
        className="size-full overflow-hidden"
      >
        <defs>
          <linearGradient id={enGradId} x1="0" y1="0" x2="0" y2="1">
            <stop offset="5%" stopColor="var(--source-en)" stopOpacity={0.32} />
            <stop offset="95%" stopColor="var(--source-en)" stopOpacity={0.02} />
          </linearGradient>
          <linearGradient id={viGradId} x1="0" y1="0" x2="0" y2="1">
            <stop offset="5%" stopColor="var(--source-vi)" stopOpacity={0.32} />
            <stop offset="95%" stopColor="var(--source-vi)" stopOpacity={0.02} />
          </linearGradient>
        </defs>

        {yTicks.map((tickVal) => {
          const yPos = getY(tickVal);
          return (
            <g key={tickVal}>
              <line
                x1={padLeft}
                y1={yPos}
                x2={width - padRight}
                y2={yPos}
                stroke="var(--border)"
                strokeDasharray="3 3"
              />
              <text
                x={padLeft - 6}
                y={yPos + 3}
                textAnchor="end"
                fill="var(--muted-foreground)"
                fontSize={10}
                className="font-mono tabular-nums"
              >
                {tickVal}
              </text>
            </g>
          );
        })}

        <path d={enPaths.areaPath} fill={`url(#${enGradId})`} />
        <path
          d={enPaths.linePath}
          fill="none"
          stroke="var(--source-en)"
          strokeWidth={2}
          strokeLinejoin="round"
        />

        <path d={viPaths.areaPath} fill={`url(#${viGradId})`} />
        <path
          d={viPaths.linePath}
          fill="none"
          stroke="var(--source-vi)"
          strokeWidth={2}
          strokeLinejoin="round"
        />

        {xTickIndices.map((idx) => {
          const pt = data[idx];
          if (!pt) return null;
          return (
            <text
              key={`${idx}-${pt.label}`}
              x={getX(idx)}
              y={height - 6}
              textAnchor={
                idx === 0
                  ? "start"
                  : idx === data.length - 1
                    ? "end"
                    : "middle"
              }
              fill="var(--muted-foreground)"
              fontSize={10}
              className="font-mono tabular-nums"
            >
              {pt.label}
            </text>
          );
        })}

        {data.map((pt, idx) => {
          const enCoord = enCoords[idx];
          const viCoord = viCoords[idx];
          if (!enCoord || !viCoord) return null;
          const bandW = plotW / Math.max(1, data.length);
          const rectLeft = Math.max(padLeft, enCoord.x - bandW / 2);
          const rectRight = Math.min(width - padRight, enCoord.x + bandW / 2);
          const rectWidth = Math.max(8, rectRight - rectLeft);
          return (
            <g key={`${idx}-${pt.label}-pt`} className="group">
              <line
                x1={enCoord.x}
                y1={padTop}
                x2={enCoord.x}
                y2={baselineY}
                stroke="var(--border)"
                strokeWidth={1}
                className="opacity-0 transition-opacity group-hover:opacity-100"
              />
              <circle
                cx={enCoord.x}
                cy={enCoord.y}
                r={3.5}
                fill="var(--source-en)"
                className="opacity-0 transition-opacity group-hover:opacity-100"
              />
              <circle
                cx={viCoord.x}
                cy={viCoord.y}
                r={3.5}
                fill="var(--source-vi)"
                className="opacity-0 transition-opacity group-hover:opacity-100"
              />
              <rect
                x={rectLeft}
                y={padTop}
                width={rectWidth}
                height={plotH}
                fill="transparent"
                role="graphics-symbol"
                aria-label={`${pt.label}: ${pt.en} bài EN, ${pt.vi} bài VI`}
              />
            </g>
          );
        })}
      </svg>
    </div>
  );
}
