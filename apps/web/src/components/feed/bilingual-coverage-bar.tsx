export function BilingualCoverageBar({
  viCount,
  enCount,
  posCount,
  neuCount,
  negCount,
}: {
  viCount: number;
  enCount: number;
  posCount: number;
  neuCount: number;
  negCount: number;
}) {
  const langTotal = Math.max(1, viCount + enCount);
  const enPct = (enCount / langTotal) * 100;
  const viPct = (viCount / langTotal) * 100;

  const sentTotal = Math.max(1, posCount + neuCount + negCount);
  const posPct = (posCount / sentTotal) * 100;
  const neuPct = (neuCount / sentTotal) * 100;
  const negPct = (negCount / sentTotal) * 100;

  return (
    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
      <div className="flex flex-col gap-1">
        <div className="flex items-center justify-between font-mono text-[11px] tabular-nums">
          <span className="text-source-en">Quốc tế [EN]: {enCount}</span>
          <span className="text-source-vi">Trong nước [VI]: {viCount}</span>
        </div>
        <div
          role="img"
          aria-label={`Tỷ lệ nguồn tin: ${enCount} bài tiếng Anh, ${viCount} bài tiếng Việt`}
          className="flex h-2 w-full overflow-hidden rounded-full bg-muted"
        >
          <div style={{ width: `${enPct}%` }} className="bg-source-en" />
          <div style={{ width: `${viPct}%` }} className="bg-source-vi" />
        </div>
      </div>

      <div className="flex flex-col gap-1">
        <div className="flex items-center justify-between font-mono text-[11px] tabular-nums">
          <span className="text-sentiment-positive">Tích cực {posCount}</span>
          <span className="text-muted-foreground">Trung lập {neuCount}</span>
          <span className="text-sentiment-negative">Tiêu cực {negCount}</span>
        </div>
        <div
          role="img"
          aria-label={`Sắc thái: ${posCount} tích cực, ${neuCount} trung lập, ${negCount} tiêu cực`}
          className="flex h-2 w-full overflow-hidden rounded-full bg-muted"
        >
          <div style={{ width: `${posPct}%` }} className="bg-sentiment-positive" />
          <div style={{ width: `${neuPct}%` }} className="bg-sentiment-neutral/60" />
          <div style={{ width: `${negPct}%` }} className="bg-sentiment-negative" />
        </div>
      </div>
    </div>
  );
}
