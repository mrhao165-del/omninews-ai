import Link from "next/link";
import { Clock } from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  Empty,
  EmptyContent,
  EmptyDescription,
  EmptyHeader,
  EmptyMedia,
  EmptyTitle,
} from "@/components/ui/empty";

export default function EventClusterNotFoundPage() {
  return (
    <div className="mx-auto flex min-h-[65vh] max-w-xl items-center justify-center px-4 py-12">
      <Empty className="border border-border bg-card">
        <EmptyHeader>
          <EmptyMedia variant="icon">
            <Clock aria-hidden="true" />
          </EmptyMedia>
          <EmptyTitle>
            Cụm sự kiện không còn tồn tại hoặc đã quá hạn lưu trữ 7 ngày
          </EmptyTitle>
          <EmptyDescription>
            OmniNews AI tự động lưu giữ các bản tin trong 7 ngày gần nhất để đảm
            bảo dữ liệu luôn mới. Cụm sự kiện bạn mở có thể đã được dọn dẹp theo
            chu kỳ hoặc đường dẫn không hợp lệ.
          </EmptyDescription>
        </EmptyHeader>
        <EmptyContent>
          <Button className="max-lg:min-h-10" asChild>
            <Link href="/">Quay lại Bảng tin 7 ngày</Link>
          </Button>
        </EmptyContent>
      </Empty>
    </div>
  );
}
