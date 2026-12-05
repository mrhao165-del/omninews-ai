import Link from "next/link";
import { SearchX } from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  Empty,
  EmptyContent,
  EmptyDescription,
  EmptyHeader,
  EmptyMedia,
  EmptyTitle,
} from "@/components/ui/empty";

export default function NotFoundPage() {
  return (
    <div className="mx-auto flex min-h-[65vh] max-w-xl items-center justify-center px-4 py-12">
      <Empty className="border border-border bg-card">
        <EmptyHeader>
          <EmptyMedia variant="icon">
            <SearchX aria-hidden="true" />
          </EmptyMedia>
          <EmptyTitle>Không tìm thấy cụm sự kiện hoặc trang yêu cầu</EmptyTitle>
          <EmptyDescription>
            Đường dẫn có thể đã thay đổi hoặc mã cụm sự kiện không còn tồn tại trong cơ sở dữ liệu.
          </EmptyDescription>
        </EmptyHeader>
        <EmptyContent>
          <Button className="max-lg:min-h-10" asChild>
            <Link href="/">Quay về Bản Tin Song Ngữ</Link>
          </Button>
        </EmptyContent>
      </Empty>
    </div>
  );
}
