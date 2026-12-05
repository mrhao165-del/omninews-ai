"use client";

import * as React from "react";
import { useRouter } from "next/navigation";
import { RotateCcw } from "lucide-react";
import { Button } from "@/components/ui/button";

export function RetryRouteButton({
  label = "Thử kết nối lại",
}: {
  label?: string;
}) {
  const router = useRouter();
  const [pending, setPending] = React.useState(false);

  return (
    <Button
      type="button"
      variant="outline"
      size="sm"
      className="max-lg:min-h-10"
      disabled={pending}
      onClick={() => {
        setPending(true);
        router.refresh();
        window.setTimeout(() => setPending(false), 600);
      }}
    >
      <RotateCcw data-icon="inline-start" aria-hidden="true" />
      {label}
    </Button>
  );
}
