import { NextResponse } from "next/server";
import type { NextRequest } from "next/server";
import { isEvaluationSystemEnabled } from "@/lib/features";

export function middleware(request: NextRequest) {
  if (!isEvaluationSystemEnabled()) {
    // Rewrite to a non-existent path so Next.js renders app/not-found.tsx with a real HTTP 404
    // before system/loading.tsx can stream an HTTP 200 header.
    return NextResponse.rewrite(new URL("/__eval_disabled_404", request.url));
  }
  return NextResponse.next();
}

export const config = {
  matcher: ["/system", "/system/:path*"],
};
