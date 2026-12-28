"use client";

import * as React from "react";
import { usePathname, useRouter } from "next/navigation";
import { cn } from "@/lib/utils";

export interface OptimisticFilterPatch {
  view?: string | null;
  topic?: string | null;
  entity?: string | null;
  lang?: string | null;
  lang_coverage?: string | null;
  sentiment?: string | null;
  hours?: string | null;
  q?: string | null;
}

interface FeedNavigationContextValue {
  isPending: boolean;
  pendingPatch: OptimisticFilterPatch | null;
  navigateWithFilters: (
    patch: Record<string, string | null>,
    options?: { baseQueryString?: string; resetAll?: boolean }
  ) => void;
}

const FeedNavigationContext =
  React.createContext<FeedNavigationContextValue | null>(null);

export function FeedNavigationProvider({
  currentQueryString,
  children,
}: {
  currentQueryString: string;
  children: React.ReactNode;
}) {
  const router = useRouter();
  const pathname = usePathname();
  const [isPending, startTransition] = React.useTransition();
  const [pendingPatch, setPendingPatch] =
    React.useState<OptimisticFilterPatch | null>(null);
  const latestQueryRef = React.useRef(currentQueryString);

  React.useEffect(() => {
    latestQueryRef.current = currentQueryString;
    setPendingPatch(null);
  }, [currentQueryString]);

  const navigateWithFilters = React.useCallback(
    (
      patch: Record<string, string | null>,
      options?: { baseQueryString?: string; resetAll?: boolean }
    ) => {
      if (options?.resetAll) {
        latestQueryRef.current = "";
        setPendingPatch({
          view: null,
          topic: null,
          entity: null,
          lang: null,
          lang_coverage: null,
          sentiment: null,
          hours: null,
          q: null,
        });
        startTransition(() => {
          router.push(pathname, { scroll: false });
        });
        return;
      }

      const next = new URLSearchParams(
        options?.baseQueryString ?? latestQueryRef.current
      );

      for (const [key, val] of Object.entries(patch)) {
        if (!val || val === "all") {
          next.delete(key);
        } else {
          next.set(key, val);
        }
      }
      next.set("page", "1");

      const qs = next.toString();
      latestQueryRef.current = qs;

      setPendingPatch((prev) => ({
        ...prev,
        ...patch,
      }));

      startTransition(() => {
        router.push(qs ? `${pathname}?${qs}` : pathname, { scroll: false });
      });
    },
    [pathname, router]
  );

  const value = React.useMemo<FeedNavigationContextValue>(
    () => ({
      isPending,
      pendingPatch,
      navigateWithFilters,
    }),
    [isPending, pendingPatch, navigateWithFilters]
  );

  return (
    <FeedNavigationContext.Provider value={value}>
      {children}
    </FeedNavigationContext.Provider>
  );
}

export function useFeedNavigation(): FeedNavigationContextValue {
  const ctx = React.useContext(FeedNavigationContext);
  if (!ctx) {
    throw new Error(
      "useFeedNavigation must be used within a FeedNavigationProvider"
    );
  }
  return ctx;
}

export function FeedTransitionContainer({
  children,
}: {
  children: React.ReactNode;
}) {
  const { isPending } = useFeedNavigation();
  return (
    <div
      aria-busy={isPending || undefined}
      className={cn(
        "transition-opacity duration-150",
        isPending && "opacity-60"
      )}
    >
      {children}
    </div>
  );
}
