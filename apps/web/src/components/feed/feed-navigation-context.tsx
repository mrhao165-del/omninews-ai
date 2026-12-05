"use client";

import * as React from "react";
import { usePathname, useRouter } from "next/navigation";
import { cn } from "@/lib/utils";

export interface OptimisticFilterPatch {
  topic?: string | null;
  entity?: string | null;
  lang_coverage?: string | null;
  sentiment?: string | null;
  hours?: string | null;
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
  effectiveHours,
  autoWidenedFrom24h,
  children,
}: {
  currentQueryString: string;
  effectiveHours: 6 | 24 | 168;
  autoWidenedFrom24h: boolean;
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
          topic: null,
          entity: null,
          lang_coverage: null,
          sentiment: null,
          hours: null,
        });
        startTransition(() => {
          router.push(pathname, { scroll: false });
        });
        return;
      }

      const next = new URLSearchParams(
        options?.baseQueryString ?? latestQueryRef.current
      );

      // Keep the auto-widened 168h window across subsequent filter clicks so
      // the server avoids repeating the empty 24h -> 168h double round-trip.
      if (
        autoWidenedFrom24h &&
        effectiveHours === 168 &&
        !next.has("hours") &&
        patch.hours === undefined
      ) {
        next.set("hours", "168");
      }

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
    [autoWidenedFrom24h, effectiveHours, pathname, router]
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
