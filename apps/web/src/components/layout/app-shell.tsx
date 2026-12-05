"use client";

import * as React from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  ChevronLeft,
  ChevronRight,
  Menu,
  Newspaper,
  Radar,
  SlidersHorizontal,
  Sparkles,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Separator } from "@/components/ui/separator";
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
  SheetTrigger,
} from "@/components/ui/sheet";
import { TopSystemStatusBar } from "@/components/layout/top-status-bar";
import { isEvaluationSystemEnabled } from "@/lib/features";
import { cn } from "@/lib/utils";

interface NavItem {
  href: string;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
  matchPrefix?: string;
}

const PRIMARY_NAV_ITEMS: NavItem[] = [
  {
    href: "/",
    label: "Tin tức hôm nay",
    icon: Newspaper,
    matchPrefix: "/events",
  },
  {
    href: "/research",
    label: "Hỏi trợ lý AI",
    icon: Sparkles,
  },
];

const SECONDARY_NAV_ITEMS: NavItem[] = [
  {
    href: "/system",
    label: "Hệ thống & Đánh giá",
    icon: SlidersHorizontal,
  },
];

function SidebarNavContent({
  collapsed = false,
  onNavigate,
}: {
  collapsed?: boolean;
  onNavigate?: () => void;
}) {
  const pathname = usePathname();
  const showEvalNav = isEvaluationSystemEnabled();

  const renderNavLink = (item: NavItem) => {
    const isExact = pathname === item.href;
    const isSub =
      item.matchPrefix !== undefined && pathname.startsWith(item.matchPrefix);
    const active =
      isExact ||
      isSub ||
      (item.href !== "/" && pathname.startsWith(item.href));
    const Icon = item.icon;

    return (
      <Link
        key={item.href}
        href={item.href}
        prefetch={true}
        onClick={onNavigate}
        title={collapsed ? item.label : undefined}
        aria-current={active ? "page" : undefined}
        className={cn(
          "relative flex min-h-10 items-center gap-2.5 rounded-lg px-3 py-2 text-[13.5px] font-medium transition-colors focus-visible:ring-2 focus-visible:ring-ring",
          active
            ? "bg-sidebar-accent text-foreground"
            : "text-muted-foreground hover:bg-sidebar-accent/60 hover:text-foreground",
          collapsed && "justify-center px-2"
        )}
      >
        {active && !collapsed ? (
          <span
            aria-hidden="true"
            className="absolute left-0 top-2 bottom-2 w-[3px] rounded-r-full bg-primary"
          />
        ) : null}
        <Icon
          aria-hidden="true"
          className={cn(
            "size-4 shrink-0",
            active ? "text-primary" : "text-muted-foreground"
          )}
        />
        {!collapsed ? <span className="truncate">{item.label}</span> : null}
      </Link>
    );
  };

  return (
    <div className="flex h-full flex-col justify-between gap-4 py-4">
      <div className="flex flex-col gap-5">
        <Link
          href="/"
          onClick={onNavigate}
          className={cn(
            "mx-2 flex min-h-10 items-center gap-2.5 rounded-lg px-2 py-1.5 transition-colors hover:bg-sidebar-accent/70 focus-visible:ring-2 focus-visible:ring-ring",
            collapsed && "justify-center px-1"
          )}
        >
          <div className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-primary/14 text-primary">
            <Radar aria-hidden="true" className="size-4" />
          </div>
          {!collapsed ? (
            <div className="flex min-w-0 flex-col">
              <span
                translate="no"
                className="font-editorial truncate text-[16px] font-semibold leading-tight text-sidebar-foreground"
              >
                OmniNews AI
              </span>
              <span className="truncate text-[11px] leading-tight text-muted-foreground">
                Tin tức Việt – Quốc tế
              </span>
            </div>
          ) : null}
        </Link>

        <nav aria-label="Điều hướng chính" className="flex flex-col gap-1 px-2">
          {PRIMARY_NAV_ITEMS.map(renderNavLink)}
        </nav>
      </div>

      {showEvalNav ? (
        <div className="flex flex-col gap-2 px-2">
          <Separator />
          <nav aria-label="Điều hướng kỹ thuật" className="flex flex-col gap-1 pt-1">
            {SECONDARY_NAV_ITEMS.map(renderNavLink)}
          </nav>
        </div>
      ) : null}
    </div>
  );
}

export function AppShell({ children }: { children: React.ReactNode }) {
  const [collapsed, setCollapsed] = React.useState(false);
  const [mobileOpen, setMobileOpen] = React.useState(false);

  return (
    <div className="flex min-h-screen w-full bg-background text-foreground">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:top-3 focus:left-3 focus:z-50 focus:inline-flex focus:min-h-10 focus:items-center focus:rounded-md focus:bg-primary focus:px-3 focus:py-2 focus:text-sm focus:font-medium focus:text-primary-foreground"
      >
        Chuyển tới nội dung chính
      </a>

      <aside
        aria-label="Thanh bên"
        className={cn(
          "hidden shrink-0 flex-col border-r border-sidebar-border bg-sidebar transition-[width] duration-200 md:flex",
          collapsed ? "w-16" : "w-[232px]"
        )}
      >
        <div className="sticky top-0 flex h-screen flex-col">
          <div className="flex-1 overflow-y-auto">
            <SidebarNavContent collapsed={collapsed} />
          </div>
          <div className="border-t border-sidebar-border p-2">
            <Button
              type="button"
              variant="ghost"
              size="icon"
              onClick={() => setCollapsed((prev) => !prev)}
              aria-label={
                collapsed
                  ? "Mở rộng thanh điều hướng"
                  : "Thu gọn thanh điều hướng"
              }
              className="mx-auto flex size-10 text-muted-foreground hover:text-foreground"
            >
              {collapsed ? (
                <ChevronRight aria-hidden="true" />
              ) : (
                <ChevronLeft aria-hidden="true" />
              )}
            </Button>
          </div>
        </div>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <TopSystemStatusBar
          mobileMenuTrigger={
            <Sheet open={mobileOpen} onOpenChange={setMobileOpen}>
              <SheetTrigger asChild>
                <Button
                  type="button"
                  variant="ghost"
                  size="icon"
                  className="size-10 md:hidden"
                  aria-label="Mở menu điều hướng"
                >
                  <Menu aria-hidden="true" />
                </Button>
              </SheetTrigger>
              <SheetContent side="left" className="w-64 p-0">
                <SheetHeader className="sr-only">
                  <SheetTitle>Điều hướng OmniNews AI</SheetTitle>
                  <SheetDescription>
                    {isEvaluationSystemEnabled()
                      ? "Chuyển đổi giữa Tin tức hôm nay, Hỏi trợ lý AI và Hệ thống & Đánh giá"
                      : "Chuyển đổi giữa Tin tức hôm nay và Hỏi trợ lý AI"}
                  </SheetDescription>
                </SheetHeader>
                <SidebarNavContent onNavigate={() => setMobileOpen(false)} />
              </SheetContent>
            </Sheet>
          }
        />

        <main id="main-content" className="min-w-0 flex-1 overflow-x-hidden">
          {children}
        </main>
      </div>
    </div>
  );
}
