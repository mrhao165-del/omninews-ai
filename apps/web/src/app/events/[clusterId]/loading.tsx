import { Skeleton } from "@/components/ui/skeleton";

export default function EventDetailLoading() {
  return (
    <div
      className="mx-auto flex w-full max-w-6xl flex-col gap-6 p-4 lg:p-6"
      aria-busy="true"
    >
      <div className="flex flex-col gap-3">
        <Skeleton className="h-8 w-44 rounded-lg" />
        <Skeleton className="h-9 w-3/4 rounded-lg" />
        <Skeleton className="h-5 w-1/2 rounded-lg" />
      </div>
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <Skeleton className="h-72 rounded-xl lg:col-span-8" />
        <Skeleton className="h-72 rounded-xl lg:col-span-4" />
      </div>
    </div>
  );
}
