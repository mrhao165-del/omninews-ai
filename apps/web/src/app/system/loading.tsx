import { Skeleton } from "@/components/ui/skeleton";

export default function SystemCockpitLoading() {
  return (
    <div className="mx-auto flex max-w-7xl flex-col gap-6 p-4 lg:p-6">
      <Skeleton className="h-14 w-96" />
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <Skeleton className="h-72 rounded-xl lg:col-span-5" />
        <Skeleton className="h-72 rounded-xl lg:col-span-7" />
      </div>
      <Skeleton className="h-80 rounded-xl" />
    </div>
  );
}
