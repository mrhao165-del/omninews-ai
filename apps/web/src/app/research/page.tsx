import { z } from "zod";
import { CopilotWorkspace } from "@/components/copilot/copilot-workspace";

export const dynamic = "force-dynamic";

const UuidParamSchema = z.string().uuid();

function firstParam(val: string | string[] | undefined): string | undefined {
  if (Array.isArray(val)) return val[0];
  return val;
}

export default async function ResearchCopilotPage({
  searchParams,
}: {
  searchParams: Promise<Record<string, string | string[] | undefined>>;
}) {
  const resolved = await searchParams;
  const initialQuestion = firstParam(resolved.q)?.trim() ?? "";
  const rawCluster = firstParam(resolved.cluster_id)?.trim() ?? "";
  const parsedCluster = rawCluster
    ? UuidParamSchema.safeParse(rawCluster)
    : null;

  const initialClusterId =
    parsedCluster && parsedCluster.success ? parsedCluster.data : null;
  const invalidClusterParam = Boolean(rawCluster && !initialClusterId);

  return (
    <CopilotWorkspace
      initialQuestion={initialQuestion}
      initialClusterId={initialClusterId}
      invalidClusterParam={invalidClusterParam}
    />
  );
}
