import { fetchJsonWithSchema } from "@/lib/api-client";
import { SearchScopeDaysSchema } from "@/lib/schemas";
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
  const scopes = await fetchJsonWithSchema(
    "/api/v1/chat/scopes",
    z.array(SearchScopeDaysSchema),
    { cache: "no-store", timeoutMs: 1500 }
  ).catch(() => [7] as const);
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
      scopes={scopes}
      initialQuestion={initialQuestion}
      initialClusterId={initialClusterId}
      invalidClusterParam={invalidClusterParam}
    />
  );
}
