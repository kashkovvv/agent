export type Skill = "clarification" | "testing" | "review";
export type Provider = "aicrew" | "openrouter" | "demo";
export type Settings = {
  provider: Provider;
  model: string;
  analysis: string;
  skills: Skill[];
  automatic: boolean;
  mode: "none" | "read" | "write" | "execute";
  project: string;
  create: boolean;
  ask: boolean;
  files: boolean;
  write_files: boolean;
  execute_tests: boolean;
  example: Skill;
};
export type Info = {
  models: Record<Exclude<Provider, "demo">, string[]>;
  examples: Record<Skill, string>;
  configured: Record<string, boolean>;
  workspace: string | null;
  root?: string;
  catalog: Record<string, { label: string; description: string }>;
  runtime: boolean;
};
export type Trace = {
  kind: string;
  name: string;
  status: string;
  ms: number;
  data: {
    hook?: string;
    decision?: string;
    changed?: boolean;
    role?: string;
    bytes?: number;
    diagnosis?: string;
    environment?: string;
    exit_code?: number;
    command?: string;
    dependencies?: string[];
    cases?: string[];
    tests?: {
      total: number;
      passed: number;
      failed: number;
      errors: number;
      skipped: number;
    };
    path?: string;
  };
  usage?: { input_tokens: number; output_tokens: number };
};
export type Run = {
  text: string;
  approval?: { action: string; id: string; target: string };
  status: "partial" | "running" | "waiting" | "done" | "error" | "cancelled";
  reply: string;
  questions: string[];
  error: string;
  events: Trace[];
  active?: { kind: string; name: string; phase: string; skill: string };
  ms: number;
};
export type Session = {
  grants?: string[];
  blocked?: number;
  folder?: string | null;
  id: string;
  settings: Settings;
  runs: Run[];
};
export const defaults: Settings = {
  provider: "aicrew",
  model: "nemo-think",
  analysis: "nemo-fast",
  automatic: true,
  mode: "execute",
  project: "",
  create: true,
  ask: true,
  skills: ["clarification", "review", "testing"],
  files: false,
  write_files: false,
  execute_tests: false,
  example: "clarification",
};
export async function api<T>(
  path: string,
  body?: unknown,
  method = body ? "POST" : "GET",
): Promise<T> {
  const res = await fetch("/api/" + path, {
    method,
    headers: { "X-Harness": "1", "Content-Type": "application/json" },
    body: body ? JSON.stringify(body) : undefined,
    signal: AbortSignal.timeout(10000),
  });
  const result = await res.json();
  if (!res.ok)
    throw new Error(
      typeof result.detail === "string"
        ? result.detail
        : "Проверьте параметры и размер сообщения.",
    );
  return result;
}
