// Typed client for the labd HTTP API.
import type { ApiKey, EnhancerSettings, GalleryFilter, Item, Job, Kind, SchedulerState, User } from "./types";
import { StudioApi } from "./studio";
import { TrainingApi } from "./training";

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

export interface JobInput {
  item?: number;
  job?: number;
  output?: number;
  [data: string]: unknown; // per-input data, for example role or crop
}

export interface JobRequest {
  kind: string;
  params: Record<string, unknown>;
  inputs?: Record<string, JobInput[]>;
  count?: number;
}

export interface Page {
  items: Item[];
  next: number | null;
}

export const PAGE_SIZE = 60;

export class Api {
  constructor(private fetcher: typeof fetch = (...args) => fetch(...args)) {}

  /** Called when the session ended (HTTP 401), so the app can show the login. */
  onUnauthorized: () => void = () => {};

  studio = new StudioApi((method, path, body) => this.call(method, path, body));
  training = new TrainingApi(<T>(method: string, path: string, body?: unknown, signal?: AbortSignal) => this.call<T>(method, path, body, signal));

  private async call<T>(method: string, path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
    const init: RequestInit = { method, ...(signal ? { signal } : {}) };
    if (body instanceof Blob) {
      init.body = body;
    } else if (body !== undefined) {
      init.body = JSON.stringify(body);
      init.headers = { "Content-Type": "application/json" };
    }
    const res = await this.fetcher(path, init);
    const data = await res.json().catch(() => ({}));
    if (res.status === 401 && path !== "/api/auth/login") this.onUnauthorized();
    if (!res.ok) throw new ApiError(res.status, data.error ?? `HTTP ${res.status}`);
    return data as T;
  }

  me = () => this.call<User>("GET", "/api/auth/me");
  login = (name: string, password: string) => this.call<User>("POST", "/api/auth/login", { name, password });
  logout = () => this.call("POST", "/api/auth/logout");
  changePassword = (current: string, next: string) => this.call("PUT", "/api/auth/password", { current, new: next });
  keys = () => this.call<{ keys: ApiKey[] }>("GET", "/api/auth/keys").then((r) => r.keys);
  createKey = (name: string) => this.call<ApiKey & { key: string }>("POST", "/api/auth/keys", { name });
  deleteKey = (id: number) => this.call("DELETE", `/api/auth/keys/${id}`);
  users = () => this.call<{ users: User[] }>("GET", "/api/users").then((r) => r.users);
  createUser = (name: string, password: string, admin: boolean) => this.call<User>("POST", "/api/users", { name, password, admin });
  updateUser = (id: number, change: { password?: string; admin?: boolean; disabled?: boolean }) => this.call("PUT", `/api/users/${id}`, change);

  promptGuide = (path: string) => this.call<{ rules: string; advice?: string; examples?: { title: string; instruction: string }[] }>("GET", path);
  kinds = () => this.call<{ kinds: Kind[] }>("GET", "/api/kinds").then((r) => r.kinds);
  jobs = () => this.call<{ jobs: Job[] }>("GET", "/api/jobs").then((r) => r.jobs);
  job = (id: number, signal?: AbortSignal) => this.call<Job & { outputs: Item[] }>("GET", `/api/jobs/${id}`, undefined, signal);
  queue = (req: JobRequest) => this.call<{ jobs: number[] }>("POST", "/api/jobs", req).then((r) => r.jobs);
  cancel = (id: number) => this.call("DELETE", `/api/jobs/${id}`);
  move = (id: number, before: number | null) => this.call("POST", `/api/jobs/${id}/move`, { before });
  retry = (id: number) => this.call<{ id: number }>("POST", `/api/jobs/${id}/retry`).then((r) => r.id);
  retryAll = (ids: number[]) => this.call<{ jobs: number[] }>("POST", "/api/jobs/retry", { jobs: ids }).then((r) => r.jobs);
  scheduler = () => this.call<SchedulerState>("GET", "/api/scheduler");
  setPaused = (paused: boolean) => this.call<SchedulerState>("PUT", "/api/scheduler", { paused });

  items(f: GalleryFilter, before?: number, limit = PAGE_SIZE): Promise<Page> {
    const q = new URLSearchParams();
    if (f.media) q.set("media", f.media);
    if (f.kind) q.set("kind", f.kind);
    if (f.origin) q.set("origin", f.origin);
    if (f.favorites) q.set("favorites", "1");
    if (f.q) q.set("q", f.q);
    if (before) q.set("before", String(before));
    q.set("limit", String(limit));
    return this.call("GET", `/api/items?${q}`);
  }
  item = (id: number) => this.call<Item & { job?: Job }>("GET", `/api/items/${id}`);
  favorite = (id: number, favorite: boolean) => this.call("PUT", `/api/items/${id}/favorite`, { favorite });
  remove = (id: number) => this.call("DELETE", `/api/items/${id}`);
  prune = (through: number) => this.call<{ deleted: number }>("POST", "/api/items/prune", { through }).then((r) => r.deleted);
  upload = (file: Blob) => this.call<Item>("POST", "/api/uploads", file);

  settings = () => this.call<{ enhancer: EnhancerSettings }>("GET", "/api/settings").then((r) => r.enhancer);
  saveSettings = (s: { base_url: string; model: string; api_key?: string }) =>
    this.call<{ enhancer: EnhancerSettings }>("PUT", "/api/settings", { enhancer: s }).then((r) => r.enhancer);
  models = (baseURL?: string) =>
    this.call<{ models: { id: string; vision: boolean | null }[] }>("POST", "/api/enhance/models", { base_url: baseURL ?? "" })
      .then((r) => r.models);
  enhance = (body: { kind: string; prompt: string; context?: Record<string, unknown>; images?: { item: number; label: string; role: string }[] }) => {
    // The prompt has its own field; repeating it can overflow the 8 KiB settings context.
    const { prompt: _prompt, ...context } = body.context ?? {};
    return this.call<{ prompt: string; model: string; rules_sha256: string }>("POST", "/api/enhance",
      { ...body, ...(body.context ? { context } : {}) });
  };
}
