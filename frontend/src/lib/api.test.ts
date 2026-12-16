import { describe, expect, it } from "vitest";
import { Api, ApiError } from "./api";

function fakeFetch(answers: Record<string, { status?: number; body: unknown }>) {
  const calls: { url: string; init?: RequestInit }[] = [];
  const fetch = async (url: string, init?: RequestInit) => {
    calls.push({ url, init });
    const key = `${init?.method ?? "GET"} ${url}`;
    const answer = answers[key];
    if (!answer) throw new Error("unexpected " + key);
    return new Response(JSON.stringify(answer.body), { status: answer.status ?? 200, headers: { "Content-Type": "application/json" } });
  };
  return { fetch: fetch as typeof globalThis.fetch, calls };
}

describe("api client", () => {
  it("builds gallery queries", async () => {
    const { fetch, calls } = fakeFetch({ "GET /api/items?origin=job&favorites=1&before=40&limit=60": { body: { items: [], next: null } } });
    const page = await new Api(fetch).items({ origin: "job", favorites: true }, 40);
    expect(page).toEqual({ items: [], next: null });
    expect(calls).toHaveLength(1);
  });

  it("sends JSON and reports server errors with their message", async () => {
    const { fetch, calls } = fakeFetch({
      "POST /api/jobs": { body: { jobs: [7, 8] }, status: 201 },
      "DELETE /api/jobs/7": { body: { error: "the job is not in a state that allows this" }, status: 409 },
    });
    const api = new Api(fetch);
    expect(await api.queue({ kind: "mock.image", params: { prompt: "x" }, count: 2 })).toEqual([7, 8]);
    expect(JSON.parse(calls[0].init?.body as string)).toEqual({ kind: "mock.image", params: { prompt: "x" }, count: 2 });
    const err = (await api.cancel(7).catch((e) => e)) as ApiError;
    expect(err).toBeInstanceOf(ApiError);
    expect(err.status).toBe(409);
    expect(err.message).toBe("the job is not in a state that allows this");
  });

  it("reads and sets the pause of the queue", async () => {
    const { fetch, calls } = fakeFetch({
      "GET /api/scheduler": { body: { paused: false, worker: "h3" } },
      "PUT /api/scheduler": { body: { paused: true, worker: "h3" } },
    });
    const api = new Api(fetch);
    expect(await api.scheduler()).toEqual({ paused: false, worker: "h3" });
    expect(await api.setPaused(true)).toEqual({ paused: true, worker: "h3" });
    expect(JSON.parse(calls[1].init?.body as string)).toEqual({ paused: true });
  });

  it("sends enhancement context once without duplicating a long prompt or mutating the draft", async () => {
    const result = { prompt: "An enhanced MOSS caption.", model: "text-model", rules_sha256: "pinned" };
    const { fetch, calls } = fakeFetch({ "POST /api/enhance": { body: result } });
    const prompt = "狐".repeat(16000);
    const context = { prompt, width: 1536, height: 1024, model: "kromoss-v1", loras: [] };
    const body = { kind: "moss.t2i", prompt, context };
    expect(await new Api(fetch).enhance(body)).toEqual(result);
    const sent = JSON.parse(calls[0].init?.body as string);
    expect(sent.context).not.toHaveProperty("prompt");
    expect(sent.context).toEqual({ width: 1536, height: 1024, model: "kromoss-v1", loras: [] });
    expect(sent.kind).toBe("moss.t2i");
    expect(sent.prompt.length).toBe(16000);
    expect(JSON.stringify(sent.context).length).toBeLessThan(8192);
    expect(context.prompt).toBe(prompt);
  });

  it("uploads raw file bodies", async () => {
    const { fetch, calls } = fakeFetch({ "POST /api/uploads": { status: 201, body: { id: 3 } } });
    const file = new Blob(["png"], { type: "image/png" });
    expect((await new Api(fetch).upload(file)).id).toBe(3);
    expect(calls[0].init?.body).toBe(file);
  });
});
