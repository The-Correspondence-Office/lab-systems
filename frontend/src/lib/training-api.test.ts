import { describe, expect, it } from "vitest";
import { TrainingApi } from "./training";
import { Api, ApiError } from "./api";

function client() {
  const calls: { method: string; path: string; body?: unknown; signal?: AbortSignal }[] = [];
  const api = new TrainingApi(async <T>(method: string, path: string, body?: unknown, signal?: AbortSignal) => {
    calls.push({ method, path, body, signal });
    return ({ datasets: [], loras: [], id: 17 } as T);
  });
  return { api, calls };
}

describe("training API contract", () => {
  it("uses dedicated dataset CRUD, not gallery or generic queue endpoints", async () => {
    const { api, calls } = client();
    expect(await api.datasets()).toEqual([]);
    await api.create("Portraits");
    await api.dataset("data /1");
    const update = { revision: 4, name: "Portraits", instructions: "Faithful", config: {} as never,
      images: [{ id: "i", caption: "A portrait", tags: ["person"] }] };
    await api.save("d", update);
    await api.remove("d");
    expect(calls).toEqual([
      { method: "GET", path: "/api/training/datasets" },
      { method: "POST", path: "/api/training/datasets", body: { name: "Portraits" } },
      { method: "GET", path: "/api/training/datasets/data%20%2F1" },
      { method: "PUT", path: "/api/training/datasets/d", body: update },
      { method: "DELETE", path: "/api/training/datasets/d" },
    ]);
  });

  it("saves and removes a subject mask at the reviewed revision", async () => {
    const { api, calls } = client();
    const mask = new Blob(["mask"], { type: "image/png" });
    await api.mask("d", "i", 2, mask);
    await api.mask("d", "i", 3, null);
    expect(calls).toEqual([
      { method: "PUT", path: "/api/training/datasets/d/images/i/mask?revision=2", body: mask },
      { method: "DELETE", path: "/api/training/datasets/d/images/i/mask?revision=3" },
    ]);
  });

  it("uploads one raw image with its encoded original name and supports image removal", async () => {
    const { api, calls } = client();
    const image = new Blob(["image"], { type: "image/png" });
    await api.upload("d", image, "a & 猫.png");
    await api.removeImage("d", "i /2", 7);
    expect(calls[0]).toEqual({ method: "POST", path: "/api/training/datasets/d/images?name=a+%26+%E7%8C%AB.png", body: image });
    expect(calls[1].path).toBe("/api/training/datasets/d/images/i%20%2F2?revision=7");
  });

  it("keeps proposals nonmutating and forwards cancellation to both endpoints", async () => {
    const { api, calls } = client();
    const signal = new AbortController().signal;
    await api.suggest("d", { revision: 3, instructions: "No guesses", image_ids: ["a"] }, signal);
    await api.configure("d", { revision: 3, instructions: "No guesses", images: [{ id: "a", caption: "cat", tags: [] }] }, signal);
    expect(calls.map((c) => [c.method, c.path, c.signal])).toEqual([
      ["POST", "/api/training/datasets/d/suggest", signal],
      ["POST", "/api/training/datasets/d/configure", signal],
    ]);
    expect(calls[1].body).toEqual({ revision: 3, instructions: "No guesses", images: [{ id: "a", caption: "cat", tags: [] }] });
  });

  it("queues only explicitly by revision, resumes explicitly, lists managed downloads", async () => {
    const { api, calls } = client();
    expect(await api.train("d", 7)).toBe(17);
    expect(await api.resume(9)).toBe(17);
    expect(await api.resume(9, undefined, 2000)).toBe(17);
    expect(await api.loras()).toEqual([]);
    expect(calls).toEqual([
      { method: "POST", path: "/api/training/datasets/d/train", body: { revision: 7 } },
      { method: "POST", path: "/api/training/runs/9/resume" },
      { method: "POST", path: "/api/training/runs/9/resume", body: { steps: 2000 } },
      { method: "GET", path: "/api/training/loras" },
    ]);
    expect(api.download("l /1")).toBe("/api/training/loras/l%20%2F1/download");
  });

  it("shares Api errors, raw body transport and AbortSignal", async () => {
    const calls: RequestInit[] = [];
    const fetcher = (async (_url: string, init: RequestInit) => {
      calls.push(init);
      return new Response(JSON.stringify({ error: "revision conflict" }), { status: 409 });
    }) as typeof fetch;
    const api = new Api(fetcher);
    const signal = new AbortController().signal;
    await expect(api.training.suggest("d", { revision: 1, instructions: "", image_ids: [] }, signal))
      .rejects.toMatchObject({ status: 409, message: "revision conflict" });
    const blob = new Blob(["png"]);
    await expect(api.training.upload("d", blob, "a.png", signal)).rejects.toBeInstanceOf(ApiError);
    expect(calls[0].signal).toBe(signal);
    expect(calls[0].headers).toEqual({ "Content-Type": "application/json" });
    expect(calls[1].body).toBe(blob);
    expect(calls[1].signal).toBe(signal);
  });
});

it("fetches run-specific previews and forwards cancellation without using the gallery", async () => {
  const calls: unknown[][] = [];
  const previews = [{ step: 0, width: 768, height: 768, inference_steps: 50, guidance_scale: 3, lora_strength: 0,
    images: [{ prompt: "scene", seed: 42, url: "/previews/baseline.png", sha256: "hash" }] }];
  const api = new TrainingApi(async <T>(...args: [string, string, unknown?, AbortSignal?]) => {
    calls.push(args);
    return { previews } as T;
  });
  const signal = new AbortController().signal;
  expect(await api.previews(9, signal)).toEqual(previews);
  expect(calls).toEqual([["GET", "/api/training/runs/9/previews", undefined, signal]]);
});

it("uses persistent history, actual checkpoints and idempotent checkpoint naming", async () => {
  const calls: unknown[][] = [];
  const api = new TrainingApi(async <T>(...args: [string, string, unknown?, AbortSignal?]) => {
    calls.push(args);
    return { runs: [], checkpoints: [], id: "managed" } as T;
  });
  const signal = new AbortController().signal;
  await api.runs(42, signal);
  await api.checkpoints(9, signal);
  await api.nameCheckpoint(9, 250, "My favorite", signal);
  expect(calls).toEqual([
    ["GET", "/api/training/runs?before=42", undefined, signal],
    ["GET", "/api/training/runs/9/checkpoints", undefined, signal],
    ["PUT", "/api/training/runs/9/checkpoints/250", { nickname: "My favorite" }, signal],
  ]);
});
