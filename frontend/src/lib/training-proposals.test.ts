import { describe, expect, it, vi } from "vitest";
import { proposeTraining } from "./training-proposals";
import type { TrainingApi } from "./training";
import type { TrainingDataset } from "./types";
const config = { name: "Cats", base: "sft" as const, trigger: "cat", steps: 1000, rank: 16 as const,
  learning_rate: 0.0001, resolution: 768 as const, save_every: 250, seed: 42 };
const dataset: TrainingDataset = { id: "d", name: "Cats", created: 1, revision: 4, instructions: "Faithful", config,
  images: Array.from({ length: 19 }, (_, i) => ({ id: String(i), name: `${i}.png`, caption: "old", tags: [],
    width: 768, height: 768, size: 10, mime: "image/png", url: `/images/${i}`, thumb: `/thumb/${i}` })) };
function fake() {
  const suggest = vi.fn(async (_id, body) => ({ revision: 4, images: body.image_ids.map((id: string) => ({ id, caption: "new", tags: [] })), model: "vision", rules_sha256: "r" }));
  const configure = vi.fn(async () => ({ revision: 4, config, notes: "ok", model: "vision", rules_sha256: "r" }));
  return { suggest, configure, api: { suggest, configure } as unknown as TrainingApi };
}

it("requests sequential <=8 ID batches, shows progress, then configures using every candidate", async () => {
  const { api, suggest, configure } = fake();
  const progress = vi.fn();
  const signal = new AbortController().signal;
  const result = await proposeTraining(api, dataset, dataset.images.slice(0, 17).map((i) => i.id), signal, progress, () => true);
  expect(suggest.mock.calls.map((c) => c[1].image_ids.length)).toEqual([8, 8, 1]);
  expect(configure).toHaveBeenCalledWith("d", { revision: 4, instructions: "Faithful", images: result.images }, signal);
  expect(result.images).toHaveLength(19);
  expect(result.images[18].caption).toBe("old");
  expect(progress.mock.calls.map(([p]) => p)).toEqual([
    { phase: "captions", completed: 0, total: 3 }, { phase: "captions", completed: 1, total: 3 },
    { phase: "captions", completed: 2, total: 3 }, { phase: "captions", completed: 3, total: 3 },
    { phase: "config", completed: 0, total: 1 },
  ]);
});

it.each(["cancel", "edit", "revision"])("stops before subsequent batches/configure after %s", async (reason) => {
  const { api, suggest, configure } = fake();
  const control = new AbortController();
  let current = true;
  suggest.mockImplementationOnce(async (_id, body) => {
    if (reason === "cancel") control.abort();
    if (reason === "edit") current = false;
    return { revision: reason === "revision" ? 99 : 4,
      images: body.image_ids.map((id: string) => ({ id, caption: "late", tags: [] })), model: "v", rules_sha256: "r" };
  });
  await expect(proposeTraining(api, dataset, dataset.images.map((i) => i.id), control.signal, () => {}, () => current)).rejects.toThrow();
  expect(suggest).toHaveBeenCalledTimes(1);
  expect(configure).not.toHaveBeenCalled();
});

it("rejects late configure revisions and invalid or identity-changing config proposals", async () => {
  for (const response of [{ revision: 5, config }, { revision: 4, config: { ...config, steps: NaN } },
    { revision: 4, config: { ...config, base: "base" } }, { revision: 4, config: { ...config, name: "changed" } },
    { revision: 4, config: { ...config, trigger: "changed" } }]) {
    const { api, configure } = fake();
    configure.mockResolvedValue(response as never);
    await expect(proposeTraining(api, dataset, [], new AbortController().signal, () => {}, () => true)).rejects.toThrow();
  }
});

it("preserves private evaluation fields across proposals without sending their text to either LLM endpoint", async () => {
  const { api, suggest, configure } = fake();
  const privateDataset = { ...dataset, config: { ...config, preview_prompts: ["private evaluation scene"], preview_steps: 35, alpha: 8, caption_dropout: 0.05, preview_cfg: 2, preview_strengths: [1, 1.4], preview_aspect: "3:4" as const } };
  const result = await proposeTraining(api, privateDataset, ["0"], new AbortController().signal, () => {}, () => true);
  expect(result.config).toEqual(privateDataset.config);
  expect(JSON.stringify([suggest.mock.calls, configure.mock.calls])).not.toContain("private evaluation scene");
});

it("does not allow LLM responses to enable or replace evaluation settings", async () => {
  const { api, configure } = fake();
  configure.mockResolvedValue({ revision: 4, config: { ...config, preview_prompts: ["injected"], preview_steps: 100, alpha: 64, caption_dropout: 0.3, preview_cfg: 9, preview_aspect: "16:9" }, notes: "ok", model: "v", rules_sha256: "r" } as never);
  const result = await proposeTraining(api, dataset, [], new AbortController().signal, () => {}, () => true);
  expect(result.config).toEqual(config);
});

it("validates proposed training cadence together with preserved evaluation settings", async () => {
  const { api, configure } = fake();
  configure.mockResolvedValue({ revision: 4, config: { ...config, steps: 1001, save_every: 10 }, notes: "ok", model: "v", rules_sha256: "r" });
  await expect(proposeTraining(api, { ...dataset, config: { ...config, preview_prompts: ["private scene"] } }, [],
    new AbortController().signal, () => {}, () => true)).rejects.toThrow(/100/);
});

it("accepts Krea2 proposals only when they preserve the selected training family", async () => {
  const { api, configure } = fake();
  const kreaConfig = { ...config, base: "krea2" as const };
  configure.mockResolvedValue({ revision: 4, config: kreaConfig, notes: "ok", model: "vision", rules_sha256: "r" } as never);
  const result = await proposeTraining(api, { ...dataset, config: kreaConfig }, [], new AbortController().signal, () => {}, () => true);
  expect(result.config).toEqual(kreaConfig);
  configure.mockResolvedValue({ revision: 4, config, notes: "wrong family", model: "vision", rules_sha256: "r" });
  await expect(proposeTraining(api, { ...dataset, config: kreaConfig }, [], new AbortController().signal, () => {}, () => true)).rejects.toThrow(/base/);
});

it('configures from detailed-only text without turning it into a short edit', async () => {
  const { api, configure } = fake();
  const d = { ...dataset, images: [{ ...dataset.images[0], caption: '', detailed_caption: 'a cat' }] };
  const p = await proposeTraining(api, d, [], new AbortController().signal, vi.fn(), () => true);
  expect(configure).toHaveBeenCalledWith('d', expect.objectContaining({ images: [{ id: '0', caption: 'a cat', tags: [] }] }), expect.anything());
  expect(p.images[0].caption).toBe('');
});
