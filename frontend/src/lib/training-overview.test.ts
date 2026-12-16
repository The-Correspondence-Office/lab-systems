import { expect, it } from "vitest";
import { overviewColumns, evaluationRows, matchingImage, nicknameError } from "./training-overview";
import type { TrainingCheckpoint, TrainingPreview } from "./types";
const preview = (step: number, seed = 42, guidance_scale = 3): TrainingPreview => ({ step, width: 768, height: 768,
  inference_steps: 50, guidance_scale, lora_strength: step ? 1 : 0,
  images: [{ prompt: "scene", seed, url: `/${step}`, sha256: "hash" }] });
it("lists baseline then only actual numeric checkpoints, including those without previews", () => {
  const checkpoints = [1000, 200, 50].map((step) => ({ step, lora: null })) as TrainingCheckpoint[];
  const columns = overviewColumns(checkpoints, [preview(0), preview(200), preview(999)]);
  expect(columns.map((c) => c.step)).toEqual([0, 50, 200, 1000]);
  expect(columns[1].preview).toBeUndefined();
  expect(columns[2].preview?.step).toBe(200);
});
it("aligns exact prompt, seed and effective inference settings, not array index or LoRA strength", () => {
  const columns = overviewColumns([{ step: 200 }] as TrainingCheckpoint[], [preview(0), preview(200, 43)]);
  const rows = evaluationRows(columns);
  expect(rows).toHaveLength(2);
  expect(matchingImage(columns[1].preview, rows[0])).toBeUndefined();
  expect(matchingImage(preview(200), rows[0])?.url).toBe("/200");
  expect(matchingImage(preview(200, 42, 4), rows[0])).toBeUndefined();
});
it("validates Unicode nickname length and rejects blank and multiline names", () => {
  for (const name of ["", "  ", "a\nb", "a\rb", "a".repeat(81)]) expect(nicknameError(name)).not.toBe("");
  expect(nicknameError("🌱".repeat(80))).toBe("");
});
it("makes one row per prompt and strength; the baseline image fills every row of its prompt", () => {
  const set = (step: number, strengths: number[]): TrainingPreview => ({ step, width: 880, height: 1184, inference_steps: 52,
    guidance_scale: 2, lora_strength: strengths[0], images: strengths.map((lora_strength) =>
      ({ prompt: "scene", seed: 1, url: `/${step}/${lora_strength}`, sha256: "h", lora_strength })) });
  const columns = overviewColumns([{ step: 250 }] as TrainingCheckpoint[], [set(0, [0]), set(250, [1, 1.4])]);
  const rows = evaluationRows(columns);
  expect(rows.map((r) => [r.prompt_number, r.lora_strength])).toEqual([[1, 1], [1, 1.4]]);
  expect(rows.map((r) => matchingImage(columns[0].preview, r)?.url)).toEqual(["/0/0", "/0/0"]);
  expect(rows.map((r) => matchingImage(columns[1].preview, r)?.url)).toEqual(["/250/1", "/250/1.4"]);
});
