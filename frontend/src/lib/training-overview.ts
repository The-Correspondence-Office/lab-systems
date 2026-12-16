import type { TrainingCheckpoint, TrainingPreview, TrainingPreviewImage } from "./types";

export interface OverviewColumn { step: number; checkpoint?: TrainingCheckpoint; preview?: TrainingPreview }
export const overviewColumns = (checkpoints: TrainingCheckpoint[], previews: TrainingPreview[]): OverviewColumn[] => [
  { step: 0, preview: previews.find((p) => p.step === 0) },
  ...[...checkpoints].sort((a, b) => a.step - b.step).map((checkpoint) => ({ step: checkpoint.step, checkpoint,
    preview: previews.find((p) => p.step === checkpoint.step) })),
];
/** One prompt at one checkpoint strength. Legacy runs have no per-image strength and one row per prompt. */
export type EvaluationRow = Pick<TrainingPreviewImage, "prompt" | "seed"> & Pick<TrainingPreview, "width" | "height" | "inference_steps" | "guidance_scale">
  & { prompt_number: number; lora_strength?: number };
const key = (row: Omit<EvaluationRow, "prompt_number" | "lora_strength">) =>
  JSON.stringify([row.prompt, row.seed, row.width, row.height, row.inference_steps, row.guidance_scale]);
export function evaluationRows(columns: OverviewColumn[]): EvaluationRow[] {
  const prompts = new Map<string, { row: Omit<EvaluationRow, "prompt_number" | "lora_strength">; strengths: number[] }>();
  for (const { preview } of columns) if (preview) for (const image of preview.images) {
    const row = { prompt: image.prompt, seed: image.seed, width: preview.width, height: preview.height,
      inference_steps: preview.inference_steps, guidance_scale: preview.guidance_scale };
    const entry = prompts.get(key(row)) ?? prompts.set(key(row), { row, strengths: [] }).get(key(row))!;
    if (preview.step && image.lora_strength !== undefined && !entry.strengths.includes(image.lora_strength)) entry.strengths.push(image.lora_strength);
  }
  return [...prompts.values()].flatMap(({ row, strengths }, index) => strengths.length
    ? strengths.map((lora_strength) => ({ ...row, prompt_number: index + 1, lora_strength }))
    : [{ ...row, prompt_number: index + 1 }]);
}
export const matchingImage = (preview: TrainingPreview | undefined, row: EvaluationRow) =>
  preview?.images.find((image) => key({ ...preview, prompt: image.prompt, seed: image.seed }) === key(row)
    && (!preview.step || row.lora_strength === undefined || image.lora_strength === row.lora_strength));
export const nicknameError = (nickname: string) => !nickname.trim() || Array.from(nickname).length > 80 || /[\r\n\u2028\u2029\p{Cc}]/u.test(nickname)
  ? "Use a nonblank, single-line nickname of 1–80 characters." : "";
