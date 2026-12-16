import { TRAINING_MODELS } from "./training-models";
import type { JsonSchema, Kind, TrainedLora } from "./types";

const isMoss = (base: string) => base === "sft" || base === "base";
const generationOf = (base: string): readonly string[] => TRAINING_MODELS[base as TrainedLora["base"]]?.generation ?? [];
export const generationKinds = (kinds: Kind[]) => kinds.filter((k) => k.output !== "lora");
export const managedGeneration = (kind: string) => Object.values(TRAINING_MODELS).some((m) => (m.generation as readonly string[]).includes(kind));
/** Whether kind is one of the generation kinds of the LoRA's base. */
export const managedFor = (lora: TrainedLora, kind: string) => generationOf(lora.base).includes(kind);
/** The kind a LoRA opens in when used from Training: the first generation kind of its base. */
export const generationKindForLora = (lora: TrainedLora) => generationOf(lora.base)[0] ?? "moss.t2i";
export const baseLabel = (base: TrainedLora["base"]) => base === "krea2" ? "Krea2 · trained on RAW"
  : base === "sft" ? "SFT · Auto / Standard" : base === "base" ? "Base · Base / Standard" : TRAINING_MODELS[base]?.label ?? base;

const compatible = (kind: string, values: Record<string, unknown>, lora: TrainedLora) =>
  generationOf(lora.base).includes(kind) && (!isMoss(lora.base)
    || ((values.profile ?? "standard") === "standard" && (
      ((values.model ?? "auto") === "auto" && lora.base === "sft") || (values.model === "base" && lora.base === "base")
    )));
const compatibilityHint = (lora: TrainedLora) => `${baseLabel(lora.base)}. ${isMoss(lora.base)
  ? "Moody, Kromoss and MOSS turbo combinations are not verified."
  : `Use with ${generationOf(lora.base).join(" or ")} in Create.`}`;
export const incompatibleLoras = (values: Record<string, unknown>, loras: TrainedLora[], kind = "moss.t2i"): Record<string, string> =>
  Object.fromEntries(loras.filter((l) => !compatible(kind, values, l)).map((l) => [l.id, compatibilityHint(l)]));

export function managedLoraSchema(loras: TrainedLora[]): JsonSchema {
  return { type: "array", default: [], maxItems: 8, items: { type: "object", properties: {
    id: { type: "string", oneOf: loras.map((l) => ({ const: l.id,
      title: `${loraLabel(l)}${l.trigger ? ` · trigger: ${l.trigger}` : ""}`,
      description: "Managed trained LoRA. Its trigger is added by the worker, including for layout JSON." })) },
    strength: { type: "number", minimum: 0, maximum: 3 },
  } } };
}

export function generationSchema(kind: Kind, loras: TrainedLora[]): JsonSchema {
  const field = kind.params.properties?.trained_loras;
  if (!managedGeneration(kind.id) || !field) return kind.params;
  return { ...kind.params, properties: { ...kind.params.properties, trained_loras: {
    ...field, items: { ...field.items, properties: { ...field.items?.properties,
      id: { ...field.items?.properties?.id, oneOf: managedLoraSchema(loras.filter((l) => generationOf(l.base).includes(kind.id))).items!.properties!.id.oneOf },
    } },
  } } };
}

/** Guard submission as well as options: model/profile switches never silently discard selected LoRAs. */
export function trainedLoraError(kind: string, values: Record<string, unknown>, loras: TrainedLora[], maxItems?: number): string {
  const selections = values.trained_loras;
  if (selections === undefined) return "";
  if (!Array.isArray(selections)) return "Managed LoRAs must be a list.";
  if (!selections.length) return "";
  if (!managedGeneration(kind)) return "This model does not take trained LoRAs.";
  if (maxItems !== undefined && selections.length > maxItems) return `Choose at most ${maxItems} managed LoRAs.`;
  const seen = new Set<string>();
  for (const s of selections) {
    if (!s || typeof s !== "object" || Object.keys(s).sort().join(",") !== "id,strength"
      || typeof s.id !== "string" || !Number.isFinite(s.strength) || s.strength < 0 || s.strength > 3) return "Each managed LoRA needs an ID and strength from 0 to 3.";
    if (seen.has(s.id)) return "Each managed LoRA can be selected only once.";
    seen.add(s.id);
    const lora = loras.find((l) => l.id === s.id);
    if (!lora) return `Managed LoRA ${s.id} is not available; refresh or remove it.`;
    if (!compatible(kind, values, lora)) return `${lora.nickname || lora.name}: incompatible base/checkpoint/profile. ${compatibilityHint(lora)}`;
  }
  return "";
}

export const effectiveStep = (lora: TrainedLora) => lora.step ?? lora.config?.steps;
export const loraLabel = (lora: TrainedLora) =>
  `${lora.nickname || lora.name} · step ${effectiveStep(lora) ?? "final"} · ${baseLabel(lora.base)} · run ${lora.job_id}`;

/** One explicit handoff; never silently removes existing adapters or queues generation. */
export function selectionForLora(values: Record<string, unknown>, lora: TrainedLora, catalog: TrainedLora[], currentKind = generationKindForLora(lora), maxItems?: number): { values?: Record<string, unknown>; error: string } {
  if (!generationOf(lora.base).length) return { error: "This model's managed LoRA compatibility is not verified yet." };
  const selected = Array.isArray(values.trained_loras) ? values.trained_loras : [];
  const checkpoint = lora.base === "krea2"
    ? { model: currentKind === "krea.t2i" && typeof values.model === "string" && values.model !== "" ? values.model : "krea2-turbo" }
    : isMoss(lora.base) ? { model: lora.base === "sft" ? "auto" : "base", profile: "standard" } : {};
  const next = { ...values, ...checkpoint,
    trained_loras: selected.some((s) => s.id === lora.id) ? selected : [...selected, { id: lora.id, strength: 1 }] };
  const kind = generationOf(lora.base).includes(currentKind) ? currentKind : generationKindForLora(lora);
  const error = trainedLoraError(kind, next, catalog, maxItems);
  return error ? { error: `${error} Resolve incompatible selections in Create, then use this checkpoint again. No selections were removed.` } : { values: next, error: "" };
}
