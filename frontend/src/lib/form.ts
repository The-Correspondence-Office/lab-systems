// The generic form: fields from a kind's parameter schema.
import type { JsonSchema, SizePreset } from "./types";

export type Widget = "prompt" | "seed" | "number" | "check" | "select" | "text" | "choices" | "size";

export interface Field {
  name: string;
  widget: Widget;
  schema: JsonSchema;
  required: boolean;
}

function widgetFor(name: string, s: JsonSchema): Widget {
  if (name === "prompt") return "prompt";
  if (name === "seed") return "seed";
  if (s.enum || (s.oneOf?.length && s.oneOf.every((o) => o.const !== undefined))) return "select";
  if (s.type === "array" && s.items?.properties?.id?.oneOf && s.items.properties.strength) return "choices";
  if (s.type === "integer" || s.type === "number") return "number";
  if (s.type === "boolean") return "check";
  return "text";
}

export function fieldsOf(schema: JsonSchema): Field[] {
  const props = schema.properties ?? {};
  // With size presets, width and height become one "size" field (preset picker plus the two numbers).
  const sized = !!schema["x-sizes"]?.length && "width" in props && "height" in props;
  const fields: Field[] = [];
  for (const [name, s] of Object.entries(props)) {
    if (sized && name === "height") continue;
    if (sized && name === "width") {
      fields.push({ name: "size", widget: "size", schema: s, required: false });
      continue;
    }
    fields.push({ name, widget: widgetFor(name, s), schema: s, required: schema.required?.includes(name) ?? false });
  }
  return fields.sort((a, b) => Number(b.widget === "prompt") - Number(a.widget === "prompt"));
}

/** The size preset that matches the values, if any. */
export function sizePreset(schema: JsonSchema, values: Record<string, unknown>): SizePreset | undefined {
  return schema["x-sizes"]?.find((p) => p.width === values.width && p.height === values.height);
}

export interface AspectGroup {
  aspect: string;
  ratio: number; // width / height, for the shape on the button
  presets: { tier: string; preset: SizePreset }[];
}

/** Size presets by aspect: "16:9 · 4 MP" and "16:9 · 1 MP" are one aspect with two tiers. */
export function aspectGroups(presets: SizePreset[]): AspectGroup[] {
  const out: AspectGroup[] = [];
  for (const preset of presets) {
    const [aspect, ...rest] = preset.label.split(" · ");
    let group = out.find((g) => g.aspect === aspect);
    if (!group) out.push(group = { aspect, ratio: preset.width / preset.height, presets: [] });
    group.presets.push({ tier: rest.join(" · ") || `${preset.width} × ${preset.height}`, preset });
  }
  return out;
}

/** The preset for another aspect: the same tier as now if the aspect has it, else its first. */
export function presetFor(group: AspectGroup, current?: SizePreset): SizePreset {
  const tier = current?.label.split(" · ").slice(1).join(" · ");
  return (group.presets.find((p) => p.tier === tier) ?? group.presets[0]).preset;
}

// Defaults and merges work on the schema's properties, not on the form fields (a "size" field is two properties).
export function defaults(schema: JsonSchema): Record<string, unknown> {
  return Object.fromEntries(Object.entries(schema.properties ?? {})
    .map(([name, s]) => [name, s.default ?? (name === "prompt" ? "" : undefined)])
    .filter(([, v]) => v !== undefined));
}

function fits(s: JsonSchema, v: unknown): boolean {
  if (s.enum) return s.enum.includes(v);
  if (s.oneOf) return s.oneOf.some((o) => o.const === v);
  if (s.type === "integer" || s.type === "number") {
    return typeof v === "number" && (s.minimum === undefined || v >= s.minimum) && (s.maximum === undefined || v <= s.maximum);
  }
  if (s.type === "boolean") return typeof v === "boolean";
  if (s.type === "array") return Array.isArray(v);
  return typeof v === "string";
}

/** The defaults of a schema, with the given values where the schema has the field and the value fits. */
export function merge(schema: JsonSchema, values: Record<string, unknown>): Record<string, unknown> {
  const out = defaults(schema);
  for (const [name, s] of Object.entries(schema.properties ?? {})) {
    if (name in values && fits(s, values[name])) out[name] = values[name];
  }
  return out;
}

/** Whether values satisfy an "if" clause (the subset workers use: enum or const per property). */
function holds(clause: JsonSchema, values: Record<string, unknown>): boolean {
  if (clause.required?.some((name) => !(name in values))) return false;
  return Object.entries(clause.properties ?? {}).every(([name, s]) =>
    !(name in values) || ((s.enum === undefined || s.enum.includes(values[name])) && (s.const === undefined || s.const === values[name])));
}

function active(schema: JsonSchema, values: Record<string, unknown>): JsonSchema[] {
  return (schema.allOf ?? []).filter((rule) => rule.if && holds(rule.if, values));
}

/** The "then" consts of the schema's allOf rules that apply, for example 6 steps for a turbo profile. */
export function fixedBy(schema: JsonSchema, values: Record<string, unknown>): Record<string, unknown> {
  const fixed: Record<string, unknown> = {};
  for (const rule of active(schema, values)) {
    for (const [name, s] of Object.entries(rule.then?.properties ?? {})) {
      if (s.const !== undefined) fixed[name] = s.const;
    }
  }
  return fixed;
}

/**
 * Values that follow the schema's allOf rules: the defaults of rules that start to apply
 * (compared with before; later rules win), the limits of all rules that apply, and their consts.
 */
export function applyRules(schema: JsonSchema, values: Record<string, unknown>, before?: Record<string, unknown>): Record<string, unknown> {
  const out = { ...values };
  const now = active(schema, values);
  const was = before ? active(schema, before) : now;
  for (const rule of now) {
    for (const [name, s] of Object.entries(rule.then?.properties ?? {})) {
      if (!was.includes(rule) && s.default !== undefined) out[name] = s.default;
    }
  }
  for (const rule of now) {
    for (const [name, s] of Object.entries(rule.then?.properties ?? {})) {
      const v = out[name];
      if (typeof v === "number" && s.maximum !== undefined && v > s.maximum) out[name] = s.maximum;
      if (typeof v === "number" && s.minimum !== undefined && v < s.minimum) out[name] = s.minimum;
    }
  }
  return { ...out, ...fixedBy(schema, out) };
}

export interface Choice {
  id: string;
  title: string;
  description?: string;
  strength: number;
}

/** The choices of a {id, strength} list (for example LoRAs), from the oneOf of its id. */
export function choicesOf(schema: JsonSchema): Choice[] {
  return (schema.items?.properties?.id?.oneOf ?? []).map((c) => ({
    id: String(c.const), title: c.title ?? String(c.const), description: c.description,
    strength: typeof c.default === "number" ? c.default : 1,
  }));
}

/**
 * What a switch to another kind keeps: the texts the user wrote, not the other model's settings.
 * A text stays behind if it is the old kind's default or the new kind has a default of its own (upscale).
 */
export function carried(values: Record<string, unknown>, from?: JsonSchema, to?: JsonSchema): Record<string, unknown> {
  return Object.fromEntries(Object.entries(values).filter(([name, v]) => (name === "prompt" || name === "negative_prompt")
    && v !== from?.properties?.[name]?.default && !to?.properties?.[name]?.default));
}

/** Select options: oneOf const/title pairs, else the enum values. */
export function optionsOf(s: JsonSchema): { value: unknown; title: string }[] {
  if (s.oneOf) return s.oneOf.map((o) => ({ value: o.const, title: o.title ?? String(o.const) }));
  return (s.enum ?? []).map((v) => ({ value: v, title: String(v) }));
}

const WORDS: Record<string, string> = { cfg: "CFG", lora: "LoRA", loras: "LoRAs", sda: "SDA" };

/** A readable label from a param name: ref_image_size -> "Ref image size", cfg -> "CFG". */
export function labelOf(name: string): string {
  const words = name.split("_").map((w) => WORDS[w] ?? w);
  const text = words.join(" ");
  return WORDS[words[0]] ? text : text.charAt(0).toUpperCase() + text.slice(1);
}

/** A saved param value as text for people: option titles, "a 0.8, b 1" for {id, strength} lists
 * (names from the schema's choices, else from names, else a short ID), yes/no. */
export function shown(schema: JsonSchema, name: string, value: unknown, names: Record<string, string> = {}): string {
  const s = schema.properties?.[name];
  if (Array.isArray(value)) {
    if (value.length === 0) return "none";
    const titles = { ...names, ...Object.fromEntries((s ? choicesOf(s) : []).map((c) => [c.id, c.title])) };
    return value.map((v) => v && typeof v === "object" && "id" in v && "strength" in v
      ? `${titles[String(v.id)] ?? String(v.id).slice(0, 8)} ${v.strength}`
      : typeof v === "object" ? JSON.stringify(v) : String(v)).join(", ");
  }
  if (typeof value === "boolean") return value ? "yes" : "no";
  const option = s ? optionsOf(s).find((o) => o.value === value) : undefined;
  return option ? option.title : typeof value === "object" ? JSON.stringify(value) : String(value);
}

/** The spin step of a number field: its multipleOf, 1 for integers, else a tenth of its range
 * rounded down to a power of ten (0.05–0.95 steps by 0.01). "any" without both limits. */
export function stepOf(s: JsonSchema): number | "any" {
  if (s.multipleOf) return s.multipleOf;
  if (s.type === "integer") return 1;
  if (s.minimum === undefined || s.maximum === undefined || s.maximum <= s.minimum) return "any";
  return 10 ** Math.floor(Math.log10((s.maximum - s.minimum) / 10));
}
