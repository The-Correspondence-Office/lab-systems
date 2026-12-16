// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { flushSync, mount, unmount } from "svelte";
import App from "../App.svelte";
import { lab } from "../lib/lab.svelte";
import { kreaKind, kreaLora } from "../test/krea";
import { managedLoraSchema } from "../lib/trained-loras";
import type { Item, Kind, TrainedLora } from "../lib/types";
const config = { name: "Original study", base: "sft" as const, trigger: "subject", steps: 1000, rank: 16 as const,
  learning_rate: 0.0001, resolution: 768 as const, save_every: 250, seed: 42 };
const early: TrainedLora = { id: "opaque", job_id: 7, name: "Original study", nickname: "Early portrait", step: 250,
  base: "sft", config, dataset: "d", trigger: "subject", size: 10, sha256: "hash", created: 1, url: "/adapter" };
const other: TrainedLora = { ...early, id: "other", name: "Other base", nickname: "Landscape", base: "base" };
const generation: Kind = { id: "moss.t2i", title: "MOSS", worker: "moss", available: true, reason: null, form: "moss", inputs: [], output: "image", max_runtime_s: 3600,
  params: { properties: { prompt: { type: "string", default: "" }, model: { enum: ["auto", "base"], default: "auto" },
    profile: { enum: ["standard", "sft-8step"], default: "standard" }, trained_loras: managedLoraSchema([]),
    width: { type: "integer", default: 1024 }, height: { type: "integer", default: 1024 },
    seed: { type: "integer", default: -1 }, steps: { type: "integer", default: 50 }, cfg: { type: "number", default: 3 } } } };
let app: ReturnType<typeof mount>;
const settle = async () => { for (let i = 0; i < 8; i++) { await Promise.resolve(); flushSync(); } };
const button = (name: string) => [...document.querySelectorAll("button")].find((b) => b.textContent.trim() === name)!;
const click = (name: string) => flushSync(() => button(name).click());
function browse(name: string) {
  click("Browse");
  click(name);
}
beforeEach(() => {
  Object.assign(HTMLDialogElement.prototype, {
    showModal(this: HTMLDialogElement) { this.open = true; },
    close(this: HTMLDialogElement) { this.open = false; },
  });
  localStorage.clear(); lab.jobs = []; lab.items = []; lab.recent = []; lab.open = null; lab.toasts = []; lab.draft = null; lab.loraHandoff = null; lab.screen = "create";
  lab.kinds = [generation]; lab.trainedLoras = [early, other]; lab.loaded = true;
  vi.spyOn(lab, "start").mockReturnValue(() => {});
  vi.spyOn(lab, "boot").mockResolvedValue();
  lab.user = { id: 1, name: "alex", admin: true, disabled: false, created: 0 };
  vi.spyOn(lab, "queue").mockResolvedValue(undefined);
  vi.spyOn(lab.api.training, "datasets").mockResolvedValue([]);
  vi.spyOn(lab.api.training, "loras").mockResolvedValue([early, other]);
});
afterEach(async () => {
  await unmount(app);
  Reflect.deleteProperty(HTMLDialogElement.prototype, "showModal");
  Reflect.deleteProperty(HTMLDialogElement.prototype, "close"); document.body.replaceChildren(); vi.restoreAllMocks(); });
async function useEarly(nickname = "Early portrait") {
  click("Training"); await settle(); click("LoRAs"); await settle();
  const use = [...document.querySelectorAll("article")].find((a) => a.textContent?.includes(nickname))!.querySelectorAll("button");
  flushSync(() => [...use].find((b) => b.textContent === "Use in Create")!.click());
  await settle();
}
const formValues = { prompt: "keep this prompt", seed: 123, width: 1216, height: 832, steps: 30, cfg: 4, model: "base", profile: "sft-8step", trained_loras: [] };
it("navigates to Create and selects an intermediate nickname by immutable ID without queuing or replacing the current form", async () => {
  app = mount(App, { target: document.body }); await settle();
  flushSync(() => { lab.draft = { kind: "moss.t2i", params: formValues }; }); await settle();
  await useEarly();
  expect(document.querySelector(".create")!.closest("[hidden]")).toBeNull();
  expect(document.querySelector(".create .name")?.textContent).toContain("Early portrait · step 250");
  expect(lab.loraHandoff).toBeNull();
  expect(lab.queue).not.toHaveBeenCalled();
  click("Queue"); await settle();
  expect(lab.queue).toHaveBeenCalledWith(expect.objectContaining({ kind: "moss.t2i", params: {
    ...formValues, model: "auto", profile: "standard", trained_loras: [{ id: "opaque", strength: 1 }],
  } }));
});
it("refuses incompatible existing adapters without silently removing or changing selections/settings", async () => {
  app = mount(App, { target: document.body }); await settle();
  flushSync(() => { lab.draft = { kind: "moss.t2i", params: { ...formValues, profile: "standard", trained_loras: [{ id: "other", strength: 0.6 }] } }; }); await settle();
  await useEarly();
  expect(document.querySelector(".create .name")?.textContent).toContain("Landscape");
  expect(document.querySelectorAll(".create .name")).toHaveLength(1);
  expect(lab.toasts.some((t) => /Resolve incompatible selections/.test(t.text))).toBe(true);
  expect(lab.queue).not.toHaveBeenCalled();
  click("Queue"); await settle();
  expect(lab.queue).toHaveBeenCalledWith(expect.objectContaining({ params: { ...formValues, profile: "standard", trained_loras: [{ id: "other", strength: 0.6 }] } }));
});
it("does not select a checkpoint when the worker has not declared managed adapter support", async () => {
  lab.kinds = [{ ...generation, params: { properties: { prompt: { type: "string", default: "" } } } }];
  app = mount(App, { target: document.body }); await settle();
  await useEarly();
  expect(lab.toasts.some((t) => t.text.includes("declare managed LoRA support"))).toBe(true);
  expect(lab.queue).not.toHaveBeenCalled();
});

it.each(["MOSS", "Krea2"])("refuses a %s handoff with a nonempty H3 scalar adapter, preserving the entire form without queuing", async (target) => {
  const h3: Kind = { ...generation, id: "h3.t2v", title: "H3 · text to video", worker: "h3", form: "h3", output: "video",
    params: { properties: { prompt: { type: "string", default: "" }, seed: { type: "integer", default: -1 },
      steps: { type: "integer", default: 6 }, duration: { type: "number", default: 5 },
      lora: { enum: ["", "h3-adapter"], default: "" }, lora_strength: { type: "number", default: 1 } } } };
  lab.kinds = [h3, generation, kreaKind()];
  vi.mocked(lab.api.training.loras).mockResolvedValue([early, other, kreaLora()]);
  app = mount(App, { target: document.body }); await settle();
  flushSync(() => { lab.draft = { kind: h3.id, params: {
    prompt: "keep this video prompt", seed: 456, steps: 8, duration: 7, lora: "h3-adapter", lora_strength: 0.65,
  } }; }); await settle();
  const snapshot = () => [...document.querySelectorAll<HTMLInputElement | HTMLTextAreaElement | HTMLSelectElement>(".create input, .create textarea, .create select")]
    .map((element) => ({ tag: element.tagName, value: element.value, disabled: element.disabled }));
  const before = snapshot();
  expect(before.some((field) => field.value === "h3-adapter")).toBe(true);
  expect(before.some((field) => field.value === "0.65")).toBe(true);
  await useEarly(target === "MOSS" ? "Early portrait" : "Early Krea");
  expect(snapshot()).toEqual(before);
  expect(localStorage.getItem("lab.kind.1")).toBe("h3.t2v");
  expect(lab.queue).not.toHaveBeenCalled();
  expect(lab.toasts.some((t) => t.text.includes("No adapters were removed"))).toBe(true);
  expect(lab.loraHandoff).toBeNull();
});

const modelSelect = () => [...document.querySelectorAll<HTMLLabelElement>(".create label.field")]
  .find((label) => label.querySelector("span")?.textContent === "Model")!.querySelector("select")!;
const setModel = (model: string) => flushSync(() => { const select = modelSelect(); select.value = model; select.dispatchEvent(new Event("change", { bubbles: true })); });
const enableKrea = () => { lab.kinds = [generation, kreaKind()]; vi.mocked(lab.api.training.loras).mockResolvedValue([early, other, kreaLora()]); };

it.each([0.75, 0])("only blocks Krea to MOSS handoff when SDA is active (strength %s)", async (sda) => {
  enableKrea(); app = mount(App, { target: document.body }); await settle();
  flushSync(() => { lab.draft = { kind: "krea.t2i", params: { ...formValues, model: "dark-beast-3", sda } }; }); await settle();
  await useEarly();
  expect(lab.queue).not.toHaveBeenCalled();
  expect(localStorage.getItem("lab.kind.1")).toBe(sda > 0 ? "krea.t2i" : "moss.t2i");
  if (sda > 0) {
    expect(document.querySelector<HTMLInputElement>("#field-sda")?.value).toBe(String(sda));
    expect(lab.toasts.some((t) => t.text.includes("Set SDA to 0"))).toBe(true);
  } else {
    expect(document.querySelector(".create .name")?.textContent).toContain("Early portrait");
  }
});

it("keeps Krea's community default and uses RAW/Turbo defaults only on explicit model choice changes", async () => {
  enableKrea(); localStorage.setItem("lab.kind.1", "krea.t2i");
  app = mount(App, { target: document.body }); await settle();
  expect(modelSelect().value).toBe("dark-beast-3");
  setModel("krea2-raw"); await settle();
  expect(document.querySelector<HTMLInputElement>("#field-steps")!.value).toBe("52");
  expect(document.querySelector<HTMLInputElement>("#field-cfg")!.value).toBe("4.5");
  setModel("krea2-turbo"); await settle();
  expect(document.querySelector<HTMLInputElement>("#field-steps")!.value).toBe("8");
  expect(document.querySelector<HTMLInputElement>("#field-cfg")!.value).toBe("1");
  expect(lab.queue).not.toHaveBeenCalled();
});
it.each(["moss.t2i", "redmix-3", "krea2-raw", "krea2-turbo"])("uses a Krea checkpoint from %s, preserving explicit values and never imposing MOSS profile", async (source) => {
  enableKrea(); app = mount(App, { target: document.body }); await settle();
  flushSync(() => { lab.draft = { kind: source === "moss.t2i" ? source : "krea.t2i", params: { ...formValues, ...(source !== "moss.t2i" ? { model: source } : {}) } }; }); await settle();
  await useEarly("Early Krea");
  expect(localStorage.getItem("lab.kind.1")).toBe("krea.t2i");
  expect(modelSelect().value).toBe(source === "moss.t2i" ? "krea2-turbo" : source);
  expect(document.querySelector(".create .name")?.textContent).toContain("Early Krea · step 250");
  expect(lab.queue).not.toHaveBeenCalled();
  click("Queue"); await settle();
  const params = vi.mocked(lab.queue).mock.calls[0][0].params;
  expect(params).toMatchObject({ model: source === "moss.t2i" ? "krea2-turbo" : source,
    prompt: formValues.prompt, seed: formValues.seed, steps: formValues.steps, cfg: formValues.cfg,
    width: formValues.width, height: formValues.height, trained_loras: [{ id: "krea-managed", strength: 1 }] });
  expect(params).not.toHaveProperty("profile");
});
it("refuses to drop selected MOSS adapters during Krea handoff and allows community rendering after manual model changes", async () => {
  enableKrea(); app = mount(App, { target: document.body }); await settle();
  flushSync(() => { lab.draft = { kind: "moss.t2i", params: { ...formValues, model: "auto", profile: "standard", trained_loras: [{ id: early.id, strength: 0.8 }] } }; }); await settle();
  await useEarly("Early Krea");
  expect(localStorage.getItem("lab.kind.1")).toBe("moss.t2i");
  expect(document.querySelector(".create .name")?.textContent).toContain("Early portrait");
  expect(lab.queue).not.toHaveBeenCalled();
  flushSync(() => { lab.draft = { kind: "krea.t2i", params: { ...formValues, model: "krea2-raw", trained_loras: [{ id: "krea-managed", strength: 0.8 }] } }; }); await settle();
  setModel("dark-beast-3"); await settle();
  expect(document.querySelector(".create .name")?.textContent).toContain("Early Krea");
  click("Queue"); await settle();
  expect(vi.mocked(lab.queue).mock.calls[0][0].params).toMatchObject({ model: "dark-beast-3",
    trained_loras: [{ id: "krea-managed", strength: 0.8 }] });
});

it("refuses missing official model metadata rather than silently falling back to a community checkpoint", async () => {
  enableKrea();
  lab.kinds = lab.kinds.map((kind) => kind.id === "krea.t2i" ? { ...kind, params: { ...kind.params, properties: {
    ...kind.params.properties, model: { enum: ["dark-beast-3"], default: "dark-beast-3" },
  } } } : kind);
  app = mount(App, { target: document.body }); await settle();
  await useEarly("Early Krea");
  expect(localStorage.getItem("lab.kind.1")).toBe("moss.t2i");
  expect(lab.toasts.some((toast) => toast.text.includes("does not declare this checkpoint"))).toBe(true);
  expect(lab.queue).not.toHaveBeenCalled();
});
it("keeps explicit Krea settings and compatible adapter strengths across catalog and metadata refreshes", async () => {
  enableKrea(); app = mount(App, { target: document.body }); await settle();
  flushSync(() => { lab.draft = { kind: "krea.t2i", params: { ...formValues, model: "krea2-raw", trained_loras: [{ id: "krea-managed", strength: 0.65 }] } }; }); await settle();
  await useEarly("Early Krea");
  flushSync(() => { lab.kinds = lab.kinds.map((kind) => ({ ...kind })); });
  await lab.loadTrainedLoras(); await settle();
  expect(modelSelect().value).toBe("krea2-raw");
  expect(lab.queue).not.toHaveBeenCalled();
  click("Queue"); await settle();
  expect(vi.mocked(lab.queue).mock.calls[0][0].params).toMatchObject({ model: "krea2-raw", steps: 30, cfg: 4,
    trained_loras: [{ id: "krea-managed", strength: 0.65 }] });
});

it.each(["Krea2", "MOSS"])("refuses an extra %s checkpoint at the manifest's adapter limit without changing the form or queuing", async (family) => {
  const target = family === "Krea2" ? kreaLora() : early;
  const kind = family === "Krea2" ? kreaKind() : generation;
  const limit = kind.params.properties!.trained_loras.maxItems!;
  const existing = Array.from({ length: limit }, (_, i) => ({ ...target, id: `existing-${i}`, nickname: `Saved ${i}` }));
  lab.kinds = [generation, kreaKind()];
  vi.mocked(lab.api.training.loras).mockResolvedValue([target, ...existing]);
  app = mount(App, { target: document.body }); await settle();
  flushSync(() => { lab.draft = { kind: kind.id, params: { ...formValues, model: family === "Krea2" ? "krea2-raw" : "auto", profile: "standard",
    trained_loras: existing.map((lora, i) => ({ id: lora.id, strength: 0.25 + i / 10 })) } }; }); await settle();
  const snapshot = () => [...document.querySelectorAll<HTMLInputElement | HTMLTextAreaElement | HTMLSelectElement>(".create input, .create textarea, .create select")]
    .map((element) => ({ tag: element.tagName, value: element.value, disabled: element.disabled }));
  const before = snapshot();
  await useEarly(target.nickname!);
  expect(snapshot()).toEqual(before);
  expect(document.querySelectorAll(".create .name")).toHaveLength(limit);
  expect(document.querySelector(".create")!.textContent).toContain(`max ${limit}`);
  expect(lab.toasts.some((toast) => toast.text.includes(`at most ${limit}`))).toBe(true);
  expect(lab.queue).not.toHaveBeenCalled();
});
it("blocks restored Krea selections above the manifest limit before submission", async () => {
  const catalog = Array.from({ length: 5 }, (_, i) => ({ ...kreaLora(), id: `krea-${i}` }));
  enableKrea(); vi.mocked(lab.api.training.loras).mockResolvedValue(catalog);
  app = mount(App, { target: document.body }); await settle();
  flushSync(() => { lab.draft = { kind: "krea.t2i", params: { ...formValues, model: "krea2-turbo",
    trained_loras: catalog.map((lora) => ({ id: lora.id, strength: 1 })) } }; }); await settle();
  expect(document.querySelector('.create [role="alert"]')?.textContent).toContain("at most 4");
  expect(button("Queue").disabled).toBe(true);
  expect(lab.queue).not.toHaveBeenCalled();
});

const prompt = () => document.querySelector<HTMLTextAreaElement>(".create textarea")!;
const type = (control: HTMLInputElement | HTMLTextAreaElement, value: string) => flushSync(() => {
  control.value = value;
  control.dispatchEvent(new Event("input", { bubbles: true }));
});
const shortcut = (target: HTMLElement, modifier: "ctrlKey" | "metaKey") => flushSync(() => {
  target.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", [modifier]: true, bubbles: true, cancelable: true }));
});
const description = (control: HTMLElement) => control.getAttribute("aria-describedby")?.split(" ")
  .map((id) => document.getElementById(id)?.textContent).join(" ");

it.each(["Queue", "ctrlKey", "metaKey"] as const)("blocks a missing required prompt via %s and clears the error on correction", async (submit) => {
  lab.kinds = [{ ...generation, params: { ...generation.params, required: ["prompt"] } }];
  app = mount(App, { target: document.body }); await settle();
  expect(prompt().getAttribute("aria-invalid")).not.toBe("true");
  type(prompt(), "  \n ");
  if (submit === "Queue") click("Queue");
  else shortcut(prompt(), submit);
  await settle();
  expect(lab.queue).not.toHaveBeenCalled();
  expect(prompt().getAttribute("aria-invalid")).toBe("true");
  expect(description(prompt())).toContain("Enter a prompt.");
  expect(document.activeElement).toBe(prompt());

  type(prompt(), "  a portrait  ");
  expect(prompt().getAttribute("aria-invalid")).not.toBe("true");
  expect(description(prompt()) ?? "").not.toContain("Enter a prompt.");
  shortcut(prompt(), "metaKey");
  expect(lab.queue).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ params: expect.objectContaining({ prompt: "  a portrait  " }) }));
});

it("checks the media slot minimum on a promptless kind and accepts linked outputs", async () => {
  const kind: Kind = { ...generation, id: "test.upscale", params: { properties: { scale: { enum: [2, 4], default: 2 } } },
    inputs: [{ field: "images", media: ["image"], min: 2, max: 3 }, { field: "references", media: ["image"], min: 0, max: 1 }] };
  lab.kinds = [kind];
  lab.draft = { kind: kind.id, inputs: { images: [{ job: 12, output: 0 }] } };
  app = mount(App, { target: document.body }); await settle();
  click("Queue"); await settle();
  expect(lab.queue).not.toHaveBeenCalled();
  const picker = document.querySelector<HTMLInputElement>('input[aria-label="Upload images"]')!;
  expect(document.activeElement).toBe(picker);
  expect(description(picker)).toContain("Add at least 2 inputs");
  const optional = document.querySelector<HTMLInputElement>('input[aria-label="Upload references"]')!;
  expect(optional.getAttribute("aria-invalid")).not.toBe("true");

  flushSync(() => { lab.draft = { kind: kind.id, inputs: { images: [{ job: 13, output: 1 }] } }; }); await settle();
  click("Queue"); await settle();
  expect(lab.queue).toHaveBeenCalledExactlyOnceWith({ kind: kind.id, params: { scale: 2 }, count: 1,
    inputs: { images: [{ job: 12, output: 0 }, { job: 13, output: 1 }] } });
});

it("keeps a restored seed and sampling settings in Advanced, and queues -1 only in random mode", async () => {
  lab.draft = { kind: generation.id, params: formValues };
  app = mount(App, { target: document.body }); await settle();
  const advanced = [...document.querySelectorAll<HTMLDetailsElement>(".create details")].find((d) => d.querySelector("summary")?.textContent?.startsWith("Advanced"));
  expect(advanced?.open).toBe(false);
  expect(advanced!.querySelector("summary")!.textContent).toContain("Seed 123"); // the closed section says what it holds
  expect(prompt().closest("details")).toBeNull();
  expect(modelSelect().closest("details")).toBeNull();
  const seed = () => advanced!.querySelector<HTMLInputElement>("#field-seed");
  const mode = (name: string) => [...advanced!.querySelectorAll<HTMLButtonElement>('[aria-label="Seed mode"] button')].find((b) => b.textContent === name)!;
  expect(mode("Fixed").getAttribute("aria-pressed")).toBe("true");
  expect(seed()!.value).toBe("123");
  advanced!.querySelector("summary")!.click();
  flushSync(() => mode("Random").click());
  expect(seed()).toBeNull();
  click("Queue"); await settle();
  expect(lab.queue).toHaveBeenLastCalledWith(expect.objectContaining({ params: { ...formValues, seed: -1 } }));
  flushSync(() => mode("Fixed").click());
  expect(seed()!.value).toBe("123");
  type(seed()!, "0");
  advanced!.querySelector("summary")!.click();
  click("Queue"); await settle();
  expect(lab.queue).toHaveBeenLastCalledWith(expect.objectContaining({ params: { ...formValues, seed: 0 } }));
});

it("keeps the worker's default prompt and seed without forcing Advanced open", async () => {
  const kind: Kind = { ...generation, id: "test.prompted-upscale", params: { required: [], properties: {
    prompt: { type: "string", minLength: 1, default: "Keep the detail" }, seed: { type: "integer", minimum: -1, default: -1 },
  } } };
  lab.kinds = [kind];
  app = mount(App, { target: document.body }); await settle();
  expect(prompt().required).toBe(false);
  expect(prompt().value).toBe("Keep the detail");
  expect(document.querySelector<HTMLDetailsElement>(".create details")!.open).toBe(false);
  click("Queue"); await settle();
  expect(lab.queue).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ params: { prompt: "Keep the detail", seed: -1 } }));
});

it("does not queue a blank fixed seed or an invalid job count", async () => {
  lab.draft = { kind: generation.id, params: formValues };
  app = mount(App, { target: document.body }); await settle();
  const seed = document.querySelector<HTMLInputElement>("#field-seed")!;
  type(seed, ""); click("Queue"); await settle();
  expect(lab.queue).not.toHaveBeenCalled();
  expect(seed.closest("details")?.open).toBe(true);
  expect(description(seed)).toContain("choose Random");
  type(seed, "123");
  const count = document.querySelector<HTMLInputElement>(".count input")!;
  type(count, "1.5"); shortcut(count, "ctrlKey"); await settle();
  expect(lab.queue).not.toHaveBeenCalled();
  expect(description(count)).toContain("whole number from 1 to 64");
});

it("chooses the job kind as a model family and a task, and says why a task cannot run", async () => {
  const kind = (id: string, title: string, available = true): Kind => ({ ...generation, id, title, form: id.split(".")[0], available, reason: available ? null : "its image is not built" });
  lab.kinds = [kind("qwen.t2i", "Qwen · text to image"), kind("qwen.edit", "Qwen · edit", false), kind("krea.t2i", "Krea 2 · text to image")];
  app = mount(App, { target: document.body }); await settle();
  const pressed = (label: string) => [...document.querySelectorAll(`[aria-label="${label}"] [aria-pressed="true"]`)].map((b) => b.textContent);
  expect(document.querySelector(".create")!.textContent).toContain("Qwen");
  expect(button("Krea 2")).toBeUndefined();
  expect(pressed("Task")).toEqual(["Text to image"]);
  click("Edit"); await settle();
  expect(localStorage.getItem("lab.kind.1")).toBe("qwen.edit");
  expect(document.querySelector(".create")!.textContent).toContain("its image is not built");
  expect(button("Queue").disabled).toBe(true);
  browse("Krea 2"); await settle();
  expect(localStorage.getItem("lab.kind.1")).toBe("krea.t2i");
  expect(document.querySelector('[aria-label="Task"]')).toBeNull(); // one task: no choice to show
});

it("sets the size from an aspect shape and a resolution tier, with the numbers behind Custom", async () => {
  lab.kinds = [{ ...generation, params: { ...generation.params, "x-sizes": [
    { label: "1:1 · 1 MP", width: 1024, height: 1024 }, { label: "1:1 · 4 MP", width: 2048, height: 2048 }, { label: "16:9 · 4 MP", width: 2720, height: 1536 },
  ] } }];
  app = mount(App, { target: document.body }); await settle();
  expect(document.querySelector('input[aria-label="width"]')).toBeNull();
  click("4 MP"); click("16:9"); click("Queue"); await settle();
  expect(lab.queue).toHaveBeenLastCalledWith(expect.objectContaining({ params: expect.objectContaining({ width: 2720, height: 1536 }) }));
  click("Custom");
  type(document.querySelector<HTMLInputElement>('input[aria-label="width"]')!, "1280");
  expect(document.querySelector('[aria-label="Aspect"] [aria-pressed="true"]')!.textContent).toContain("Custom");
});

it("queues ACE Music with optional multiline lyrics and ABC scores and rejects fractional seconds", async () => {
  lab.kinds = [{ ...generation, id: "ace.t2m", title: "ACE Music v1 Flash", worker: "ace", form: "ace", output: "audio",
    params: { required: ["prompt"], properties: { prompt: { type: "string", maxLength: 1024 }, lyrics: { type: "string", default: "", maxLength: 3040 },
      abc: { type: "boolean", default: false }, score: { type: "string", default: "", maxLength: 32768 },
      duration: { type: "integer", minimum: 1, maximum: 600, default: 60 }, seed: { type: "integer", default: -1 } } } }, generation];
  app = mount(App, { target: document.body }); await settle();
  expect(document.querySelector('.create a[href="https://acemusic.ai"]')?.textContent).toBe("ACE Music");
  const [prompt, lyrics, score] = document.querySelectorAll<HTMLTextAreaElement>(".create textarea");
  expect([prompt.maxLength, lyrics.maxLength, score.maxLength]).toEqual([1024, 3040, 32768]);
  const enter = (field: HTMLTextAreaElement | HTMLInputElement, value: string) => flushSync(() => {
    field.value = value; field.dispatchEvent(new Event("input"));
  });
  enter(prompt, "folk"); click("Queue"); await settle();
  expect(lab.queue).toHaveBeenCalledWith(expect.objectContaining({ kind: "ace.t2m", params: { prompt: "folk", lyrics: "", abc: false, score: "", duration: 60, seed: -1 } }));
  flushSync(() => [...document.querySelectorAll(".create label")].find((l) => l.textContent.trim() === "Generate ABC score")!.querySelector("input")!.click());
  enter(score, "X:1\nK:C");
  enter(lyrics, "one\ntwo");
  browse("MOSS"); browse("ACE Music v1 Flash");
  const duration = document.querySelector<HTMLInputElement>("#field-duration")!;
  enter(duration, "1.5"); click("Queue"); await settle();
  expect(lab.queue).toHaveBeenCalledTimes(1);
  enter(duration, "600"); click("Queue"); await settle();
  expect(lab.queue).toHaveBeenLastCalledWith(expect.objectContaining({ params: expect.objectContaining({ lyrics: "one\ntwo", abc: true, score: "X:1\nK:C", duration: 600 }) }));
});

const melody = { type: "boolean", default: false };
const music: Kind = { ...generation, id: "ace.t2m", form: "ace", worker: "ace", title: "ACE · Music", output: "audio",
  inputs: [{ field: "reference", media: ["audio"], min: 0, max: 1 }], params: { properties: { prompt: { type: "string" },
    score: { type: "string", default: "" }, duration: { type: "integer", default: 60 }, melody_only: melody } } };
const transcribe: Kind = { ...music, id: "ace.transcribe", title: "ACE · Transcribe", output: "score",
  inputs: [{ ...music.inputs[0], min: 1 }], params: { properties: { melody_only: melody } } };

it("requires audio for transcription and blocks a reference with a written score", async () => {
  lab.kinds = [transcribe, music];
  app = mount(App, { target: document.body }); await settle();
  expect(document.querySelector('.create input[type=file]')?.getAttribute("accept")).toBe("audio/*");
  expect(document.querySelector(".create")?.textContent).toContain("SheetSage2 · non-commercial");
  click("Queue"); await settle();
  expect(lab.queue).not.toHaveBeenCalled();
  const inputs = { reference: [{ job: 7 }] };
  lab.compose({ kind: transcribe.id, inputs }); await settle();
  flushSync(() => document.querySelector<HTMLInputElement>('.create .fields input[type=checkbox]')!.click());
  click("Queue"); await settle();
  expect(lab.queue).toHaveBeenCalledWith(expect.objectContaining({ kind: transcribe.id, inputs, params: { melody_only: true } }));
  lab.compose({ kind: music.id, inputs, params: { score: "X:1" } }); await settle();
  click("Queue"); await settle();
  expect(lab.queue).toHaveBeenCalledTimes(1);
  expect(document.activeElement?.getAttribute("aria-invalid")).toBe("true");
});

it("shows a media-free transcription and edits it in Music without the reference", async () => {
  lab.kinds = [music, transcribe];
  const score = "X:1\nK:C";
  lab.jobs = [{ kind: transcribe.id, worker: "ace", id: 8, created: 1, started: 2, finished: 3, params: {}, inputs: [], state: "done", meta: { score } }];
  app = mount(App, { target: document.body }); await settle();
  lab.compose({ kind: music.id, inputs: { reference: [{ job: 7 }] }, params: { prompt: "folk" } }); await settle();
  expect(document.querySelector<HTMLTextAreaElement>(".feed textarea")?.value).toBe(score);
  click("Edit in ACE Music"); await settle();
  const editor = document.activeElement as HTMLTextAreaElement;
  expect(editor.value).toBe(score);
  editor.value += "\nCDEF"; editor.dispatchEvent(new Event("input"));
  click("Queue"); await settle();
  expect(lab.queue).toHaveBeenCalledWith(expect.objectContaining({ kind: music.id, inputs: {}, params: expect.objectContaining({ prompt: "folk", score: editor.value }) }));
});

it("queues speech with schema-specific multiline fields and an optional audio reference", async () => {
  const text = { type: "string", maxLength: 500 };
  lab.kinds = ["VoxCPM", "Irodori", "OmniVoice", "VibeVoice"].map((name): Kind => ({
    ...generation, id: `${name.toLowerCase()}.tts`, worker: name.toLowerCase(), title: `Speech · ${name === "VoxCPM" ? "VoxCPM2" : name}`, form: "speech", output: "audio",
    inputs: [{ field: "reference", media: ["audio"], min: 0, max: 1 }],
    params: { required: ["prompt"], properties: { prompt: text, format: { enum: ["wav", "mp3"], default: "wav" },
      ...(name === "OmniVoice" ? { instruction: text, reference_text: text } : {}) } },
  }));
  app = mount(App, { target: document.body }); await settle();
  const form = document.querySelector(".create")!;
  expect(form.textContent).toContain("Spoken text (required)");
  expect(form.textContent).not.toMatch(/ACE Music|SheetSage|music style|ABC score|Lyrics/);
  expect(form.querySelectorAll("textarea")).toHaveLength(1);
  expect(form.querySelector('input[type=file]')?.getAttribute("accept")).toBe("audio/*");
  click("Queue"); await settle(); expect(lab.queue).not.toHaveBeenCalled();
  type(form.querySelector("textarea")!, "Hello"); click("Queue"); await settle();
  expect(lab.queue).toHaveBeenCalledWith(expect.objectContaining({ kind: "voxcpm.tts", inputs: {}, params: { prompt: "Hello", format: "wav" } }));
  expect(form.textContent).toContain("30 seconds");
  browse("OmniVoice"); await settle();
  const inputs = { reference: [{ job: 7 }] };
  lab.compose({ kind: "omnivoice.tts", inputs }); await settle();
  const [, instruction, transcript] = form.querySelectorAll<HTMLTextAreaElement>(".fields textarea");
  click("Queue"); await settle();
  expect(lab.queue).toHaveBeenCalledTimes(1);
  expect(transcript.required).toBe(true);
  type(instruction, "Slow\nand soft"); type(transcript, "One\ntwo"); click("Queue"); await settle();
  expect(lab.queue).toHaveBeenLastCalledWith(expect.objectContaining({ kind: "omnivoice.tts", inputs,
    params: { prompt: "Hello", format: "wav", instruction: "Slow\nand soft", reference_text: "One\ntwo" } }));
});

it("blocks speech references longer than 30 seconds", async () => {
  lab.kinds = [{ ...music, id: "vibevoice.tts", worker: "vibevoice", title: "Speech · VibeVoice", form: "speech",
    params: { required: ["prompt"], properties: { prompt: { type: "string" } } } }];
  lab.items = [{ id: 42, job_id: null, origin: "upload", media: "audio", mime: "audio/wav", size: 100, duration: 31,
    favorite: false, created: 0, output: 0, url: "/clip", thumb: null }];
  app = mount(App, { target: document.body }); await settle();
  lab.compose({ kind: "vibevoice.tts", params: { prompt: "Hello" }, inputs: { reference: [{ item: 42 }] } }); await settle();
  click("Queue"); await settle();
  expect(lab.queue).not.toHaveBeenCalled();
  expect(document.querySelector(".create .field-error")?.textContent).toContain("shorter audio reference");
});

it("shows all model categories and selects VibeVoice by size", async () => {
  const voices = ["VoxCPM2", "OmniVoice", "Irodori-TTS v5 Small (Japanese)", "VibeVoice 1.5B", "VibeVoice 7B"];
  lab.kinds = [music, { ...generation, form: "sam3", title: "SAM 3 · segment" },
    { ...generation, id: "h3.t2v", form: "h3", title: "H3 · text to video", output: "video" }, kreaKind(),
    ...voices.map((name) => ({ ...music, id: name.replace(" ", "").toLowerCase() + ".tts", form: "speech", title: `Speech · ${name}` }))];
  app = mount(App, { target: document.body }); await settle();
  click("Browse");
  const groups = [...document.querySelectorAll('dialog fieldset')];
  expect(groups.map((g) => g.querySelector("legend")?.textContent)).toEqual(["Image", "Video", "Music", "Speech", "Segmentation"]);
  expect([...groups[3].querySelectorAll("button.family")].map((b) => b.textContent)).toEqual([...voices.slice(0, 3), "VibeVoice"]);
  click("VibeVoice"); await settle();
  expect(document.querySelector('[aria-label="Size"] [aria-pressed="true"]')?.textContent).toBe("1.5B");
  click("7B"); await settle();
  expect(localStorage.getItem("lab.kind.1")).toBe("vibevoice7b.tts");
});

it("explains dialogue and shows speaker voice choices before Advanced", async () => {
  lab.kinds = [{ ...generation, id: 'vibevoice.tts', title: 'Speech · VibeVoice 1.5B', form: 'speech', output: 'audio',
    params: { properties: { prompt: { type: 'string' }, voice_1: { type: 'string', enum: ['Alice','Maya'], default: 'Alice' } } } }];
  app = mount(App, { target: document.body }); await settle();
  expect(document.querySelector('.create')?.textContent).toContain('Speaker 1:');
  expect(document.querySelector('.create select option[value="Maya"]')?.closest('details')).toBeNull();
});

const mesh: Kind = { ...generation, id: "hunyuan3d.shape", form: "hunyuan3d", title: "Hunyuan3D 2.1 · shape", output: "mesh",
  inputs: [{ field: "image", media: ["image"], min: 1, max: 1 }], params: { properties: { steps: { type: "integer", default: 17 } } } };
it("queues one reference image and links its first output without sending text to 3D", async () => {
  lab.kinds = [mesh, { ...generation, id: "zimage.t2i", title: "Z-Image" }];
  app = mount(App, { target: document.body }); await settle();
  browse("Hunyuan3D 2.1"); click("Text to 3D"); click("Queue"); await settle();
  expect(lab.queue).not.toHaveBeenCalled();
  const text = document.querySelector<HTMLTextAreaElement>(".create textarea")!;
  text.value = "clay vase"; text.dispatchEvent(new Event("input"));
  vi.mocked(lab.queue).mockResolvedValueOnce([42]);
  click("Queue"); await settle();
  expect(lab.queue).toHaveBeenNthCalledWith(1, expect.objectContaining({kind: "zimage.t2i", params: expect.objectContaining({ prompt: "clay vase" })}));
  expect(lab.queue).toHaveBeenNthCalledWith(2, { kind: mesh.id, params: { steps: 17 }, inputs: { image: [{ job: 42, output: 0 }] }, count: 1 });
});

it("requires both retexture slots and reuses a GLB without a thumbnail", async () => {
  const retexture: Kind = { ...mesh, id: "hunyuan3d.retexture", inputs: [...mesh.inputs, { field: "mesh", media: ["mesh"], min: 1, max: 1 }] };
  lab.kinds = [mesh, { ...mesh, id: "hunyuan3d.textured" }, retexture, { ...generation, id: "zimage.t2i", title: "Z-Image" }];
  lab.items = [1, 2].map(id => ({ id, media: id === 1 ? "mesh" : "image", origin: "upload", thumb: null, job_id: null, mime: "", size: 1, favorite: false, created: 1, output: 0, url: `/media/${id}` }));
  app = mount(App, { target: document.body }); await settle();
  browse("Hunyuan3D 2.1"); click("Textured"); click("Retexture"); click("Text to 3D");
  expect(document.querySelector<HTMLInputElement>('[aria-label="Upload mesh"]' )?.accept).toContain(".glb");
  lab.compose({ kind: retexture.id, inputs: { mesh: [{ item: 1 }] } }); await settle();
  expect(document.querySelector(".create")?.textContent).toContain("GLB #1");
  expect(document.querySelector(".create textarea")).not.toBeNull();
  click("Queue"); await settle();
  expect(lab.queue).not.toHaveBeenCalled();
  lab.compose({ kind: retexture.id, inputs: { image: [{ item: 2 }] } }); await settle();
  click("Queue"); await settle();
  expect(lab.queue).toHaveBeenCalledWith({ kind: retexture.id, params: { steps: 17 }, inputs: { mesh: [{ item: 1 }], image: [{ item: 2 }] }, count: 1 });
});

it("groups both WorldMirror tasks in 3D and queues ordered images with schema settings", async () => {
  const images: Kind = { ...mesh, id: "worldmirror.images", form: "worldmirror", title: "WorldMirror 2.0 · images", output: "scene",
    inputs: [{ field: "images", media: ["image"], min: 2, max: 32 }] };
  lab.kinds = [generation, images, { ...images, id: "worldmirror.video", title: "WorldMirror 2.0 · video",
    inputs: [{ field: "video", media: ["video"], min: 1, max: 1 }] }];
  app = mount(App, { target: document.body }); await settle();
  browse("WorldMirror 2.0"); click("Video");
  expect(document.querySelector<HTMLInputElement>('[aria-label="Upload video"]')?.accept).toBe("video/*");
  lab.compose({ kind: images.id, inputs: { images: [{ item: 8 }, { item: 4 }] } }); await settle();
  expect(document.body.textContent).toContain("2–32");
  click("Queue"); await settle();
  expect(lab.queue).toHaveBeenCalledWith({ kind: images.id, inputs: { images: [{ item: 8 }, { item: 4 }] }, params: { steps: 17 }, count: 1 });
});

const views: Kind = { ...mesh, id: "fdanyone.views", form: "fdanyone", title: "4DAnyone · generate views", output: "scene",
  params: { properties: { views_per_layer: { type: "integer", default: 24, minimum: 4, maximum: 72 },
    layer_pitches: { type: "string", default: "15" } } },
  inputs: [{ field: "video", media: ["video"], min: 1, max: 1 }, { field: "references", media: ["video"], min: 0, max: 4 }] };

it("rejects invalid 4DAnyone pitches and view totals", async () => {
  lab.kinds = [views];
  app = mount(App, { target: document.body }); await settle();
  for (const [layer_pitches, views_per_layer] of [["0,0", 6], ["-16", 6], ["46", 6], ["1.5", 6], ["15,", 6], ["15", 7], ["0,15", 42]]) {
    lab.compose({ kind: views.id, inputs: { video: [{ item: 2 }] }, params: { layer_pitches, views_per_layer } });
    await settle(); click("Queue"); await settle();
    expect(lab.queue).not.toHaveBeenCalled();
    expect(document.querySelector('[aria-invalid="true"]')).not.toBeNull();
  }
});

it("queues 4DAnyone videos and takes a views job instead of a scene upload", async () => {
  const reconstruct: Kind = { ...views, params: { properties: { steps: { type: "integer", default: 100000 } } },
    id: "fdanyone.reconstruct", title: "4DAnyone · reconstruct",
    inputs: [{ field: "views", source_kind: "fdanyone.views", media: ["scene"], min: 1, max: 1 }] };
  lab.kinds = [generation, views, reconstruct];
  app = mount(App, { target: document.body }); await settle();
  browse("4DAnyone");
  const inputs = { video: [{ item: 2 }], references: [{ item: 4 }, { item: 3 }, { item: 5 }, { item: 6 }] };
  const params = { views_per_layer: 9, layer_pitches: "-15, 45" };
  lab.compose({ kind: views.id, inputs, params }); await settle(); click("Queue"); await settle();
  expect(lab.queue).toHaveBeenCalledWith({ kind: views.id, inputs, params, count: 1 });
  click("Reconstruct");
  expect(document.querySelector('[aria-label="Upload views"]')).toBeNull();
  const linked = { views: [{ job: 7, output: 0 }] };
  lab.compose({ kind: reconstruct.id, inputs: linked }); await settle(); click("Queue"); await settle();
  expect(lab.queue).toHaveBeenLastCalledWith({ kind: reconstruct.id, inputs: linked, params: { steps: 100000 }, count: 1 });
});

it("applies a dialogue direction without replacing the spoken line", async () => {
  lab.kinds = [{ ...generation, id: "qwen3tts.custom", title: "Speech · Qwen3-TTS · Custom Voice", form: "speech", output: "audio",
    prompt_guide: "/api/kinds/qwen3tts.custom/prompt-guide", params: { properties: { prompt: { type: "string", default: "Stay." }, instruction: { type: "string", default: "Quiet." } } } }];
  vi.spyOn(lab.api, "promptGuide").mockResolvedValue({ rules: "Try a change in pace.", examples: [{ title: "Fear", instruction: "A shaky whisper." }] });
  app = mount(App, { target: document.body }); await settle();
  const guide = [...document.querySelectorAll("summary")].find(s => s.textContent.includes("Dialogue guide"))!.parentElement!;
  guide.querySelector("summary")!.click(); guide.dispatchEvent(new Event("toggle")); await settle();
  click("Replace instruction");
  expect([...document.querySelectorAll("textarea")].map(t => t.value)).toEqual(expect.arrayContaining(["Stay.", "A shaky whisper."]));
  click("Undo instruction");
  expect([...document.querySelectorAll("textarea")].map(t => t.value)).toContain("Quiet.");
});

const qwen: Kind = { ...generation, id: "qwen.t2i", form: "qwen", title: "Qwen · text to image", enhance: "image" };
const edit: Kind = { ...qwen, id: "qwen.edit", title: "Qwen · edit", inputs: [{ field: "images", min: 1, max: 3, media: ["image"] }] };
it.each([false, true])("keeps settings and inputs on task selection (round trip: %s)", async (switchAway) => {
  lab.kinds = [qwen, edit];
  app = mount(App, { target: document.body }); await settle();
  const inputs = { images: [{ job: 7 }] };
  lab.compose({ kind: edit.id, params: formValues, inputs }); await settle();
  if (switchAway) { click("Text to image"); type(prompt(), "another draft"); }
  click("Edit"); click("Queue"); await settle();
  expect(lab.queue).toHaveBeenCalledWith(expect.objectContaining({ kind: edit.id, params: formValues, inputs }));
});

it.each([false, true])("offers a late enhancement without replacing edits (switch tasks: %s)", async (switchAway) => {
  lab.kinds = [qwen, edit];
  lab.settings = { model: "test", base_url: "", has_api_key: false };
  let finish!: () => void;
  vi.spyOn(lab.api, "enhance").mockReturnValue(new Promise(resolve => {
    finish = () => resolve({ prompt: "proposal", model: "test", rules_sha256: "" });
  }));
  app = mount(App, { target: document.body }); await settle();
  type(prompt(), "original"); click("Enhance prompt");
  if (switchAway) click("Edit");
  type(prompt(), "new writing"); finish(); await settle();
  lab.settings = null;
  expect(prompt().value).toBe("new writing");
  if (switchAway) { click("Text to image"); expect(prompt().value).toBe("original"); }
  click("Apply suggestion"); expect(prompt().value).toBe("proposal");
  click("Undo"); expect(prompt().value).toBe(switchAway ? "original" : "new writing");
});

it("adds a LoRA to the saved destination without replacing its settings", async () => {
  lab.kinds = [generation, qwen];
  app = mount(App, { target: document.body }); await settle();
  lab.compose({ kind: generation.id, params: formValues }); await settle();
  browse("Qwen"); type(prompt(), "different draft");
  await useEarly(); click("Queue"); await settle();
  expect(vi.mocked(lab.queue).mock.calls[0][0]).toMatchObject({ kind: generation.id, params: {
    ...formValues, model: "auto", profile: "standard", trained_loras: [{ id: early.id, strength: 1 }],
  } });
});

it("searches task descriptions and keeps favorites and recent selections per user", async () => {
  const edit = { ...generation, id: "edit", form: "edit", title: "Studio · edit", params: { description: "Restore old photos" } };
  lab.kinds = [generation, edit];
  app = mount(App, { target: document.body }); await settle();
  click("Browse");
  type(document.querySelector('dialog input[type="search"]')!, "OLD PHOTOS");
  expect(document.querySelector("dialog")!.textContent).toContain("Restore old photos");
  expect(button("MOSS")).toBeUndefined();
  flushSync(() => document.querySelector<HTMLButtonElement>('[aria-label="Favorite Studio · edit"]')!.click());
  click("Studio");
  await unmount(app);
  app = mount(App, { target: document.body }); await settle();
  click("Browse");
  for (const group of ["Favorites", "Recent"]) expect(document.querySelector(`dialog [aria-label="${group}"]`)?.textContent).toContain(edit.title);
  flushSync(() => { lab.user = { ...lab.user!, id: 2 }; });
  expect(document.querySelector('dialog [aria-label="Favorites"], dialog [aria-label="Recent"]')).toBeNull();
});

it("picks compatible Library items into the requested slot without leaving Create", async () => {
  lab.kinds = [{ ...generation, id: "test", params: {}, inputs: [
    { field: "first", media: ["image"], min: 0, max: 1 },
    { field: "second", media: ["image"], source_kind: "render", min: 1, max: 1 },
  ] }];
  const item = { id: 11, origin: "job", media: "image", kind: "render", url: "/11" } as Item;
  const items = vi.spyOn(lab.api, "items").mockResolvedValue({ items: [item, { ...item, id: 12, kind: "other" }, { ...item, id: 13, media: "video" }], next: null });
  app = mount(App, { target: document.body }); await settle();
  click("Pick render from Library");
  expect(lab.screen).toBe("create");
  await vi.waitFor(() => expect(buttonByLabel("Add image 11")).not.toBeNull());
  expect(items).toHaveBeenCalledWith(expect.objectContaining({ media: "image", kind: "render", origin: "job" }), undefined, 36);
  expect(buttonByLabel("Add image 12")).toBeNull();
  expect(buttonByLabel("Add video 13")).toBeNull();
  flushSync(() => buttonByLabel("Add image 11")!.click());
  expect(document.querySelector("dialog")).toBeNull();
  click("Queue"); await settle();
  expect(lab.queue).toHaveBeenCalledWith(expect.objectContaining({ inputs: { second: [{ item: 11 }] } }));
  function buttonByLabel(label: string) { return document.querySelector<HTMLButtonElement>(`dialog button[aria-label="${label}"]`); }
});
