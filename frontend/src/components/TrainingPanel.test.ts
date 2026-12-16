// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { flushSync, mount, unmount } from "svelte";
import TrainingPanel from "./TrainingPanel.svelte";
import App from "../App.svelte";
import { lab } from "../lib/lab.svelte";
import type { Job, TrainedLora, TrainingDataset, TrainingPreview } from "../lib/types";

const config = { name: "Study", base: "sft" as const, trigger: "subject", steps: 1000, rank: 16 as const,
  learning_rate: 0.0001, resolution: 768 as const, save_every: 250, seed: 42 };
const dataset = (): TrainingDataset => ({ id: "d", name: "Study", instructions: "", revision: 2, created: 1,
  config: { ...config }, images: [{ id: "a", name: "a.png", caption: "old", tags: [], width: 768, height: 768,
    size: 10, mime: "image/png", url: "/image/a", thumb: "/thumb/a" }] });
const job = (id = 7, state: Job["state"] = "done", enabled = true): Job => ({ id, kind: "moss.train", worker: "moss",
  params: { ...config, ...(enabled ? { preview_prompts: ["private scene", "new scene"] } : {}) }, state,
  created: 1, started: 2, finished: state === "done" ? 3 : null, inputs: [] });
const preview = (step: number): TrainingPreview => ({ step, width: 768, height: 768, inference_steps: 50,
  guidance_scale: 3, lora_strength: step ? 1 : 0, images: ["private scene", "new scene"].map((prompt, i) => ({
    prompt, seed: 42 + i, url: `/previews/${step}-${i}.png`, sha256: `${step}-${i}` })) });
let app: ReturnType<typeof mount>;
const buttons = (text: string) => [...document.querySelectorAll("button")].filter((b) => b.textContent?.trim() === text);
const button = (text: string) => { const b = buttons(text)[0]; if (!b) throw new Error(`Missing button: ${text}`); return b; };
const click = (b: HTMLElement) => flushSync(() => b.click());
// A list entry or a step: a button with its name in bold and a status line under it.
const named = (text: string) => {
  const b = [...document.querySelectorAll("button")].find((b) => b.querySelector("strong")?.textContent === text);
  if (!b) throw new Error(`Missing entry: ${text}`);
  return b;
};
const runItems = () => [...document.querySelectorAll<HTMLButtonElement>('[aria-label="Training run history"] button.item')];
const settle = async () => { for (let i = 0; i < 8; i++) { await Promise.resolve(); flushSync(); } };
const input = (element: HTMLInputElement | HTMLTextAreaElement | HTMLSelectElement, value: string, event = "input") => {
  flushSync(() => { element.value = value; element.dispatchEvent(new Event(event, { bubbles: true })); });
};
const deferred = <T,>() => { let resolve!: (value: T) => void; const promise = new Promise<T>((r) => { resolve = r; }); return { resolve, promise }; };

beforeEach(() => {
  localStorage.clear();
  lab.jobs = [];
  lab.items = [];
  lab.open = null;
  lab.recent = [];
  lab.draft = null;
  lab.screen = "create";
  lab.loraHandoff = null;
  lab.loaded = true;
  lab.kinds = [{ id: "moss.train", available: true, params: {}, inputs: [], title: "Train", worker: "moss",
    form: "training", output: "lora", max_runtime_s: 3600, reason: null }];
  lab.toasts = [];
  lab.trainedLoras = [];
  lab.settings = null;
  vi.spyOn(lab, "start").mockReturnValue(() => {});
  vi.spyOn(lab, "boot").mockResolvedValue();
  lab.user = { id: 1, name: "alex", admin: true, disabled: false, created: 0 };
  vi.spyOn(lab.api.training, "datasets").mockResolvedValue([dataset()]);
  vi.spyOn(lab.api.training, "dataset").mockResolvedValue(dataset());
  vi.spyOn(lab.api.training, "loras").mockResolvedValue([]);
  vi.spyOn(lab.api.training, "runs").mockImplementation(async () => ({ runs: lab.jobs.filter((j) => j.kind === "moss.train") }));
  vi.spyOn(lab.api.training, "checkpoints").mockResolvedValue([250, 500].map((step) => ({ step, sha256: "hash", size: 10, lora: null })));
  vi.spyOn(lab.api, "job").mockImplementation(async (id) => ({ ...lab.jobs.find((j) => j.id === id)!, outputs: [] }));
});
afterEach(async () => {
  if (app) await unmount(app);
  document.body.replaceChildren();
  vi.useRealTimers();
  vi.restoreAllMocks();
});
async function openDataset() {
  app = mount(TrainingPanel, { target: document.body });
  await settle();
  click(named("Study"));
  await settle();
}

describe("optional evaluation settings", () => {
  it("starts disabled, uses individual multiline prompts, bounds Add and saves before queuing by revision", async () => {
    const save = vi.spyOn(lab.api.training, "save").mockImplementation(async (_id, body) => ({ ...dataset(), ...body, revision: 3, images: dataset().images }));
    const train = vi.spyOn(lab.api.training, "train").mockResolvedValue(17);
    vi.spyOn(lab.api, "jobs").mockResolvedValue([]);
    await openDataset();
    click(named("2 · Settings"));
    expect(document.querySelectorAll('[aria-label^="Evaluation prompt"]')).toHaveLength(0);
    expect(document.body.textContent).toMatch(/disabled/i);
    click(button("Add prompt"));
    let prompts = document.querySelectorAll<HTMLTextAreaElement>('[aria-label^="Evaluation prompt"]');
    expect(prompts).toHaveLength(1);
    expect(prompts[0].value).toBe("");
    expect(prompts[0].placeholder).toMatch(/familiar/i);
    input(prompts[0], "private familiar scene\nwith details");
    for (let i = 1; i < 4; i++) {
      click(button("Add prompt"));
      prompts = document.querySelectorAll('[aria-label^="Evaluation prompt"]');
      input(prompts[i], `new scene ${i}`);
    }
    expect(button("Add prompt").disabled).toBe(true);
    expect(prompts[1].placeholder).toMatch(/novel|new/i);
    input(document.querySelector<HTMLInputElement>('[aria-label="Preview inference steps"]')!, "30");
    click(named("3 · Review and queue"));
    expect(button("Queue training").disabled).toBe(true);
    click(button("Save dataset"));
    await settle();
    expect(save.mock.calls[0][1].config).toMatchObject({ preview_steps: 30,
      preview_prompts: ["private familiar scene\nwith details", "new scene 1", "new scene 2", "new scene 3"] });
    click(button("Queue training"));
    await settle();
    expect(train.mock.calls[0].slice(0, 2)).toEqual(["d", 3]);
    click(named("2 · Settings"));
    expect(document.body.textContent).toMatch(/inference cost/i);
    expect(document.body.textContent).toMatch(/CFG 3/);
    expect(document.body.textContent).toMatch(/LoRA strength 1/);
    expect(document.body.textContent).toMatch(/not sent.*LLM/i);
    await vi.waitFor(() => { flushSync(); expect(document.querySelector("fieldset")?.disabled).toBe(false); });
    for (let i = 0; i < 4; i++) click(buttons("Remove prompt")[0]);
    expect(document.querySelectorAll('[aria-label^="Evaluation prompt"]')).toHaveLength(0);
    expect(document.body.textContent).toMatch(/disabled/i);
  });
});

async function openRuns() {
  click(button("Runs"));
  await settle();
}
async function openOverview(index = 0) {
  await openRuns();
  click(runItems()[index]);
}
const checkpointImages = () => [...document.querySelectorAll<HTMLImageElement>(".overview table img")];

describe("run checkpoint comparisons", () => {
  it("loads persistent history on demand and compares ALL actual checkpoints, sorted numerically with aligned baseline", async () => {
    lab.jobs = [job()];
    const baseline = preview(0);
    baseline.images.reverse();
    const previews = vi.spyOn(lab.api.training, "previews").mockResolvedValue([preview(500), baseline, preview(250), preview(999)]);
    vi.mocked(lab.api.training.checkpoints).mockResolvedValue([500, 1000, 250].map((step) => ({ step, sha256: "hash", size: 10, lora: null })));
    app = mount(TrainingPanel, { target: document.body });
    await settle();
    expect(previews).not.toHaveBeenCalled();
    expect(lab.api.training.runs).not.toHaveBeenCalled();
    await openOverview();
    await settle();
    expect(lab.api.job).toHaveBeenCalledWith(7, expect.any(AbortSignal));
    expect(previews).toHaveBeenCalledWith(7, expect.any(AbortSignal));
    expect([...document.querySelectorAll("thead h2")].map((h) => h.textContent)).toEqual(["Baseline · step 0", "Training step 250", "Training step 500", "Training step 1000"]);
    expect(checkpointImages().map((i) => i.getAttribute("src"))).toEqual(["/previews/0-1.png", "/previews/250-1.png", "/previews/500-1.png", "/previews/0-0.png", "/previews/250-0.png", "/previews/500-0.png"]);
    expect(checkpointImages().every((i) => i.getAttribute("loading") === "lazy" && i.closest("button") !== null)).toBe(true);
    expect(document.querySelector('.scroll[tabindex="0"]')).not.toBeNull();
    const text = document.querySelector(".overview")!.textContent;
    for (const value of ["private scene", "Seed 42", "768 × 768", "50 inference steps", "CFG 3", "More training → right", "Saved checkpoint · no matching preview"]) expect(text).toContain(value);
    expect(document.querySelectorAll('[aria-label^="Nickname for step"]')).toHaveLength(3);
  });

  it("compares one saved checkpoint with the baseline for one prompt, by slider, arrow keys and table cells", async () => {
    lab.jobs = [job()];
    const late = preview(1000);
    late.images.reverse();
    late.images[0].seed = 99; // This image cannot pair with the baseline's seed 43.
    const previews = vi.spyOn(lab.api.training, "previews").mockResolvedValue([preview(0), preview(250), late, preview(999)]);
    const savedSteps = [1000, 500, 250].map((step) => ({ step, sha256: "hash", size: 10, lora: null }));
    vi.mocked(lab.api.training.checkpoints).mockResolvedValue(savedSteps);
    app = mount(TrainingPanel, { target: document.body });
    await openOverview(); await settle();
    const comparison = document.querySelector('[aria-label="Baseline comparison"]')!;
    const slider = () => comparison.querySelector<HTMLInputElement>('input[type="range"]')!;
    const links = () => [...comparison.querySelectorAll("a")].map((a) => a.getAttribute("href"));
    expect(slider().value).toBe("2"); // the newest saved checkpoint
    expect(links()).toEqual(["/previews/0-0.png", "/previews/1000-0.png"]);
    click(button("Prompt 3"));
    expect(links()).toEqual(["/previews/1000-1.png"]);
    expect(comparison.textContent).toContain("No matching baseline");
    click(button("Prompt 1"));
    input(slider(), "1");
    expect(links()).toEqual(["/previews/0-0.png"]);
    expect(comparison.textContent).toContain("Saved checkpoint · no matching preview");
    expect(document.querySelectorAll("thead th")).toHaveLength(5); // the prompt column and all four table columns stay
    expect(previews).toHaveBeenCalledTimes(1);
    click(button("Refresh overview")); await settle();
    expect(slider().value).toBe("1");
    flushSync(() => window.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowLeft" })));
    expect(links()).toEqual(["/previews/0-0.png", "/previews/250-0.png"]);
    const nickname = document.querySelector<HTMLInputElement>('[aria-label="Nickname for step 250"]')!;
    flushSync(() => nickname.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true })));
    expect(slider().value).toBe("0"); // the key stays in the field
    click(document.querySelector<HTMLButtonElement>('[aria-label="Compare step 1000, evaluation prompt 3"]')!);
    expect(links()).toEqual(["/previews/1000-1.png"]);
  });

  it("distinguishes baseline pending from saved checkpoints with no published previews, then supports retry", async () => {
    lab.jobs = [job(7, "cancelled")];
    const previews = vi.spyOn(lab.api.training, "previews").mockResolvedValue([]);
    app = mount(TrainingPanel, { target: document.body });
    await openOverview(); await settle();
    expect(document.body.textContent).toContain("Baseline pending");
    expect(document.body.textContent).toContain("Saved checkpoint · no preview published");
    previews.mockRejectedValue(new Error("Preview request failed"));
    click(button("Refresh overview")); await settle();
    expect(document.querySelector('[role="alert"]')?.textContent).toContain("Preview request failed");
    previews.mockResolvedValue([preview(0), preview(250)]);
    click(button("Refresh overview")); await settle();
    expect(checkpointImages()).toHaveLength(4);
  });

  it("discovers and names disabled legacy checkpoints without requesting previews", async () => {
    lab.jobs = [job(7, "done", false)];
    const previews = vi.spyOn(lab.api.training, "previews").mockResolvedValue([]);
    app = mount(TrainingPanel, { target: document.body });
    await openOverview(); await settle();
    expect(document.querySelector(".overview")?.textContent).toMatch(/disabled/i);
    expect(previews).not.toHaveBeenCalled();
    expect(lab.api.training.checkpoints).toHaveBeenCalledWith(7, expect.any(AbortSignal));
    expect(document.querySelectorAll('[aria-label^="Nickname for step"]')).toHaveLength(2);
  });

  it("aborts on a switch to another run and ignores late preview, checkpoint and detail responses", async () => {
    lab.jobs = [job(), job(8)];
    const first = deferred<TrainingPreview[]>();
    const previews = vi.spyOn(lab.api.training, "previews").mockReturnValueOnce(first.promise).mockResolvedValue([]);
    app = mount(TrainingPanel, { target: document.body });
    await openOverview();
    expect(document.querySelector(".overview")?.textContent).toMatch(/Loading/i);
    const signal = previews.mock.calls[0][1]!;
    click(runItems()[1]);
    expect(signal.aborted).toBe(true);
    await settle();
    first.resolve([preview(0), preview(500)]); await settle();
    expect(checkpointImages()).toHaveLength(0);
    expect(document.querySelector(".overview")?.textContent).toMatch(/run 8/);
  });

  it("keeps pending requests and refresh timing across fresh SSE job objects with unchanged ID/state", async () => {
    vi.useFakeTimers();
    lab.jobs = [job(7, "running")];
    const response = deferred<TrainingPreview[]>();
    const previews = vi.spyOn(lab.api.training, "previews").mockReturnValueOnce(response.promise).mockResolvedValue([]);
    app = mount(TrainingPanel, { target: document.body });
    await openOverview();
    const signal = previews.mock.calls[0][1]!;
    await vi.advanceTimersByTimeAsync(10000);
    flushSync(() => { lab.jobs = [{ ...job(7, "running"), progress: { step: 100, total: 1000 } }]; });
    await settle();
    expect(signal.aborted).toBe(false);
    expect(previews).toHaveBeenCalledTimes(1);
    response.resolve([preview(0)]); await settle();
    expect(checkpointImages()).toHaveLength(2);
    await vi.advanceTimersByTimeAsync(5000);
    expect(previews).toHaveBeenCalledTimes(2);
  });

  it.each(["error", "hidden"])("does not bypass the %s refresh pause on unchanged SSE job replacements", async (pause) => {
    vi.useFakeTimers(); lab.jobs = [job(7, "running")];
    const previews = vi.spyOn(lab.api.training, "previews");
    if (pause === "error") previews.mockRejectedValue(new Error("Preview request failed"));
    else previews.mockResolvedValue([preview(0)]);
    app = mount(TrainingPanel, { target: document.body });
    await openOverview(); await settle();
    if (pause === "hidden") vi.spyOn(document, "hidden", "get").mockReturnValue(true);
    flushSync(() => { lab.jobs = [job(7, "running")]; }); await settle();
    await vi.advanceTimersByTimeAsync(30000);
    expect(previews).toHaveBeenCalledTimes(1);
  });

  it("refreshes only open active runs, fetches on completion, and stops when the run closes", async () => {
    vi.useFakeTimers(); lab.jobs = [job(7, "running")];
    const previews = vi.spyOn(lab.api.training, "previews").mockResolvedValue([preview(0)]);
    app = mount(TrainingPanel, { target: document.body });
    await openOverview(); await settle();
    await vi.advanceTimersByTimeAsync(15000); await settle();
    expect(previews).toHaveBeenCalledTimes(2);
    flushSync(() => { lab.jobs = [job(7, "cancelled")]; }); await settle();
    expect(previews).toHaveBeenCalledTimes(3);
    await vi.advanceTimersByTimeAsync(30000);
    expect(previews).toHaveBeenCalledTimes(3);
    click(button("Datasets"));
    await vi.advanceTimersByTimeAsync(30000);
    expect(previews).toHaveBeenCalledTimes(3);
  });

  it("polls detail for older active runs absent from the live jobs window, then stops on completion", async () => {
    vi.useFakeTimers();
    vi.mocked(lab.api.training.runs).mockResolvedValue({ runs: [job(100, "running")] });
    vi.mocked(lab.api.job).mockResolvedValue({ ...job(100, "running"), outputs: [] });
    vi.spyOn(lab.api.training, "previews").mockResolvedValue([preview(0)]);
    app = mount(TrainingPanel, { target: document.body });
    await openOverview(); await settle();
    vi.mocked(lab.api.job).mockResolvedValue({ ...job(100, "done"), outputs: [] });
    await vi.advanceTimersByTimeAsync(15000); await settle();
    const calls = vi.mocked(lab.api.job).mock.calls.length;
    expect(document.querySelector(".overview")?.textContent).toContain("done");
    await vi.advanceTimersByTimeAsync(30000);
    expect(lab.api.job).toHaveBeenCalledTimes(calls);
  });

  it("aborts all overview requests and stops timers when leaving Training or switching to Datasets", async () => {
    vi.useFakeTimers(); lab.jobs = [job(7, "running")];
    const response = deferred<TrainingPreview[]>();
    const previews = vi.spyOn(lab.api.training, "previews").mockReturnValue(response.promise);
    app = mount(App, { target: document.body });
    click(button("Training")); await openOverview();
    const signal = previews.mock.calls[0][1]!;
    click(button("Create"));
    expect(signal.aborted).toBe(true);
    response.resolve([preview(0)]); await settle();
    await vi.advanceTimersByTimeAsync(30000);
    expect(previews).toHaveBeenCalledTimes(1);
    expect(document.querySelector(".overview")).toBeNull();
    previews.mockReturnValue(deferred<TrainingPreview[]>().promise);
    click(button("Training")); await openOverview(); // the run that was open opens again
    const next = previews.mock.calls.at(-1)![1]!;
    click(button("Datasets"));
    expect(next.aborted).toBe(true);
  });
});

describe("focused training navigation", () => {
  it("starts a newly created dataset in Images without the previous upload messages", async () => {
    vi.spyOn(lab.api.training, "create").mockResolvedValue({ ...dataset(), id: "new", name: "New study", images: [] });
    await openDataset();
    const upload = document.querySelector<HTMLInputElement>('input[type="file"]')!;
    Object.defineProperty(upload, "files", { value: [new File([""], "orphan.txt")] });
    flushSync(() => upload.dispatchEvent(new Event("change", { bubbles: true })));
    await settle();
    expect(document.body.textContent).toContain("orphan.txt: no matching image.");
    click(named("3 · Review and queue"));
    click(button("New dataset"));
    input(document.querySelector<HTMLInputElement>('input[placeholder="My training dataset"]')!, "New study");
    click(button("Create dataset")); await settle();
    expect(named("1 · Images").getAttribute("aria-pressed")).toBe("true");
    expect(named("1 · Images").textContent).toContain("No images");
    expect(document.body.textContent).not.toContain("orphan.txt");
  });

  it("opens the exact queued run even when it is outside the loaded history and shared Queue", async () => {
    const queued = job(17, "queued");
    vi.spyOn(lab.api.training, "train").mockResolvedValue(queued.id);
    vi.spyOn(lab.api, "jobs").mockResolvedValue([job(18, "queued")]);
    vi.mocked(lab.api.training.runs).mockResolvedValue({ runs: [job(18, "queued")], next_before: 18 });
    vi.mocked(lab.api.job).mockResolvedValue({ ...queued, outputs: [] });
    vi.spyOn(lab.api.training, "previews").mockResolvedValue([]);
    await openDataset();
    click(named("3 · Review and queue")); click(button("Queue training")); await settle();
    expect(lab.jobs.map((j) => j.id)).toEqual([18]);
    expect(button("Datasets").getAttribute("aria-pressed")).toBe("true");
    expect(lab.api.training.runs).not.toHaveBeenCalled();
    click(button("Open run")); await settle();
    expect(document.querySelector('[aria-label="Run overview for run 17"]')).not.toBeNull();
    expect(button("Load older runs")).toBeDefined(); // the history stays next to the open run
  });

  it("updates the visible history after Resume and offers to open the new run", async () => {
    const failed = job(7, "failed");
    const resumed = job(12, "queued");
    lab.jobs = [failed];
    vi.spyOn(window, "confirm").mockReturnValue(true);
    const resume = vi.spyOn(lab.api.training, "resume").mockResolvedValue(resumed.id);
    vi.spyOn(lab.api, "jobs").mockResolvedValue([resumed, failed]);
    vi.mocked(lab.api.training.runs).mockResolvedValueOnce({ runs: [failed] }).mockResolvedValue({ runs: [resumed, failed] });
    vi.spyOn(lab.api.training, "previews").mockResolvedValue([]);
    app = mount(TrainingPanel, { target: document.body });
    await openRuns();
    click(button("Resume from checkpoint")); await settle();
    expect(resume).toHaveBeenCalledWith(failed.id, expect.any(AbortSignal), undefined);
    expect(lab.jobs.map((j) => j.id)).toEqual([12, 7]);
    expect(document.querySelector('[aria-label="Training run history"]')?.textContent).toContain("run 12");
    click(button("Open run")); await settle();
    expect(document.querySelector('[aria-label="Run overview for run 12"]')).not.toBeNull();
  });

  it("continues a finished run to the chosen number of steps", async () => {
    const done = job(7, "done");
    lab.jobs = [done];
    vi.spyOn(window, "confirm").mockReturnValue(true);
    const resume = vi.spyOn(lab.api.training, "resume").mockResolvedValue(12);
    vi.spyOn(lab.api, "jobs").mockResolvedValue([done]);
    vi.mocked(lab.api.training.runs).mockResolvedValue({ runs: [done] });
    vi.spyOn(lab.api.training, "previews").mockResolvedValue([]);
    app = mount(TrainingPanel, { target: document.body });
    await openOverview();
    await settle();
    expect(buttons("Resume from checkpoint")).toHaveLength(0);
    const steps = document.querySelector<HTMLInputElement>('input[aria-label="Continue to steps"]')!;
    expect(steps.valueAsNumber).toBe(2 * Number(done.params.steps));
    input(steps, "1500");
    click(button("Continue training")); await settle();
    expect(resume).toHaveBeenCalledWith(done.id, expect.any(AbortSignal), 1500);
  });

  it("keeps a single unsaved dataset draft and Save action across all internal views", async () => {
    vi.mocked(lab.api.training.runs).mockResolvedValue({ runs: [], next_before: undefined });
    await openDataset();
    const caption = [...document.querySelectorAll("textarea")].find((e) => e.value === "old")!;
    input(caption, "keep my unsaved caption");
    for (const open of [() => named("2 · Settings"), () => named("3 · Review and queue"), () => button("Runs"), () => button("LoRAs"), () => button("Datasets"), () => named("1 · Images")]) {
      click(open());
      await settle();
      expect(button("Save dataset").disabled).toBe(false);
      expect(document.body.textContent).toContain("Unsaved changes");
    }
    expect([...document.querySelectorAll("textarea")].some((e) => e.value === "keep my unsaved caption")).toBe(true);
    expect(lab.api.training.dataset).toHaveBeenCalledTimes(1);
  });
});

describe("persistent training history", () => {
  it("paginates past the live queue window, keeps the loaded pages next to an open run, and ignores responses after navigation", async () => {
    lab.jobs = [];
    const pending = deferred<{ runs: Job[]; next_before?: number }>();
    vi.mocked(lab.api.training.runs).mockResolvedValueOnce({ runs: [job(40)], next_before: 40 })
      .mockResolvedValueOnce({ runs: [job(39)], next_before: 39 }).mockReturnValueOnce(pending.promise);
    vi.mocked(lab.api.job).mockResolvedValue({ ...job(39), outputs: [] });
    vi.spyOn(lab.api.training, "previews").mockResolvedValue([]);
    app = mount(TrainingPanel, { target: document.body });
    await openRuns();
    click(button("Load older runs")); await settle();
    expect(lab.api.training.runs).toHaveBeenNthCalledWith(2, 40, expect.any(AbortSignal));
    expect(runItems()).toHaveLength(2);
    click(runItems()[1]); await settle();
    expect(document.querySelector(".overview")?.textContent).toContain("run 39");
    expect(runItems()).toHaveLength(2);
    click(button("Load older runs"));
    const signal = vi.mocked(lab.api.training.runs).mock.calls[2][1]!;
    click(button("Datasets"));
    expect(signal.aborted).toBe(true);
    pending.resolve({ runs: [job(38)] }); await settle();
    expect(document.querySelector('[aria-label="Training run history"]')).toBeNull();
  });
});

const trained = (step = 250, nickname = "Early study"): TrainedLora => ({ id: "opaque-same-id", job_id: 7, name: "Study",
  base: "sft", trigger: "subject", step, nickname, config, dataset: "d", size: 10, sha256: "hash", created: 3, url: "/lora" });

describe("checkpoint naming", () => {
  it("promotes intermediate checkpoints and renames in place without changing original config or source provenance", async () => {
    lab.jobs = [job()];
    vi.spyOn(lab.api.training, "previews").mockResolvedValue([]);
    const name = vi.spyOn(lab.api.training, "nameCheckpoint").mockResolvedValueOnce(trained()).mockResolvedValueOnce(trained(250, "Renamed"));
    const onuse = vi.fn();
    app = mount(TrainingPanel, { target: document.body, props: { onuse } });
    await openOverview(); await settle();
    const nickname = () => document.querySelector<HTMLInputElement>('[aria-label="Nickname for step 250"]')!;
    expect(buttons("Save checkpoint")[0].disabled).toBe(true);
    input(nickname(), "bad\nname"); // text input sanitizes newlines; pure validation tests cover raw multiline payloads
    input(nickname(), "Early study");
    click(buttons("Save checkpoint")[0]); await settle();
    expect(name).toHaveBeenCalledWith(7, 250, "Early study", expect.any(AbortSignal));
    expect(lab.trainedLoras).toHaveLength(1);
    input(nickname(), "Renamed"); click(buttons("Save checkpoint")[0]); await settle();
    expect(lab.trainedLoras).toHaveLength(1);
    expect(lab.trainedLoras[0]).toMatchObject({ id: "opaque-same-id", name: "Study", step: 250, nickname: "Renamed", config });
    click(button("Use in Create"));
    expect(onuse).toHaveBeenCalledWith(expect.objectContaining({ id: "opaque-same-id", step: 250, nickname: "Renamed" }));
    click(button("LoRAs"));
    expect(document.body.textContent).toContain("Renamed · step 250");
    expect(document.body.textContent).toContain("Source: Study");
  });

  it("blocks handoff for an edited, saving or failed nickname and uses the saved response after retry", async () => {
    vi.mocked(lab.api.training.loras).mockResolvedValue([trained()]);
    const response = deferred<TrainedLora>();
    vi.spyOn(lab.api.training, "nameCheckpoint")
      .mockRejectedValueOnce(new Error("Could not save nickname")).mockReturnValueOnce(response.promise);
    const onuse = vi.fn();
    app = mount(TrainingPanel, { target: document.body, props: { onuse } });
    await settle(); click(button("LoRAs"));
    const use = button("Use in Create");
    expect(use.disabled).toBe(false);
    const nickname = document.querySelector<HTMLInputElement>('[aria-label="Nickname for step 250"]')!;
    input(nickname, "  Later study  ");
    expect(use.disabled).toBe(true);
    expect(document.body.textContent).toContain("Save the nickname before using this checkpoint in Create.");
    click(button("Save checkpoint")); await settle();
    expect(document.querySelector('[role="alert"]')?.textContent).toContain("Could not save nickname");
    expect(use.disabled).toBe(true);
    click(button("Save checkpoint"));
    expect(button("Saving…").disabled).toBe(true);
    expect(use.disabled).toBe(true);
    click(use);
    expect(onuse).not.toHaveBeenCalled();
    response.resolve(trained(250, "Later study")); await settle();
    expect(nickname.value).toBe("Later study");
    expect(use.disabled).toBe(false);
    click(use);
    expect(onuse).toHaveBeenCalledExactlyOnceWith(trained(250, "Later study"));
  });

  it("keeps an unsubmitted nickname across polling and aborts promotion when the overview closes", async () => {
    vi.useFakeTimers(); lab.jobs = [job(7, "running")];
    vi.spyOn(lab.api.training, "previews").mockResolvedValue([]);
    const response = deferred<TrainedLora>();
    const name = vi.spyOn(lab.api.training, "nameCheckpoint").mockReturnValue(response.promise);
    app = mount(TrainingPanel, { target: document.body });
    await openOverview(); await settle();
    const nickname = document.querySelector<HTMLInputElement>('[aria-label="Nickname for step 250"]')!;
    input(nickname, "not lost");
    await vi.advanceTimersByTimeAsync(15000); await settle();
    expect(nickname.value).toBe("not lost");
    click(buttons("Save checkpoint")[0]);
    const signal = name.mock.calls[0][3]!;
    click(button("Datasets"));
    expect(signal.aborted).toBe(true);
    response.resolve(trained()); await settle();
    expect(lab.trainedLoras).toHaveLength(0);
  });
});

it("does not let an older in-flight checkpoint poll erase a newly named checkpoint", async () => {
  vi.useFakeTimers(); lab.jobs = [job(7, "running")];
  vi.spyOn(lab.api.training, "previews").mockResolvedValue([]);
  vi.spyOn(lab.api.training, "nameCheckpoint").mockResolvedValue(trained());
  app = mount(TrainingPanel, { target: document.body });
  await openOverview(); await settle();
  const old = deferred<Awaited<ReturnType<typeof lab.api.training.checkpoints>>>();
  vi.mocked(lab.api.training.checkpoints).mockReturnValueOnce(old.promise);
  await vi.advanceTimersByTimeAsync(15000);
  input(document.querySelector<HTMLInputElement>('[aria-label="Nickname for step 250"]')!, "Early study");
  click(buttons("Save checkpoint")[0]); await settle();
  expect(button("Use in Create")).toBeDefined();
  old.resolve([{ step: 250, sha256: "hash", size: 10, lora: null }]); await settle();
  expect(button("Use in Create")).toBeDefined();
});

it("does not let a pre-promotion catalog refresh erase a newly registered adapter", async () => {
  lab.jobs = [job()];
  const old = deferred<TrainedLora[]>();
  vi.mocked(lab.api.training.loras).mockReturnValue(old.promise);
  vi.spyOn(lab.api.training, "previews").mockResolvedValue([]);
  vi.spyOn(lab.api.training, "nameCheckpoint").mockResolvedValue(trained());
  app = mount(TrainingPanel, { target: document.body });
  await openOverview(); await settle();
  input(document.querySelector<HTMLInputElement>('[aria-label="Nickname for step 250"]')!, "Early study");
  click(buttons("Save checkpoint")[0]); await settle();
  expect(lab.trainedLoras.map((l) => l.id)).toEqual(["opaque-same-id"]);
  old.resolve([]); await settle();
  expect(lab.trainedLoras.map((l) => l.id)).toEqual(["opaque-same-id"]);
});

it("offers optional cached-caption and evaluation guidance without changing the draft or defaults", async () => {
  await openDataset();
  const tips = [...document.querySelectorAll("details")].find((d) => d.querySelector("summary")?.textContent === "Caption tips (optional)")!;
  expect(tips).toBeDefined();
  expect(tips.open).toBe(false);
  expect(tips.textContent).toMatch(/one reviewed caption per image/i);
  expect(tips.textContent).toMatch(/text.encoder.*cached/i);
  click(named("2 · Settings"));
  const ideas = [...document.querySelectorAll("details")].find((d) => d.querySelector("summary")?.textContent === "Evaluation ideas (optional)")!;
  expect(ideas).toBeDefined();
  expect(ideas.open).toBe(false);
  for (const idea of [/familiar/i, /unseen subject/i, /generalization/i, /unwanted text/i, /speech bubbles/i, /exact quoted text/i]) expect(ideas.textContent).toMatch(idea);
  expect(button("Save dataset").disabled).toBe(true);
  for (let i = 0; i < 4; i++) click(button("Add prompt"));
  const hints = [...document.querySelectorAll<HTMLTextAreaElement>('[aria-label^="Evaluation prompt"]')].map((p) => p.placeholder);
  expect(hints[0]).toMatch(/familiar/i);
  expect(hints[1]).toMatch(/unseen subject/i);
  expect(hints[2]).toMatch(/text.*speech bubbles/i);
  expect(hints[3]).toMatch(/"Hello"/);
});

it("offers RAW-only Krea training and uses the selected family's discovered kind without changing MOSS defaults", async () => {
  lab.kinds = [...lab.kinds, { ...lab.kinds[0], id: "krea.train", worker: "krea-train", title: "Krea train", available: false, reason: "Krea offline" }];
  vi.spyOn(lab.api.training, "save").mockImplementation(async (_id, body) => ({ ...dataset(), ...body, revision: 3, images: dataset().images }));
  const train = vi.spyOn(lab.api.training, "train").mockResolvedValue(19);
  vi.spyOn(lab.api, "jobs").mockResolvedValue([]);
  await openDataset(); click(named("2 · Settings"));
  const bases = [...document.querySelectorAll("select")].find((s) => [...s.options].some((o) => o.textContent === "MOSS SFT"))!;
  expect([...bases.options].map((o) => o.textContent)).toEqual(["MOSS SFT", "MOSS Base", "Krea2 RAW", "Qwen-Image 2.1", "Z-Image Turbo", "FLUX.3 Klein"]);
  input(bases, "krea2", "change");
  expect(document.body.textContent).toContain("0 or blank = 52");
  expect(document.body.textContent).toContain("CFG 4.5");
  expect(document.body.textContent).toMatch(/RAW previews can differ from Turbo renders/);
  expect(document.body.textContent).toMatch(/more expensive.*few-step Turbo/i);
  expect(document.querySelector<HTMLInputElement>('[aria-label="Preview inference steps"]')!.value).toBe("0");
  click(button("Save dataset")); await settle(); click(named("3 · Review and queue"));
  expect(document.body.textContent).toContain("Krea2 RAW");
  expect(document.body.textContent).toContain("Krea offline");
  expect(button("Queue training").disabled).toBe(true);
  flushSync(() => { lab.kinds = lab.kinds.map((k) => k.id === "krea.train" ? { ...k, available: true, reason: null } : k); });
  click(button("Queue training")); await settle();
  expect(train).toHaveBeenCalledWith("d", 3, expect.any(AbortSignal));
  await vi.waitFor(() => { flushSync(); expect(button("Queue training").disabled).toBe(false); });
  expect(vi.mocked(lab.api.training.save).mock.calls[0][1].config).toEqual({ ...config, base: "krea2" });
  click(named("2 · Settings"));
  const again = [...document.querySelectorAll("select")].find((s) => [...s.options].some((o) => o.textContent === "MOSS SFT"))!;
  input(again, "sft", "change");
  expect(document.body.textContent).toContain("0 or blank = 50");
  expect(document.body.textContent).toContain("CFG 3");
});

it("opens Krea history/overview using actual RAW preview settings and refreshes the catalog on completion", async () => {
  const kreaJob: Job = { ...job(20, "running"), kind: "krea.train", worker: "krea-train", params: { ...job().params, base: "krea2", name: "Krea study" } };
  lab.jobs = [kreaJob];
  vi.mocked(lab.api.training.runs).mockResolvedValue({ runs: [kreaJob] });
  vi.spyOn(lab.api.training, "previews").mockResolvedValue([0, 250].map((step) => ({ ...preview(step), inference_steps: 52, guidance_scale: 4.5 })));
  const load = vi.spyOn(lab, "loadTrainedLoras");
  app = mount(TrainingPanel, { target: document.body });
  await openOverview(); await settle();
  expect(document.querySelector(".overview")?.textContent).toContain("Krea study");
  expect(document.querySelector(".overview")?.textContent).toContain("Krea2 · trained on RAW");
  expect(document.querySelector(".overview")?.textContent).toContain("52 inference steps · CFG 4.5");
  const before = load.mock.calls.length;
  flushSync(() => { lab.jobs = [{ ...kreaJob, state: "done" }]; }); await settle();
  expect(load.mock.calls.length).toBeGreaterThan(before);
});

it("shows a proposed caption in the editor of its image and takes it into the draft on Use", async () => {
  lab.settings = { base_url: "http://llm.local", model: "vision", has_api_key: false };
  vi.spyOn(lab.api.training, "suggest").mockResolvedValue({ revision: 2, images: [{ id: "a", caption: "new caption", tags: [] }], model: "vision", rules_sha256: "rules" });
  vi.spyOn(lab.api.training, "configure").mockResolvedValue({ revision: 2, config: { ...config, steps: 500 }, notes: "Short run", model: "vision", rules_sha256: "rules" });
  await openDataset();
  click(button("Caption suggestions"));
  click(document.querySelector<HTMLInputElement>('[aria-label="Send a.png for caption suggestions"]')!);
  click(button("Propose captions and settings")); await settle();
  const captions = () => [...document.querySelectorAll("textarea")].map((t) => t.value);
  expect(captions()).toEqual(expect.arrayContaining(["old", "new caption"])); // the current caption stays next to the proposal
  expect(document.body.textContent).toContain("Proposal waits for Apply or Discard");
  expect(document.body.textContent).toContain("1 caption waits");
  click(button("Use"));
  expect(captions()).toContain("new caption");
  expect(captions()).not.toContain("old");
  expect(document.body.textContent).toContain("The proposed settings wait in Settings.");
  expect(button("Save dataset").disabled).toBe(true); // the settings proposal still waits
  click(button("Apply all to draft"));
  expect(button("Save dataset").disabled).toBe(false);
  expect(named("2 · Settings").textContent).toContain("500 steps");
});

it("saves both captions and the selected mode across preset changes", async () => {
  const save = vi.spyOn(lab.api.training, "save").mockResolvedValue(dataset());
  await openDataset();
  input(document.querySelector<HTMLTextAreaElement>('[aria-label="Detailed caption"]')!, "subject at dusk");
  input(document.querySelector<HTMLSelectElement>('[aria-label="Training captions"]')!, "mixed", "change");
  click(named("2 · Settings"));
  click(button("Apply preset"));
  click(named("3 · Review and queue"));
  expect(document.body.textContent).toContain("Mixed · 1 short · 0 detailed");
  click(button("Save dataset"));
  await settle();
  expect(save.mock.calls[0][1]).toMatchObject({ caption_mode: "mixed", images: [{ caption: "old", detailed_caption: "subject at dusk" }] });
});

it("offers only SAM 3 mask outputs with the selected image dimensions", async () => {
  const item = { id: 10, origin: "job" as const, media: "image" as const, job_id: 1, kind: "sam3.image", mime: "image/png",
    size: 10, width: 768, height: 768, favorite: false, created: 1, output: 0, url: "/mask", thumb: null };
  const items = vi.spyOn(lab.api, "items").mockResolvedValue({ next: null, items: [item, { ...item, id: 11, output: 1 }, { ...item, id: 12, width: 32 }] });
  await openDataset();
  click(button("Choose SAM 3 mask"));
  await settle();
  expect(items).toHaveBeenCalledWith({ kind: "sam3.image", media: "image" }, undefined);
  expect([...document.querySelectorAll('img[alt^="Mask #"]')].map(i => i.getAttribute("alt"))).toEqual(["Mask #10"]);
});
it("reviews local captions without a remote model or a settings request", async () => {
  lab.settings = { base_url: "", model: "", has_api_key: false, local_captions: true };
  const suggest = vi.spyOn(lab.api.training, "suggest").mockResolvedValue({ revision: 2, images: [{ id: "a", caption: "a cup", tags: [] }], model: "qwen3-vl", rules_sha256: "rules" });
  const configure = vi.spyOn(lab.api.training, "configure");
  await openDataset();
  click(button("Caption suggestions"));
  expect(button("Suggest with local Qwen VL").disabled).toBe(true);
  click(button("Select all"));
  click(button("Suggest with local Qwen VL")); await settle();
  expect(suggest.mock.calls[0][1]).toMatchObject({ provider: "local", image_ids: ["a"] });
  expect(configure).not.toHaveBeenCalled();
  click(button("Use"));
  expect(button("Save dataset").disabled).toBe(false);
});
