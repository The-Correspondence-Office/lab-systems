// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { flushSync, mount, unmount } from "svelte";
import CreatePanel from "./CreatePanel.svelte";
import { lab } from "../lib/lab.svelte";
import type { Item, Kind } from "../lib/types";

const edit: Kind = { id: "qwen.edit", title: "Qwen · edit", worker: "qwen", form: "qwen", available: true, reason: null,
  params: { properties: { prompt: { type: "string", default: "" } } }, output: "image", max_runtime_s: 1800,
  inputs: [{ field: "images", min: 1, max: 10, media: ["image"], roles: ["edit_target", "annotated_target", "mask", "reference"],
    draw: { modes: ["mask", "annotation"], source: "annotation_source" } }, { field: "annotation_source", min: 0, max: 1, media: ["image"] }] };
const image = (id: number): Item => ({ id, job_id: null, origin: "upload", media: "image", mime: "image/png", size: 10,
  favorite: false, created: 0, output: 0, url: `/full/${id}.png`, thumb: `/thumb/${id}.png` });
const target = { item: 1, role: "edit_target" };
const mask = { item: 2, role: "mask" };
const reference = { item: 3, role: "reference" };
const button = (text: string) => [...document.querySelectorAll("button")].find((b) => b.textContent.trim() === text)!;
const click = (text: string) => flushSync(() => button(text).click());
const settle = async () => { for (let i = 0; i < 8; i++) { await Promise.resolve(); flushSync(); } };
let panel: ReturnType<typeof mount>;
const drawImage = vi.fn();
const encoded = vi.fn();
const stroke = vi.fn();

beforeEach(async () => {
  localStorage.clear(); lab.jobs = []; lab.items = [image(1), image(2), image(3)]; lab.toasts = [];
  lab.kinds = [edit]; lab.trainedLoras = []; lab.draft = { kind: edit.id, params: {}, inputs: { images: [target, mask, reference] } };
  vi.spyOn(lab, "queue").mockResolvedValue(undefined);
  vi.spyOn(lab, "upload").mockResolvedValue([image(4)]);
  Object.defineProperty(HTMLDialogElement.prototype, "showModal", { configurable: true, value(this: HTMLDialogElement) { this.open = true; } });
  Object.defineProperty(HTMLDialogElement.prototype, "close", { configurable: true, value(this: HTMLDialogElement) { this.open = false; this.dispatchEvent(new Event("close")); } });
  drawImage.mockClear(); encoded.mockClear(); stroke.mockClear();
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({ drawImage, clearRect: vi.fn(), fillRect: vi.fn(),
    getImageData: () => ({ data: new Uint8ClampedArray([255, 255, 255, 255]) }), putImageData: vi.fn(),
    beginPath: vi.fn(), moveTo: vi.fn(), lineTo: vi.fn(), stroke(this: CanvasRenderingContext2D) { stroke(this.globalCompositeOperation); } } as unknown as CanvasRenderingContext2D);
  vi.spyOn(HTMLCanvasElement.prototype, "toBlob").mockImplementation(function (this: HTMLCanvasElement, cb, type) {
    encoded(this.width, this.height, type); cb(new Blob([], { type }));
  });
  panel = mount(CreatePanel, { target: document.body }); await settle();
});
afterEach(async () => {
  await unmount(panel); document.body.replaceChildren(); vi.restoreAllMocks();
  Reflect.deleteProperty(HTMLDialogElement.prototype, "showModal"); Reflect.deleteProperty(HTMLDialogElement.prototype, "close");
});

function loadImages() {
  for (const img of document.querySelectorAll("dialog img")) {
    Object.defineProperties(img, { naturalWidth: { value: 1600 }, naturalHeight: { value: 900 } });
    flushSync(() => img.dispatchEvent(new Event("load")));
  }
}

it("reopens the role-marked mask and replaces it with a full-size PNG without queuing", async () => {
  click("Edit mask"); loadImages();
  expect([...document.querySelectorAll("dialog img")].map((img) => img.getAttribute("src"))).toEqual(["/full/1.png", "/full/2.png"]);
  expect(drawImage.mock.calls.some(([input]) => input instanceof HTMLImageElement && input.getAttribute("src") === "/full/2.png")).toBe(true);
  click("Save mask"); await settle();
  expect(encoded).toHaveBeenCalledWith(1600, 900, "image/png");
  expect(vi.mocked(lab.upload).mock.calls[0][0][0]).toMatchObject({ name: "mask.png", type: "image/png" });
  expect(lab.queue).not.toHaveBeenCalled();
  click("Edit mask");
  expect(document.querySelector('dialog img[src="/full/4.png"]')).not.toBeNull();
  click("Cancel"); await settle();
  expect(document.querySelector("dialog")).toBeNull();
  click("Queue"); await settle();
  expect(lab.queue).toHaveBeenCalledWith(expect.objectContaining({ inputs: { images: [target, { item: 4, role: "mask" }, reference] } }));
});

it("opens annotation on the clean target without loading an attached mask", () => {
  click("Draw annotation"); loadImages();
  expect([...document.querySelectorAll("dialog img")].map((img) => img.getAttribute("src"))).toEqual(["/full/1.png"]);
  expect(lab.upload).not.toHaveBeenCalled();
  expect(lab.queue).not.toHaveBeenCalled();
});

function tapCanvas() {
  const canvas = document.querySelector("dialog canvas")!;
  Object.defineProperty(canvas, "setPointerCapture", { value: vi.fn(), configurable: true });
  canvas.getBoundingClientRect = () => new DOMRect(0, 0, 160, 90);
  const pointer = { pointerId: 1, isPrimary: true, clientX: 80, clientY: 45, bubbles: true };
  flushSync(() => canvas.dispatchEvent(new PointerEvent("pointerdown", pointer)));
  flushSync(() => canvas.dispatchEvent(new PointerEvent("pointerup", pointer)));
}

it("starts blank with an ordinary reference, and can undo an erase without losing the painted stroke", async () => {
  flushSync(() => { lab.draft = { kind: edit.id, params: {}, inputs: { images: [target, reference] } }; });
  await settle();
  click("Create mask"); loadImages();
  expect(button("Save mask").disabled).toBe(true);
  expect(document.querySelectorAll("dialog img")).toHaveLength(1);
  tapCanvas();
  expect(button("Save mask").disabled).toBe(false);
  click("Erase");
  expect(button("Erase").getAttribute("aria-pressed")).toBe("true");
  tapCanvas();
  expect(stroke).toHaveBeenLastCalledWith("destination-out");
  stroke.mockClear();
  click("Undo");
  expect(stroke.mock.calls).toEqual([["source-over"]]);
  click("Undo");
  expect(button("Save mask").disabled).toBe(true);
});

it("does not attach a pending mask save to a replacement draft with the same images", async () => {
  let finish!: (items: Item[]) => void;
  vi.mocked(lab.upload).mockReturnValueOnce(new Promise((resolve) => { finish = resolve; }));
  click("Edit mask"); loadImages(); click("Save mask"); await settle();
  flushSync(() => { lab.draft = { kind: edit.id, params: { prompt: "New prompt" }, inputs: { images: [target, mask, reference] } }; });
  finish([image(4)]); await settle();
  click("Queue"); await settle();
  expect(lab.queue).toHaveBeenCalledWith(expect.objectContaining({ inputs: { images: [target, mask, reference] } }));
});

it("does not add a mask if a pending reference upload fills the last slot", async () => {
  const refs = Array.from({ length: 8 }, (_, i) => ({ item: i + 10, role: "reference" }));
  lab.items = [...lab.items, ...refs.map((ref) => image(ref.item))];
  flushSync(() => { lab.draft = { kind: edit.id, params: {}, inputs: { images: [target, ...refs] } }; });
  let finish!: (items: Item[]) => void;
  let finishMask!: (items: Item[]) => void;
  vi.mocked(lab.upload)
    .mockReturnValueOnce(new Promise((resolve) => { finish = resolve; }))
    .mockReturnValueOnce(new Promise((resolve) => { finishMask = resolve; }));
  const upload = document.querySelector<HTMLInputElement>('input[aria-label="Upload images"]')!;
  flushSync(() => upload.dispatchEvent(new Event("change", { bubbles: true })));
  click("Create mask"); loadImages(); tapCanvas();
  click("Save mask"); await settle();
  finish([image(5)]); await settle();
  finishMask([image(4)]); await settle();
  if (document.querySelector("dialog")) click("Cancel");
  click("Queue"); await settle();
  expect(lab.queue).toHaveBeenCalledWith(expect.objectContaining({ inputs: { images: [target, ...refs, { item: 5 }] } }));
});

it("requires a new target after removal and keeps the reference behind it", async () => {
  flushSync(() => document.querySelector<HTMLButtonElement>('button[title="Remove"]')!.click());
  click("Queue"); await settle();
  expect(lab.queue).not.toHaveBeenCalled();
  expect(button("Create mask")).toBeUndefined();
  flushSync(() => { lab.draft = { kind: edit.id, inputs: { images: [{ job: 7 }] } }; });
  click("Queue"); await settle();
  expect(lab.queue).toHaveBeenCalledWith(expect.objectContaining({ inputs: { images: [{ job: 7 }, reference] } }));
});

it("can undo removal of a masked target", async () => {
  flushSync(() => document.querySelector<HTMLButtonElement>('button[title="Remove"]')!.click());
  click("Undo removal"); click("Queue"); await settle();
  expect(lab.queue).toHaveBeenCalledWith(expect.objectContaining({ inputs: { images: [target, mask, reference] } }));
});
