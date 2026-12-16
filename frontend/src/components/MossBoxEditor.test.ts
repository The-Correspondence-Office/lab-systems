// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { flushSync, mount, unmount } from "svelte";
import CreatePanel from "./CreatePanel.svelte";
import { lab } from "../lib/lab.svelte";
import { kreaKind } from "../test/krea";

const caption = "  A fox outside a café  ";
const kind = { ...kreaKind(), id: "moss.t2i", title: "MOSS", inputs: [], params: {
  "x-sizes": [{ label: "Wide", width: 1280, height: 768 }],
  properties: { prompt: { type: "string", default: "" }, width: { type: "integer", default: 1280 }, height: { type: "integer", default: 768 } },
} };
let app: ReturnType<typeof mount>;
const prompt = () => document.querySelector<HTMLTextAreaElement>(".create textarea")!;
const dialog = () => document.querySelector<HTMLDialogElement>("dialog")!;
const button = (name: string) => [...document.querySelectorAll("button")].find((b) => b.textContent.trim() === name)!;
const click = (name: string) => flushSync(() => button(name).click());
const field = <T extends HTMLInputElement | HTMLTextAreaElement | HTMLSelectElement>(name: string) =>
  [...dialog().querySelectorAll("label")].find((label) => label.querySelector("span")?.textContent === name)!.querySelector<T>("input, textarea, select")!;
function set(el: HTMLInputElement | HTMLTextAreaElement | HTMLSelectElement, value: string) {
  flushSync(() => { el.value = value; el.dispatchEvent(new Event(el instanceof HTMLSelectElement ? "change" : "input", { bubbles: true })); });
}
function open(value: string) {
  set(prompt(), value);
  click("Edit layout");
  expect(dialog().open).toBe(true);
}
beforeEach(() => {
  Object.defineProperties(HTMLDialogElement.prototype, {
    showModal: { configurable: true, value(this: HTMLDialogElement) { this.open = true; } },
    close: { configurable: true, value(this: HTMLDialogElement) {
      this.open = false; this.dispatchEvent(new Event("close"));
    } },
  });
  localStorage.clear(); lab.kinds = [kind, kreaKind()]; lab.draft = null; lab.loraHandoff = null;
  vi.spyOn(lab, "queue").mockResolvedValue(undefined);
  vi.spyOn(lab.api.training, "loras").mockResolvedValue([]);
  app = mount(CreatePanel, { target: document.body }); flushSync();
});
afterEach(async () => {
  await unmount(app); vi.restoreAllMocks();
  Reflect.deleteProperty(HTMLDialogElement.prototype, "showModal");
  Reflect.deleteProperty(HTMLDialogElement.prototype, "close");
});

it("draws on the current canvas, moves and resizes a box, and exports exact text and keyboard edits without queuing", () => {
  open(caption);
  expect(field("Scene caption").value).toBe(caption);
  expect(dialog().textContent).toContain("1280 × 768");
  const canvas = dialog().querySelector<HTMLElement>(".stage")!;
  vi.spyOn(canvas, "getBoundingClientRect").mockReturnValue(new DOMRect(10, 20, 640, 384));
  canvas.setPointerCapture = vi.fn();
  function pointer(target: Element, type: string, x: number, y: number) {
    flushSync(() => target.dispatchEvent(new PointerEvent(type, { bubbles: true, pointerId: 1, isPrimary: true, clientX: x, clientY: y })));
  }
  pointer(canvas, "pointerdown", 210, 120);
  pointer(canvas, "pointermove", 60, 70);
  pointer(canvas, "pointerup", 60, 70);
  expect(field("Left").value).toBe("100");
  const box = canvas.querySelector(".box")!;
  pointer(box, "pointerdown", 70, 80);
  pointer(canvas, "pointerup", 90, 100);
  pointer(canvas.querySelector(".resize")!, "pointerdown", 229, 139);
  pointer(canvas, "pointerup", 234, 149);
  expect(field("Bottom").value).toBe("260");
  set(field("Right"), "450.6");
  set(field("Type"), "text");
  set(field("Box caption"), "Neon sign");
  set(field("Exact text"), "CAFÉ\nOPEN");
  field("Exact text").dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", ctrlKey: true, bubbles: true, cancelable: true }));
  expect(lab.queue).not.toHaveBeenCalled();
  click("Apply to prompt");
  expect(dialog()).toBeNull();
  expect(JSON.parse(prompt().value)).toEqual({ bbox_coord_space: "abs_centralized", bbox_format: "yxyx",
    summary: { caption }, items: [{ label: "text", caption: "Neon sign", text: "CAFÉ\nOPEN", bbox: [-244, -500, -124, -189] }] });
  expect(lab.queue).not.toHaveBeenCalled();
  click("Undo");
  expect(prompt().value).toBe(caption);
});

it("imports centered layouts, keeps metadata, and supports adding and removing boxes without a pointer", () => {
  const summary = { caption: "Poster", palette: ["teal"], canvas: "collage" };
  const first = { label: "object", caption: "Cup", tags: ["ceramic"], bbox: [-384, -640, 0, 0] };
  open(JSON.stringify({ bbox_coord_space: "abs_centralized", bbox_format: "yxyx", summary, items: [first] }));
  expect(field("Bottom").value).toBe("384");
  click("Add box");
  click("Remove box");
  click("Add box");
  set(field("Type"), "character");
  set(field("Box caption"), "Fox");
  click("Apply to prompt");
  const result = JSON.parse(prompt().value);
  expect(result.summary).toEqual(summary);
  expect(result.items[0]).toEqual(first);
  expect(result.items[1]).toMatchObject({ label: "character", caption: "Fox" });
  click("Edit layout");
  set(field("Scene caption"), "Not saved");
  click("Cancel");
  expect(JSON.parse(prompt().value)).toEqual(result);
});

it.each([
  ['{"summary":', /valid JSON/],
  ['{"caption":"first","caption":"second"}', /duplicate JSON key/],
  [JSON.stringify({ bbox_coord_space: "abs_centralized", bbox_format: "yxyx",
    summary: { caption: "Cup" }, items: [{ label: "object", caption: "Cup", bbox: [-385, -640, 0, 0] }] }), /inside the 1280 × 768 canvas/],
  [JSON.stringify({ bbox_coord_space: "abs", bbox_format: "xyxy", width: 1024, height: 768,
    summary: { caption: "Cup" }, items: [{ label: "object", caption: "Cup", bbox: [1, 1, 20, 20] }] }), /does not match/],
])("blocks import of a malformed or mismatched prompt and leaves it untouched", (raw, message) => {
  open(raw);
  expect(dialog().querySelector("[role=alert]")?.textContent).toMatch(message);
  expect(button("Apply to prompt")).toBeUndefined();
  click("Cancel");
  expect(prompt().value).toBe(raw);
  expect(lab.queue).not.toHaveBeenCalled();
});

it("blocks invalid numeric edges and missing text, then applies a corrected absolute draft", async () => {
  open(JSON.stringify({ bbox_coord_space: "abs", bbox_format: "xyxy", width: 1280, height: 768,
    summary: { caption: "Poster" }, items: [{ label: "object", caption: "Sign", bbox: [1.0000000005, 2, 20, 30] }] }));
  set(field("Right"), "");
  click("Apply to prompt"); await Promise.resolve(); flushSync();
  expect(dialog().querySelector("[role=alert]")?.textContent).toMatch(/edges/);
  set(field("Right"), "20");
  set(field("Type"), "text");
  click("Apply to prompt"); await Promise.resolve(); flushSync();
  expect(dialog().querySelector("[role=alert]")?.textContent).toMatch(/exact text/i);
  set(field("Exact text"), "OPEN");
  click("Apply to prompt");
  expect(JSON.parse(prompt().value).items[0].bbox).toEqual([-382, -639, -354, -620]);
});

it("prevents an open editor from replacing a newer Create draft", () => {
  open(caption);
  flushSync(() => { lab.draft = { kind: kind.id, params: { prompt: "New prompt", width: 1024, height: 1024 } }; });
  expect(dialog().textContent).toContain("changed");
  expect(button("Apply to prompt")).toBeUndefined();
  click("Cancel");
  expect(prompt().value).toBe("New prompt");
});

it("only offers the editor for MOSS", () => {
  click("Krea 2");
  expect(button("Edit layout")).toBeUndefined();
});

it("requires review after a size change and can restore the layout canvas", () => {
  open(caption);
  click("Add box"); set(field("Box caption"), "Fox"); click("Apply to prompt");
  if (!document.querySelector('input[aria-label="width"]')) click("Custom");
  const width = document.querySelector<HTMLInputElement>('input[aria-label="width"]')!;
  set(width, "1024");
  click("Queue");
  expect(lab.queue).not.toHaveBeenCalled();
  click("Restore layout size");
  expect(width.value).toBe("1280");
  click("Queue");
  expect(lab.queue).toHaveBeenCalledOnce();
});

it("can remove exact text after changing a text box to an object", () => {
  open(JSON.stringify({ bbox_coord_space: "abs_centralized", bbox_format: "yxyx", summary: { caption },
    items: [{ label: "text", caption: "Sign", text: "OPEN", bbox: [-20, -20, 0, 0] }] }));
  set(field("Type"), "object"); click("Remove exact text"); click("Apply to prompt");
  expect(JSON.parse(prompt().value).items[0]).not.toHaveProperty("text");
});

it("keeps Undo after reopening a layout and applying without changes", () => {
  open(caption);
  click("Add box"); set(field("Box caption"), "Fox"); click("Apply to prompt");
  click("Edit layout"); click("Apply to prompt"); click("Undo");
  expect(prompt().value).toBe(caption);
});
