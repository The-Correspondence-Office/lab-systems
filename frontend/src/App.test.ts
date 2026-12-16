// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { flushSync, mount, unmount } from "svelte";
import App from "./App.svelte";
import { lab } from "./lib/lab.svelte";
import type { Item, Media } from "./lib/types";

let app: ReturnType<typeof mount>;
const item = (media: Media): Item => ({ id: 1, job_id: null, origin: "upload", media,
  mime: `${media}/${media === "image" ? "png" : media === "video" ? "mp4" : "wav"}`,
  size: 10, favorite: false, created: 1, output: 0, url: `/fixture/${media}`, thumb: null });
const button = (name: string) => {
  const found = [...document.querySelectorAll("button")].find((b) => b.textContent.trim() === name);
  if (!found) throw new Error(`Missing button: ${name}`);
  return found;
};
const click = (target: HTMLElement) => flushSync(() => target.click());
// jsdom does not implement the browser's dialog close request from Escape.
const escape = () => flushSync(() => {
  const dialog = document.querySelector<HTMLDialogElement>("dialog[open]")!;
  if (dialog.dispatchEvent(new Event("cancel", { cancelable: true }))) dialog.close();
});

beforeEach(() => {
  Object.defineProperties(HTMLDialogElement.prototype, {
    showModal: { configurable: true, value(this: HTMLDialogElement) { this.open = true; } },
    close: { configurable: true, value(this: HTMLDialogElement) {
      if (!this.open) return;
      this.open = false;
      this.dispatchEvent(new Event("close"));
    } },
  });
  localStorage.clear();
  lab.open = null;
  lab.items = [];
  lab.recent = [];
  lab.jobs = [];
  lab.kinds = [];
  lab.toasts = [];
  lab.draft = null;
  lab.screen = "create";
  lab.loaded = true;
  vi.spyOn(lab, "start").mockReturnValue(() => {});
  vi.spyOn(lab, "boot").mockResolvedValue();
  lab.user = { id: 1, name: "alex", admin: true, disabled: false, created: 0 };
  vi.spyOn(lab.api, "item").mockImplementation(async (id) => lab.items.find((i) => i.id === id)!);
  vi.spyOn(lab.api.training, "datasets").mockResolvedValue([]);
  vi.spyOn(lab.api.training, "loras").mockResolvedValue([]);
});
afterEach(async () => {
  if (app) await unmount(app);
  document.body.replaceChildren();
  Reflect.deleteProperty(HTMLDialogElement.prototype, "showModal");
  Reflect.deleteProperty(HTMLDialogElement.prototype, "close");
  vi.restoreAllMocks();
});

describe("login", () => {
  it("shows only the login form without a session, and the app after a login", async () => {
    lab.user = null;
    const login = vi.spyOn(lab.api, "login").mockResolvedValue({ id: 2, name: "bob", admin: false, disabled: false, created: 0 });
    app = mount(App, { target: document.body });
    flushSync();
    expect(document.querySelector("header")).toBeNull();
    const [name, password] = document.querySelectorAll("input");
    name.value = "bob"; name.dispatchEvent(new Event("input"));
    password.value = "secret password"; password.dispatchEvent(new Event("input"));
    flushSync(() => document.querySelector("form")!.requestSubmit());
    await vi.waitFor(() => expect(document.querySelector("header")).not.toBeNull());
    expect(login).toHaveBeenCalledWith("bob", "secret password");
    expect(lab.start).toHaveBeenCalled();
  });
});

describe("workspace navigation", () => {
  it("shows one screen at a time and returns to Create when the form is prefilled", () => {
    app = mount(App, { target: document.body });
    flushSync();
    const hidden = (name: string) => document.querySelector(`.screen.${name}`)!.hasAttribute("hidden");
    expect([hidden("create"), hidden("library"), hidden("training")]).toEqual([false, true, true]);
    click(button("Library"));
    expect([hidden("create"), hidden("library"), hidden("training")]).toEqual([true, false, true]);
    expect(button("Library").getAttribute("aria-current")).toBe("page");
    flushSync(() => lab.compose({ kind: "missing.kind" }));
    expect(hidden("create")).toBe(false);
  });
});

describe("shared lightbox ownership", () => {
  it.each<Media>(["image", "video", "audio"])("opens a %s from the Library and removes it on Escape", (media) => {
    lab.items = [item(media)];
    app = mount(App, { target: document.body });
    flushSync();
    click(button("Library"));
    click(document.querySelector<HTMLButtonElement>(`[aria-label="${media} 1"]`)!);
    click(button("Expand"));

    const dialog = document.querySelector("dialog[open]");
    expect(dialog).not.toBeNull();
    expect(document.querySelectorAll("dialog[open]")).toHaveLength(1);
    expect(dialog!.closest("[hidden]")).toBeNull();
    expect(dialog!.querySelector(media === "image" ? "img" : media)).not.toBeNull();
    if (media !== "image") expect(dialog!.querySelector<HTMLMediaElement>(media)!.autoplay).toBe(true);
    const favorite = vi.spyOn(lab, "favorite").mockResolvedValue(undefined);
    flushSync(() => dialog!.dispatchEvent(new KeyboardEvent("keydown", { key: "f", bubbles: true })));
    expect(favorite).toHaveBeenCalledTimes(1);

    escape();
    expect(lab.open).toBeNull();
    expect(document.querySelector("dialog[open]")).toBeNull();
    expect(document.querySelector("dialog video, dialog audio")).toBeNull();
    expect(document.querySelectorAll(".stage video, .stage audio")).toHaveLength(media === "image" ? 0 : 1);
    flushSync(() => window.dispatchEvent(new KeyboardEvent("keydown", { key: "f" })));
    expect(favorite).toHaveBeenCalledTimes(1); // no hidden lightbox keeps handling shortcuts
  });

  it("steps through the list it was opened from and deletes after a confirmation in place", async () => {
    lab.items = [{ ...item("image"), id: 3 }, { ...item("image"), id: 2 }, { ...item("image"), id: 1 }];
    const remove = vi.spyOn(lab, "remove").mockImplementation(async (gone) => { lab.items = lab.items.filter((i) => i.id !== gone.id); return true; });
    app = mount(App, { target: document.body });
    flushSync();
    click(button("Library"));
    click(document.querySelector<HTMLButtonElement>('[aria-label="image 3"]')!);
    click(button("Expand"));
    const dialog = document.querySelector("dialog[open]")!;
    flushSync(() => dialog.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true })));
    expect(lab.open?.id).toBe(2);
    expect(dialog.querySelector('.strip [aria-current="true"]')!.getAttribute("aria-label")).toBe("Show image 2");
    click(button("Delete"));
    expect(remove).not.toHaveBeenCalled();
    expect(dialog.querySelector('[role="alert"]')!.textContent).toContain("cannot be undone");
    click(button("Delete"));
    await vi.waitFor(() => expect(lab.open?.id).toBe(1));
    expect(remove).toHaveBeenCalledOnce();
  });

  it("keeps a single visible lightbox across screen switches", () => {
    lab.items = [item("image")];
    app = mount(App, { target: document.body });
    flushSync();
    click(button("Library"));
    click(document.querySelector<HTMLButtonElement>('[aria-label="image 1"]')!);
    click(button("Expand"));
    click(button("Training"));
    expect(document.querySelectorAll("dialog[open]")).toHaveLength(1);
    expect(document.querySelector("dialog[open]")!.closest("[hidden]")).toBeNull();
    click(button("Create"));
    expect(document.querySelectorAll("dialog[open]")).toHaveLength(1);
  });
});

it("credits ACE Music during Library playback without loading job details", () => {
  lab.items = [{ ...item("audio"), origin: "job", kind: "ace.t2m" }];
  app = mount(App, { target: document.body });
  flushSync();
  click(button("Library"));
  click(document.querySelector<HTMLButtonElement>('[aria-label="audio 1"]')!);
  click(button("Expand"));
  expect(document.querySelector("dialog audio")?.getAttribute("src")).toBe("/fixture/audio");
  expect(document.querySelector('dialog a[href="https://acemusic.ai"]')?.textContent).toBe("ACE Music");
});

it("shows the returned ACE Music score as plain ABC for copying", async () => {
  const score = "X:1\nT:<b>Folk</b>\nK:C";
  lab.items = [{ ...item("audio"), origin: "job", kind: "ace.t2m", job_id: 1 }];
  vi.mocked(lab.api.item).mockResolvedValue({ ...lab.items[0], job: { id: 1, worker: "ace", kind: "ace.t2m",
    state: "done", created: 1, started: 1, finished: 2, inputs: [], params: { abc: true }, meta: { score } } });
  app = mount(App, { target: document.body });
  flushSync();
  click(button("Library"));
  click(document.querySelector<HTMLButtonElement>('[aria-label="audio 1"]')!);
  click(button("Expand"));
  await Promise.resolve(); flushSync();
  expect(document.querySelector<HTMLTextAreaElement>("dialog textarea[readonly]")?.value).toBe(score);
});

describe('result workspace', () => {
  it('pins a recent result, compares another and expands it', () => {
    lab.recent = [item('image'), {...item('image'), id:2, url:'/second'}];
    app = mount(App,{target:document.body}); flushSync();
    click(button('Pin to compare'));
    click(document.querySelector<HTMLButtonElement>('[aria-label="Inspect image 2"]')!);
    expect(document.querySelectorAll('.stage img')).toHaveLength(2);
    click(button('Expand'));
    expect(lab.open?.id).toBe(2);
  });
  it('resizes the composer by keyboard and hides the inspector', () => {
    lab.recent = [item('image')];
    app = mount(App,{target:document.body}); flushSync();
    const handle = document.querySelector<HTMLElement>('[aria-label="Resize composer"]')!;
    const width = Number(handle.getAttribute('aria-valuenow'));
    flushSync(()=>handle.dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowRight',bubbles:true})));
    expect(Number(handle.getAttribute('aria-valuenow'))).toBeGreaterThan(width);
    click(button('Hide inspector'));
    expect(document.querySelector('[aria-label="Resize inspector"]')).toBeNull();
  });
});
