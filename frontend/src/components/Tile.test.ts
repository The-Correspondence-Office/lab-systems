// @vitest-environment jsdom
import { expect, it, vi } from "vitest";
import { flushSync, mount, unmount } from "svelte";
import Tile from "./Tile.svelte";
import type { Item } from "../lib/types";

const render = vi.hoisted(() => vi.fn(() => "data:image/jpeg;base64,AA=="));
vi.mock("../lib/mesh", () => ({ meshStill: render }));

it("shows the same model preview in Library and queue without rendering twice", async () => {
  const item = { id: 1, media: "mesh", url: "/media/1", thumb: null } as Item;
  const tiles = [true, undefined].map(selected => mount(Tile, {
    target: document.body, props: { item, selected, onopen: vi.fn() },
  }));
  flushSync();
  try {
    await vi.waitFor(() => expect(document.querySelectorAll('img[src^="data:image/jpeg"]')).toHaveLength(2));
    expect(render).toHaveBeenCalledTimes(1);
  } finally { for (const tile of tiles) await unmount(tile); }
});

it("skips offscreen models and uses the latest visibility update", async () => {
  let notify!: (entries: { isIntersecting: boolean }[]) => void;
  vi.stubGlobal("IntersectionObserver", class {
    constructor(callback: typeof notify) { notify = callback; }
    observe() {} disconnect() {}
  });
  const item = { id: 2, media: "mesh", url: "/media/2" } as Item;
  const tile = mount(Tile, { target: document.body, props: { item, onopen: vi.fn() } });
  flushSync();
  try {
    expect(document.querySelector("img")).toBeNull();
    notify([{ isIntersecting: false }, { isIntersecting: true }]);
    await vi.waitFor(() => expect(document.querySelector("img")).not.toBeNull());
  } finally { await unmount(tile); vi.unstubAllGlobals(); }
});

it("uses the scene thumbnail and a 3D badge", async () => {
  const item = { id: 3, media: "scene", url: "/media/3", thumb: "/thumbs/3" } as Item;
  const tile = mount(Tile, { target: document.body, props: { item, onopen: vi.fn() } });
  try {
    expect(document.querySelector("img")?.getAttribute("src")).toBe(item.thumb);
    expect(document.querySelector(".badge")?.textContent).toBe("3D");
  } finally { await unmount(tile); }
});
