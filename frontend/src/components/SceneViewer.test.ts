// @vitest-environment jsdom
import { afterEach, expect, it, vi } from "vitest";
import { mount, unmount } from "svelte";
import SceneViewer from "./SceneViewer.svelte";

let app: ReturnType<typeof mount>;
afterEach(async () => { await unmount(app); vi.unstubAllGlobals(); });

it("selects and downloads zero-based views from the scene bundle", async () => {
  vi.stubGlobal("fetch", async () => Response.json({ views: 3, fps: 24, frame_count: 48 }));
  app = mount(SceneViewer, { target: document.body, props: { base: "/media/6", kind: "fdanyone.views" } });
  await vi.waitFor(() => expect(document.querySelector("video")?.src).toContain("/media/6/view_000.mp4"));
  const select = document.querySelector("select")!;
  select.selectedIndex = 2;
  select.dispatchEvent(new Event("change"));
  await vi.waitFor(() => expect(document.querySelector("video")?.src).toContain("/media/6/view_002.mp4"));
  expect(document.querySelector("a")?.download).toBe("view_002.mp4");
});

it.each(["gvhmr.capture", "kimodo.motion"])("plays the skeleton for %s", async (kind) => {
  vi.stubGlobal('fetch', async () => Response.json({ fps: 20, frame_count: 121 }));
  app = mount(SceneViewer, { target: document.body, props: { base: '/media/7', kind } });
  await vi.waitFor(() => expect(document.querySelector('video')?.src).toContain('/media/7/skeleton.mp4'));
});
