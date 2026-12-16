// @vitest-environment jsdom
import { afterEach, expect, it, vi } from "vitest";
import { flushSync, mount, unmount } from "svelte";
import type { Api } from "../lib/api";
import type { Scene } from "../lib/studio";
import Dialogue from "./Dialogue.svelte";

let app: ReturnType<typeof mount>;
afterEach(async () => { await unmount(app); document.body.replaceChildren(); vi.restoreAllMocks(); vi.useRealTimers(); });
const button = (text: string) => [...document.querySelectorAll("button")].find(b => b.textContent.trim() === text)!;
const field = (name: string) => document.querySelector<HTMLInputElement>(`[aria-label="${name}"]`)!;
function input(name: string, value: string) {
  const el = field(name);
  el.value = value;
  flushSync(() => el.dispatchEvent(new Event(el.tagName === "SELECT" ? "change" : "input", { bubbles: true })));
}
async function click(text: string) {
  flushSync(() => button(text).click());
  await vi.advanceTimersByTimeAsync(0);
  flushSync();
}
async function setup() {
  vi.useFakeTimers();
  const studio = {
    scenes: async () => [], characters: async () => [{ id: 7, name: "Ana" }],
    saveScene: vi.fn(async (s: Scene) => ({ ...s, id: 5, revision: s.revision + 1 })),
    deleteScene: vi.fn(), suggest: vi.fn().mockResolvedValue("Whisper"),
    takes: vi.fn(async (s: Scene) => ({ ...s, revision: 2, lines: [{ ...s.lines[0], jobs: [41, 52] }] })),
  };
  const job = vi.fn().mockResolvedValueOnce({state: "running"}).mockImplementation(async id =>
    ({ state: "done", outputs: [{ media: "audio", url: `/audio/${id}`, duration: 1.25 }] }));
  app = mount(Dialogue, { target: document.body, props: { api: { studio, job } as unknown as Api } });
  flushSync(); await vi.advanceTimersByTimeAsync(0);
  input("Scene name", "Night"); input("Scene context", "Outside");
  await click("Add line"); input("Line 1", "Hello");
  return { studio, job };
}

it("creates, reopens, edits and deletes a private scene", async () => {
  const { studio } = await setup();
  await click("Add line"); input("Line 2", "Wait"); input("Gap before line 2", "-300");
  await click("Save");
  expect(studio.saveScene).toHaveBeenCalledWith(expect.objectContaining({id: 0, revision: 0, context: "Outside",
    lines: [expect.objectContaining({character: 7}), expect.objectContaining({gap_ms: -300})]}));
  await click("New scene"); input("Private scenes", "5");
  expect(field("Line 2").value).toBe("Wait");
  input("Scene name", "Day"); await click("Save");
  vi.spyOn(window, "confirm").mockReturnValue(true); await click("Delete");
  expect(studio.deleteScene).toHaveBeenCalledWith(expect.objectContaining({name: "Day", revision: 2}));
  expect(field("Scene name").value).toBe("");
});

it("asks before remote disclosure and suggests against the saved revision", async () => {
  const { studio } = await setup();
  const consent = vi.spyOn(window, "confirm").mockReturnValue(false);
  await click("Suggest direction"); expect(studio.suggest).not.toHaveBeenCalled();
  consent.mockReturnValue(true); await click("Suggest direction");
  expect(studio.suggest).toHaveBeenCalledWith(expect.objectContaining({id: 5, revision: 1}), 0);
  expect(field("Direction 1").value).toBe("Whisper");
});

it("polls active takes, compares durations and saves the chosen job for export", async () => {
  const { studio, job } = await setup();
  input("Target 1", "1200"); input("Takes 1", "2"); await click("Generate");
  expect(studio.takes).toHaveBeenCalledWith(expect.objectContaining({id: 5, revision: 1}), 0, 2);
  expect(document.body.textContent).toContain("running");
  await vi.advanceTimersByTimeAsync(5000);
  expect(job).toHaveBeenCalledTimes(3);
  expect(document.querySelectorAll("audio")).toHaveLength(2);
  expect(document.body.textContent).toContain("1250 ms");
  expect(document.querySelector('a[download][href="/audio/52"]')).toBeTruthy();
  await click("Select take 2"); await click("Save");
  expect(studio.saveScene.mock.lastCall![0].lines[0].selected).toBe(52);
  for (const file of ["mix.wav", "subtitles.srt"]) expect(document.querySelector(`a[href="/api/dialogue/5/${file}"]`)).toBeTruthy();
});

it("keeps edits and skips generation if saving fails", async () => {
  const {studio} = await setup(); studio.saveScene.mockRejectedValueOnce(new Error("Revision conflict"));
  await click("Generate");
  expect(document.querySelector('[role=alert]')?.textContent).toContain("Revision conflict");
  expect(field("Line 1").value).toBe("Hello"); expect(studio.takes).not.toHaveBeenCalled();
});

it("clears the selected recording after a script change", async () => {
  const { studio } = await setup();
  await click("Generate"); await click("Select take 2");
  input("Line 1", "Goodbye"); await click("Save");
  expect(studio.saveScene.mock.lastCall![0].lines[0].selected).toBe(0);
});
