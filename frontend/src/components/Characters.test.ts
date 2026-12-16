// @vitest-environment jsdom
import { afterEach, expect, it, vi } from "vitest";
import { flushSync, mount, unmount } from "svelte";
import type { Api } from "../lib/api";
import type { Character } from "../lib/studio";
import Characters from "./Characters.svelte";

const saved: Character = { id: 4, revision: 2, name: "Ada", description: "", personality: "", images: [{ item: 1, label: "front" }],
  mesh: 0, loras: [], mode: "custom", speaker: "Ryan", language: "English", instruction: "", reference: 0, reference_text: "" };
let app: ReturnType<typeof mount>;
afterEach(async () => { await unmount(app); document.body.replaceChildren(); });
const button = (text: string) => [...document.querySelectorAll("button")].find(b => b.textContent.trim() === text)!;
const click = (text: string) => flushSync(() => button(text).click());
function fill(name: string, value: string) {
  const el = document.querySelector<HTMLInputElement>(`[name="${name}"]`)!;
  el.value = value;
  flushSync(() => el.dispatchEvent(new Event(el.tagName === "SELECT" ? "change" : "input", { bubbles: true })));
}
async function setup(list: Character[] = [saved]) {
  const studio = { characters: async () => list, saveCharacter: vi.fn(async (c: Character) => ({ ...c, id: 4, revision: c.revision + 1 })), deleteCharacter: vi.fn() };
  const item = async (id: number) => ({ id, media: ["", "image", "mesh", "audio"][id], thumb: `/thumb/${id}`, url: `/file/${id}` });
  const items = vi.fn(async ({ media }) => ({ items: [await item(media === "mesh" ? 2 : media === "audio" ? 3 : 1)], next: null }));
  const useCharacter = vi.fn();
  app = mount(Characters, { target: document.body, props: { api: { studio, item, items } as unknown as Api, useCharacter } });
  flushSync(); await vi.waitFor(() => expect(button("New character")).toBeTruthy());
  return { ...studio, useCharacter };
}

it("creates a character with labeled Library images, mesh and LoRAs and passes the saved version to Create", async () => {
  const { saveCharacter, useCharacter } = await setup([]);
  click("New character");
  fill("name", "Ada"); fill("loras", "blue, gold");
  for (const [action, id] of [["Add image", 1], ["Choose mesh", 2]] as const) {
    click(action);
    const tile = await vi.waitUntil(() => document.querySelector<HTMLImageElement>(`button img[src='/thumb/${id}']`));
    flushSync(() => tile!.click());
  }
  fill("label", "front"); click("Save");
  expect(saveCharacter).toHaveBeenCalledWith(expect.objectContaining({ id: 0, revision: 0, name: "Ada", images: saved.images, mesh: 2, loras: ["blue", "gold"] }));
  await vi.waitFor(() => expect(button("Use in Create")).toBeTruthy()); click("Use in Create");
  expect(useCharacter).toHaveBeenCalledWith(expect.objectContaining({ id: 4, revision: 1, mesh: 2 }));
});

it("isolates canceled edits and confirms deletion of the original revision", async () => {
  const { useCharacter, deleteCharacter } = await setup();
  click("Edit"); fill("label", "side"); click("Cancel"); click("Use in Create");
  expect(useCharacter.mock.calls[0][0].images[0].label).toBe("front");
  click("Delete"); expect(deleteCharacter).not.toHaveBeenCalled(); click("Confirm delete");
  expect(deleteCharacter).toHaveBeenCalledWith(saved);
  await vi.waitFor(() => expect(button("Edit")).toBeUndefined());
});

it("requires reference audio for cloning and saves the transcript with the current revision", async () => {
  const { saveCharacter } = await setup();
  click("Edit"); fill("mode", "clone"); expect(button("Save").disabled).toBe(true);
  click("Choose audio"); await vi.waitFor(() => expect(document.querySelector("audio")?.src).toContain("/file/3"));
  click("#3"); fill("reference_text", "Hello"); click("Save");
  expect(saveCharacter).toHaveBeenCalledWith({ ...saved, mode: "clone", speaker: "", reference: 3, reference_text: "Hello" });
});

it("keeps a voice design draft after a failed save", async () => {
  const { saveCharacter } = await setup();
  saveCharacter.mockRejectedValueOnce(new Error("Revision conflict"));
  click("Edit"); fill("mode", "design"); expect(button("Save").disabled).toBe(true);
  fill("instruction", "Low voice"); click("Save");
  await vi.waitFor(() => expect(document.body.textContent).toContain("Revision conflict"));
  click("Save"); expect(saveCharacter).toHaveBeenLastCalledWith({ ...saved, mode: "design", speaker: "", instruction: "Low voice" });
});
