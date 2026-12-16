import { describe, expect, it } from "vitest";
import { byDay, matches, removeItem, upsertItem } from "./gallery";
import type { Item } from "./types";

const item = (id: number, extra: Partial<Item> = {}): Item => ({
  id, job_id: 1, kind: "mock.image", origin: "job", media: "image", mime: "image/png", size: 1,
  favorite: false, created: id, output: 0, url: `/media/${id}`, thumb: `/thumbs/${id}`, ...extra,
});

describe("gallery list", () => {
  it("matches filters", () => {
    expect(matches(item(1), {})).toBe(true);
    expect(matches(item(1), { origin: "job" })).toBe(true);
    expect(matches(item(1, { origin: "upload" }), { origin: "job" })).toBe(false);
    expect(matches(item(1), { favorites: true })).toBe(false);
    expect(matches(item(1, { media: "video" }), { media: "image" })).toBe(false);
    expect(matches(item(1), { kind: "h3.t2v" })).toBe(false);
  });

  it("inserts newest first, replaces in place and drops items that stop matching", () => {
    let list = [item(5), item(3)];
    list = upsertItem(list, item(4), {});
    expect(list.map((i) => i.id)).toEqual([5, 4, 3]);
    list = upsertItem(list, item(4, { favorite: true }), {});
    expect(list[1].favorite).toBe(true);
    list = upsertItem(list, item(4, { favorite: false }), { favorites: true });
    expect(list.map((i) => i.id)).toEqual([5, 3]);
    expect(removeItem(list, 5).map((i) => i.id)).toEqual([3]);
  });

  it("does not add items older than the loaded page end", () => {
    // Older items belong to pages that are not loaded yet; "Load more" brings them.
    const list = [item(9), item(7)];
    expect(upsertItem(list, item(2), {}, true).map((i) => i.id)).toEqual([9, 7]);
    expect(upsertItem(list, item(2), {}, false).map((i) => i.id)).toEqual([9, 7, 2]);
  });
});

it("does not add unknown items to a prompt search, but keeps changes to the shown ones", () => {
  const list = [item(5), item(3)];
  expect(upsertItem(list, item(4), { q: "fox" })).toBe(list);
  expect(upsertItem(list, item(3, { favorite: true }), { q: "fox" })[1].favorite).toBe(true);
});

it("groups the list by local day", () => {
  const at = (day: number, hour: number) => new Date(2026, 10, day, hour).getTime();
  const days = byDay([item(4, { created: at(20, 9) }), item(3, { created: at(20, 1) }), item(2, { created: at(19, 23) }), item(1, { created: at(12, 8) })], at(20, 12));
  expect(days.map((d) => [d.label === "Today" || d.label === "Yesterday" ? d.label : "date", d.items.map((i) => i.id)]))
    .toEqual([["Today", [4, 3]], ["Yesterday", [2]], ["date", [1]]]);
});
