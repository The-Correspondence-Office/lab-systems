// Pure helpers for the loaded gallery page list (newest first).
import type { GalleryFilter, Item } from "./types";

export function matches(item: Item, f: GalleryFilter): boolean {
  return (!f.media || item.media === f.media)
    && (!f.kind || item.kind === f.kind)
    && (!f.origin || item.origin === f.origin)
    && (!f.favorites || item.favorite);
}

/**
 * Puts a new or changed item into the list. hasMore says whether older pages exist
 * that are not loaded yet; an item older than the loaded end then waits for "Load more".
 */
export function upsertItem(list: Item[], item: Item, f: GalleryFilter, hasMore = false): Item[] {
  const rest = list.filter((i) => i.id !== item.id);
  if (!matches(item, f)) return rest;
  // Only labd knows the prompt of an item: a prompt search shows new items after the next search.
  if (f.q && rest.length === list.length) return list;
  const oldest = rest.at(-1)?.id ?? 0;
  if (hasMore && item.id < oldest) return rest;
  const at = rest.findIndex((i) => i.id < item.id);
  return at < 0 ? [...rest, item] : [...rest.slice(0, at), item, ...rest.slice(at)];
}

export function removeItem(list: Item[], id: number): Item[] {
  return list.filter((i) => i.id !== id);
}

export interface Day {
  label: string;
  items: Item[];
}

/** The list in groups by local calendar day: "Today", "Yesterday", then the date. */
export function byDay(items: Item[], now: number): Day[] {
  const start = (ms: number) => { const d = new Date(ms); d.setHours(0, 0, 0, 0); return d.getTime(); };
  const today = start(now);
  const yesterday = start(today - 1); // the day before, also across a clock change
  const days = new Map<number, Item[]>();
  for (const item of items) {
    const day = start(item.created);
    days.set(day, [...(days.get(day) ?? []), item]);
  }
  return [...days].map(([day, list]) => ({
    label: day === today ? "Today" : day === yesterday ? "Yesterday"
      : new Date(day).toLocaleDateString(undefined, { weekday: "short", day: "numeric", month: "short", year: new Date(day).getFullYear() === new Date(now).getFullYear() ? undefined : "numeric" }),
    items: list,
  }));
}
