// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { flushSync, mount, unmount } from "svelte";
import QueuePill from "./QueuePill.svelte";
import { lab } from "../lib/lab.svelte";
import type { Job } from "../lib/types";

let app: ReturnType<typeof mount>;
const job = (id: number, state: Job["state"], kind = "krea.t2i"): Job => ({ id, kind, worker: "worker", params: { prompt: `prompt ${id}` },
  state, created: id, started: state === "queued" ? null : 2, finished: null, inputs: [] });
const button = (name: string) => [...document.querySelectorAll("button")].find((b) => b.textContent.trim() === name)!;
const click = (name: string) => flushSync(() => button(name).click());
const pill = () => document.querySelector<HTMLButtonElement>("button.pill")!;
const show = () => { app = mount(QueuePill, { target: document.body }); flushSync(); flushSync(() => pill().click()); };

beforeEach(() => {
  lab.setJobs([]); lab.kinds = []; lab.connected = true;
  lab.user = { id: 1, name: "alex", admin: true, disabled: false, created: 0 };
  lab.scheduler = { paused: false, worker: null };
  vi.spyOn(lab, "setPaused").mockResolvedValue(undefined);
});
afterEach(async () => { await unmount(app); document.body.replaceChildren(); vi.restoreAllMocks(); });

it.each(["moss.train", "krea.train", "krea.t2i"])("confirms Free GPU for %s in place with the matching warning", (kind) => {
  lab.setJobs([job(1, "running", kind)]);
  show();
  click("Free GPU");
  const warning = document.querySelector('[role="alert"]')!.textContent!;
  if (kind.endsWith(".train")) expect(warning).toContain("resumes from its latest completed checkpoint");
  else expect(warning).toContain("starts again from the beginning");
  expect(lab.setPaused).not.toHaveBeenCalled();
  click("Keep running");
  expect(document.querySelector('[role="alert"]')).toBeNull();
  click("Free GPU");
  click("Stop and free the GPU");
  expect(lab.setPaused).toHaveBeenCalledExactlyOnceWith(true);
});

it("frees an idle GPU at once and offers Resume while paused", () => {
  show();
  click("Free GPU");
  expect(lab.setPaused).toHaveBeenCalledExactlyOnceWith(true);
  flushSync(() => { lab.scheduler = { paused: true, worker: null }; });
  expect(pill().textContent).toContain("Paused");
  click("Resume");
  expect(lab.setPaused).toHaveBeenLastCalledWith(false);
});

it("shows the running job and the waiting count, and moves and cancels with labeled buttons", () => {
  lab.setJobs([{ ...job(1, "running"), progress: { step: 5, total: 20 } }, job(2, "queued"), job(3, "queued")]);
  const move = vi.spyOn(lab, "move").mockResolvedValue(undefined);
  const cancel = vi.spyOn(lab, "cancel").mockResolvedValue(undefined);
  app = mount(QueuePill, { target: document.body }); flushSync();
  expect(pill().textContent).toContain("Step 5/20");
  expect(pill().textContent).toContain("+2 queued");
  expect(pill().getAttribute("aria-expanded")).toBe("false");
  flushSync(() => pill().click());
  const rows = [...document.querySelectorAll("li")];
  expect(rows).toHaveLength(3);
  expect(rows[1].textContent).not.toContain("Move up"); // the first queued job has nothing to pass
  flushSync(() => [...rows[2].querySelectorAll("button")].find((b) => b.textContent === "Move up")!.click());
  expect(move).toHaveBeenCalledExactlyOnceWith(lab.jobs[2], 2);
  flushSync(() => [...rows[0].querySelectorAll("button")].find((b) => b.textContent === "Cancel")!.click());
  expect(cancel).not.toHaveBeenCalled();
  const warning = document.querySelector('[role="alert"]')!;
  expect(warning.textContent).toMatch(/1 job.*Step 5\/20.*cannot resume/is);
  expect(document.activeElement?.textContent).toBe("Keep running");
  flushSync(() => button("Keep running").click());
  expect(cancel).not.toHaveBeenCalled();
  flushSync(() => button("Cancel").click());
  flushSync(() => button("Confirm cancellation").click());
  expect(cancel).toHaveBeenCalledExactlyOnceWith(lab.jobs[0]);
  flushSync(() => document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" })));
  expect(pill().getAttribute("aria-expanded")).toBe("false");
});

it("says when the connection to labd is lost", () => {
  lab.connected = false;
  app = mount(QueuePill, { target: document.body }); flushSync();
  expect(pill().textContent).toContain("Reconnecting");
});

it("shows other users' jobs without their prompts, and only admins control them and the GPU", () => {
  const other: Job = { id: 1, kind: "krea.t2i", state: "running", created: 1, started: 2, other: true } as Job;
  lab.setJobs([other, job(2, "queued")]);
  lab.user = { id: 2, name: "bob", admin: false, disabled: false, created: 0 };
  show();
  const rows = [...document.querySelectorAll("li")];
  expect(rows[0].textContent).toContain("Another user");
  expect(rows[0].querySelectorAll("button")).toHaveLength(0);
  expect(rows[1].textContent).toContain("Cancel");
  expect(rows[1].textContent).not.toContain("Move up"); // the job before it is not bob's
  expect(document.body.textContent).not.toContain("Free GPU");
});

it("confirms the same active batch as Feed, even from its waiting row", () => {
  lab.setJobs([{ ...job(2, "running"), progress: { step: 5, total: 20 } }, { ...job(3, "queued"), created: 2 }, { ...job(1, "done"), created: 2 }]);
  const cancel = vi.spyOn(lab, "cancel").mockResolvedValue(undefined);
  show();
  flushSync(() => document.querySelector<HTMLButtonElement>("li:last-child button")!.click());
  expect(cancel).not.toHaveBeenCalled();
  expect(document.querySelector('[role="alert"]')!.textContent).toMatch(/2 jobs.*Step 5\/20.*cannot resume/is);
  click("Confirm cancellation");
  expect(cancel.mock.calls.map(([j]) => j.id)).toEqual([2, 3]);
});

it("confirms another user's waiting job without showing private data", () => {
  lab.setJobs([{ ...job(1, "queued"), other: true }]);
  const cancel = vi.spyOn(lab, "cancel").mockResolvedValue(undefined);
  show();
  click("Cancel");
  expect(cancel).not.toHaveBeenCalled();
  expect(document.body.textContent).not.toContain("prompt 1");
  expect(document.querySelector('[role="alert"]')!.textContent).toMatch(/another user.*Queued/is);
  click("Confirm cancellation");
  expect(cancel).toHaveBeenCalledOnce();
});

it("explains checkpoint recovery for training", () => {
  lab.setJobs([job(1, "starting", "moss.train")]);
  const cancel = vi.spyOn(lab, "cancel").mockResolvedValue(undefined);
  show();
  click("Cancel");
  expect(cancel).not.toHaveBeenCalled();
  expect(document.querySelector('[role="alert"]')!.textContent).toMatch(/Starting.*checkpoint/is);
});

it('requires a fresh GPU stop decision if the running job changes', () => {
  lab.setJobs([job(1, 'running')]); show(); click('Free GPU');
  flushSync(() => lab.setJobs([job(2, 'running')]));
  expect(button('Stop and free the GPU')).toBeUndefined();
});
