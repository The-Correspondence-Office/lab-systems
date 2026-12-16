// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { flushSync, mount, unmount } from "svelte";
import Settings from "./Settings.svelte";
import { lab } from "../lib/lab.svelte";

vi.mock("../lib/modal", () => ({ modal: (dialog: HTMLDialogElement) => { dialog.open = true; } }));
const reload = vi.fn();
beforeEach(() => {
  lab.user = { id: 1, name: "Alice", admin: false, disabled: false, created: 0 };
  vi.stubGlobal("location", { reload });
});
afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); reload.mockClear(); localStorage.clear(); });

it("keeps the session on failure and only notifies other tabs after Retry succeeds", async () => {
  vi.spyOn(lab.api, "logout").mockRejectedValueOnce(new Error("offline")).mockResolvedValueOnce(undefined);
  const app = mount(Settings, { target: document.body, props: { onclose: vi.fn() } });
  const click = (name: string) => flushSync(() => [...document.querySelectorAll("button")].find(b => b.textContent.trim() === name)!.click());
  click("Log out");
  await vi.waitFor(() => expect(document.body.textContent).toContain("Still signed in"));
  expect(reload).not.toHaveBeenCalled();
  expect(localStorage.length).toBe(0);
  expect(lab.user?.name).toBe("Alice");
  click("Retry");
  await vi.waitFor(() => expect(reload).toHaveBeenCalledOnce());
  expect(lab.user).toBeNull();
  expect(localStorage.getItem("lab.logout")).toBeTruthy();
  await unmount(app);
});

it("clears a signed-in screen even when Settings is closed", () => {
  window.dispatchEvent(new StorageEvent("storage", { key: "lab.logout", newValue: "1" }));
  expect(lab.user).toBeNull();
  expect(reload).toHaveBeenCalledOnce();
});

it("keeps drafts on Back unless the cached tab missed a logout", () => {
  const back = () => window.dispatchEvent(new PageTransitionEvent("pageshow", { persisted: true }));
  back();
  expect(reload).not.toHaveBeenCalled();
  localStorage.setItem("lab.logout", "1");
  back();
  expect(lab.user).toBeNull();
  expect(reload).toHaveBeenCalledOnce();
});
