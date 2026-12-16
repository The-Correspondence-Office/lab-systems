// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { flushSync, mount, unmount } from "svelte";
import Users from "./Users.svelte";
import { lab } from "../lib/lab.svelte";

let app: ReturnType<typeof mount>;
const click = (name: string, index = 0) => flushSync(() => [...document.querySelectorAll("button")].filter(b => b.textContent.trim() === name)[index].click());
const field = () => document.querySelector<HTMLInputElement>("li input")!;
function typePassword() {
  field().value = "new-password";
  flushSync(() => field().dispatchEvent(new Event("input", { bubbles: true })));
}

beforeEach(async () => {
  vi.spyOn(lab.api, "users").mockResolvedValue(["Alice", "Bob"].map((name, id) => ({ name, id, admin: false, disabled: false, created: 0 })));
  vi.spyOn(lab.api, "updateUser").mockResolvedValue({});
  app = mount(Users, { target: document.body });
  flushSync();
  await vi.waitFor(() => expect(document.querySelectorAll("li")).toHaveLength(2));
});
afterEach(async () => { await unmount(app); vi.restoreAllMocks(); });

it("clears the reset on switch, cancel and success and warns before submission", async () => {
  click("Reset password");
  typePassword();
  click("Reset password", 1);
  expect(field().value).toBe("");
  expect(field().form!.querySelector("button")!.disabled).toBe(true);
  typePassword();
  click("Cancel");
  click("Reset password", 1);
  expect(field().value).toBe("");
  expect(document.body.textContent).toMatch(/sessions.*API keys/);
  typePassword();
  click("Set password for Bob");
  expect(lab.api.updateUser).toHaveBeenCalledExactlyOnceWith(1, { password: "new-password" });
  await vi.waitFor(() => expect(field()).toBeNull());
  click("Reset password", 1);
  expect(field().value).toBe("");
});

it.each(["Make admin", "Disable"])("requires a named confirmation for %s", action => {
  const confirm = vi.spyOn(window, "confirm").mockReturnValueOnce(false).mockReturnValueOnce(true);
  click(action);
  expect(lab.api.updateUser).not.toHaveBeenCalled();
  expect(confirm).toHaveBeenCalledWith(expect.stringContaining("Alice"));
  click(action);
  expect(lab.api.updateUser).toHaveBeenCalledExactlyOnceWith(0, action === "Disable" ? { disabled: true } : { admin: true });
});
