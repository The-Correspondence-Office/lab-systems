// @vitest-environment jsdom
import { afterEach, expect, test, vi } from "vitest";
import { Lab } from "./lab.svelte";

class Stream extends EventTarget {
  static CLOSED = 2;
  readyState = Stream.CLOSED;
  onopen?: () => void;
  onerror?: () => void;
  close = vi.fn();
}

const streams = vi.fn(Stream);
function hide(hidden: boolean) {
  Object.defineProperty(document, "hidden", { configurable: true, value: hidden });
  document.dispatchEvent(new Event("visibilitychange"));
}

function start(hidden = false) {
  vi.useFakeTimers();
  vi.stubGlobal("EventSource", streams);
  hide(hidden);
  const lab = new Lab();
  const reload = vi.spyOn(lab, "reload").mockResolvedValue();
  return { lab, reload, stop: lab.start() };
}

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.clearAllMocks();
});

test("loads without an open stream and catches up after a hidden tab returns", () => {
  const { lab, reload, stop } = start();
  expect(reload).toHaveBeenCalledOnce();
  const first = streams.mock.instances[0];
  first.onopen!();
  hide(true);
  expect(first.close).toHaveBeenCalled();
  expect(lab.connected).toBe(false);
  reload.mockClear();
  hide(false);
  streams.mock.instances[1].onopen!();
  expect(reload).toHaveBeenCalledOnce();
  stop();
});

test("a hidden tab uses no stream, even with a pending HTTP retry", () => {
  const { stop } = start(true);
  expect(streams).not.toHaveBeenCalled();
  hide(false);
  streams.mock.instances[0].onerror!();
  hide(true);
  vi.advanceTimersByTime(5000);
  stop();
  hide(false);
  expect(streams).toHaveBeenCalledOnce();
});
