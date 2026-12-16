// Serialize GLB decoding to limit peak memory. Skip tiles that left the viewport.
const cache = new Map<string, string>();
let queue = Promise.resolve();

export function meshPreview(tile: HTMLElement, url: string, show: (src: string) => void) {
  let active: AbortController | undefined;
  function request() {
    const cached = cache.get(url);
    if (cached) { show(cached); observer?.disconnect(); return; }
    if (active) return;
    const controller = active = new AbortController();
    queue = queue.then(async () => {
      if (controller.signal.aborted) return;
      let src = cache.get(url);
      if (!src) {
        src = await (await import("./mesh")).meshStill(url, AbortSignal.any([controller.signal, AbortSignal.timeout(30000)]));
        if (cache.size >= 128) cache.delete(cache.keys().next().value!);
        cache.set(url, src);
      }
      if (!controller.signal.aborted) {
        show(src);
        observer?.disconnect();
      }
    }).catch(() => { /* Keep the GLB label if loading or WebGL fails. */ })
      .finally(() => { if (active === controller) active = undefined; });
  }
  function cancel() { active?.abort(); active = undefined; }
  const observer = typeof IntersectionObserver === "undefined" ? null : new IntersectionObserver((entries) => {
    if (entries[entries.length - 1].isIntersecting) request();
    else cancel();
  });
  if (observer) observer.observe(tile);
  else request();
  return () => { cancel(); observer?.disconnect(); };
}
