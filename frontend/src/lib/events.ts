// The labd event stream. A notice says what changed; the app fetches the details.
export interface LabEvent {
  type: "job" | "item" | "worker" | "settings";
  id?: number;
  name?: string;
}

/** Connects and calls onOpen on every (re)connect, so the app can reload what it missed. */
export function connect(onEvent: (e: LabEvent) => void, onOpen: () => void, onClosed: () => void): () => void {
  // On LAN HTTP, hidden tabs must release their share of the browser's connection limit.
  let close: (() => void) | undefined;
  const sync = () => {
    if (!document.hidden) close ??= stream(onEvent, onOpen, onClosed);
    else {
      close?.();
      close = undefined;
      onClosed();
    }
  };
  document.addEventListener("visibilitychange", sync);
  sync();
  return () => { document.removeEventListener("visibilitychange", sync); close?.(); };
}

function stream(onEvent: (e: LabEvent) => void, onOpen: () => void, onClosed: () => void) {
  let source: EventSource;
  let retry: ReturnType<typeof setTimeout> | undefined;
  const open = () => {
    source = new EventSource("/api/events");
    source.onopen = onOpen;
    source.onerror = () => {
      onClosed();
      // EventSource retries network errors by itself, but gives up after an HTTP error (for example a 502).
      if (source.readyState === EventSource.CLOSED) retry = setTimeout(open, 3000);
    };
    for (const type of ["job", "item", "worker", "settings"]) {
      source.addEventListener(type, (e) => onEvent(JSON.parse((e as MessageEvent).data)));
    }
  };
  open();
  return () => { clearTimeout(retry); source.close(); };
}
