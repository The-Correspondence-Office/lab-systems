// App state: what labd reported, kept current by the event stream.
import { Api, ApiError, PAGE_SIZE, type JobInput, type JobRequest } from "./api";
import { connect, type LabEvent } from "./events";
import { removeItem, upsertItem } from "./gallery";
import { ACTIVE, type EnhancerSettings, type GalleryFilter, type Item, type Job, type Kind, type SchedulerState, type TrainedLora, type User } from "./types";

export interface Toast {
  id: number;
  text: string;
  bad: boolean;
}

const RESULTS: GalleryFilter = { origin: "job" };

export type Screen = "create" | "library" | "training" | "characters" | "dialogue";
type Draft = { kind: string; score?: string; params?: Record<string, unknown>; inputs?: Record<string, JobInput[]> };

export class Lab {
  api = new Api();
  screen = $state<Screen>("create");
  kinds = $state<Kind[]>([]);
  /** The user's own jobs: active ones and the recent history. */
  jobs = $state<Job[]>([]);
  /** Every active job on the GPU, other users' ones anonymized (`other`), in queue order. */
  activeJobs = $state<Job[]>([]);
  /** undefined: not known yet; null: logged out. */
  user = $state<User | null | undefined>(undefined);
  items = $state<Item[]>([]);
  next = $state<number | null>(null);
  filter = $state<GalleryFilter>({ origin: "job" });
  settings = $state<EnhancerSettings | null>(null);
  scheduler = $state<SchedulerState>({ paused: false, worker: null });
  connected = $state(false);
  toasts = $state<Toast[]>([]);
  now = $state(Date.now());
  /** The newest results, whatever the Library filter shows: the Create feed shows them next to their jobs. */
  recent = $state<Item[]>([]);
  /** True after the first gallery page arrived. */
  loaded = $state(false);
  loadingMore = $state(false);
  trainedLoras = $state<TrainedLora[]>([]);
  trainedLoraError = $state("");
  private loraRequest = 0;

  rememberTrainedLora(lora: TrainedLora) {
    ++this.loraRequest; // Catalog reads started before a checkpoint write must not erase it.
    this.trainedLoras = [lora, ...this.trainedLoras.filter((l) => l.id !== lora.id)];
    this.trainedLoraError = "";
  }

  async loadTrainedLoras() {
    const request = ++this.loraRequest;
    try {
      const loras = await this.api.training.loras();
      if (request !== this.loraRequest) return;
      this.trainedLoras = loras;
      this.trainedLoraError = "";
    } catch (err) {
      if (request === this.loraRequest) this.trainedLoraError = err instanceof Error ? err.message : String(err);
    }
  }

  // The lightbox keeps the id, so it always shows the current version of the item in the list.
  private openID = $state<number | null>(null);
  private openCopy = $state<Item | null>(null); // for an item that left the list (for example unfavorited)
  get open(): Item | null {
    return this.openID === null ? null : (this.items.find((i) => i.id === this.openID) ?? this.recent.find((i) => i.id === this.openID) ?? this.openCopy);
  }
  set open(item: Item | null) {
    this.openID = item?.id ?? null;
    this.openCopy = item;
    this.openList = null;
  }
  /** What the lightbox steps through with Previous and Next: the list the item was opened from. */
  openList = $state<Item[] | null>(null);
  show(item: Item, list: Item[]) {
    this.open = item;
    this.openList = list;
  }
  /** One-shot explicit managed checkpoint selection; Create owns and preserves its form. */
  loraHandoff = $state<TrainedLora | null>(null);

  /** Prefill for the create form ("reuse settings", "use as input"). */
  draft = $state<Draft | null>(null);
  /** Prefills the Create form and shows it. */
  compose(draft: Draft) {
    this.draft = draft;
    this.screen = "create";
    globalThis.scrollTo?.({ top: 0 }); // on a narrow screen the form is above the results
  }

  private jobsTimer: ReturnType<typeof setTimeout> | undefined;
  private toastID = 0;
  private galleryRequest = 0; // only the newest gallery request may change the list

  /** Splits GET /api/jobs into the user's jobs and the shared queue. */
  setJobs(all: Job[]) {
    this.jobs = all.filter((j) => !j.other);
    this.activeJobs = all.filter((j) => ACTIVE.includes(j.state)).map((j) => (j.other ? { ...j, worker: "", params: {}, inputs: [] } : j));
  }

  /** Finds the logged-in user; a 401 later in the session shows the login again. */
  async boot() {
    this.api.onUnauthorized = () => (this.user = null);
    try {
      this.user = await this.api.me();
    } catch (err) {
      if (!(err instanceof ApiError && err.status === 401)) this.say(String(err), true);
      this.user = null;
    }
  }

  /** True once the app loaded data, so a new login must reload the page. */
  started = false;

  start(): () => void {
    this.started = true;
    const tick = setInterval(() => (this.now = Date.now()), 1000);
    void this.reload();
    const close = connect(
      (e) => this.onEvent(e),
      () => { this.connected = true; void this.reload(); },
      () => { this.connected = false; },
    );
    return () => { clearInterval(tick); close(); };
  }

  /** Shows a message; errors stay longer. */
  say(text: string, bad = false) {
    const id = ++this.toastID;
    this.toasts = [...this.toasts, { id, text, bad }];
    setTimeout(() => (this.toasts = this.toasts.filter((t) => t.id !== id)), bad ? 9000 : 3500);
  }

  /** Runs an action and shows its error, if any. */
  async try<T>(action: () => Promise<T>): Promise<T | undefined> {
    try {
      return await action();
    } catch (err) {
      this.say(err instanceof ApiError ? err.message : String(err), true);
      return undefined;
    }
  }

  async reload() {
    await this.try(async () => {
      const [kinds, jobs, scheduler] = await Promise.all([this.api.kinds(), this.api.jobs(), this.api.scheduler()]);
      this.kinds = kinds;
      this.setJobs(jobs);
      this.scheduler = scheduler;
      await Promise.all([this.loadGallery(), this.loadRecent()]);
      this.settings = await this.api.settings().catch(() => null); // missing when the enhancer is off
    });
  }

  async loadGallery() {
    const request = ++this.galleryRequest;
    const page = await this.api.items(this.filter, undefined, Math.max(PAGE_SIZE, this.items.length));
    if (request !== this.galleryRequest) return; // a newer filter or reload won
    this.items = page.items;
    this.next = page.next;
    this.loaded = true;
  }

  async loadRecent() {
    this.recent = (await this.api.items(RESULTS)).items;
  }

  async loadMore() {
    if (this.next === null || this.loadingMore) return;
    this.loadingMore = true;
    const request = this.galleryRequest;
    await this.try(async () => {
      const page = await this.api.items(this.filter, this.next!);
      if (request !== this.galleryRequest) return;
      this.items = [...this.items, ...page.items];
      this.next = page.next;
    });
    this.loadingMore = false;
  }

  async setFilter(f: GalleryFilter) {
    this.filter = f;
    this.items = [];
    this.next = null;
    this.loaded = false;
    await this.try(() => this.loadGallery());
  }

  private onEvent(e: LabEvent) {
    switch (e.type) {
      case "job":
        if (this.jobsTimer) break; // a running job sends many notices: at most one reload per 150 ms
        this.jobsTimer = setTimeout(() => {
          this.jobsTimer = undefined;
          this.try(async () => this.setJobs(await this.api.jobs()));
        }, 150);
        break;
      case "item":
        if (!e.id) this.try(() => Promise.all([this.loadGallery(), this.loadRecent()]));
        else this.refreshItem(e.id);
        break;
      case "worker":
        this.try(async () => (this.kinds = await this.api.kinds()));
        this.try(async () => (this.scheduler = await this.api.scheduler()));
        break;
      case "settings":
        this.api.settings().then((s) => (this.settings = s), () => {});
    }
  }

  private async refreshItem(id: number) {
    try {
      const item = await this.api.item(id);
      this.items = upsertItem(this.items, item, this.filter, this.next !== null);
      this.recent = upsertItem(this.recent, item, RESULTS, true);
    } catch (err) {
      if (!(err instanceof ApiError && err.status === 404)) return;
      this.items = removeItem(this.items, id);
      this.recent = removeItem(this.recent, id);
    }
  }

  kind(id: string): Kind | undefined {
    return this.kinds.find((k) => k.id === id);
  }

  async queue(req: JobRequest) {
    const ids = await this.try(() => this.api.queue(req));
    if (ids) this.say(ids.length === 1 ? "Queued" : `Queued ${ids.length} jobs`);
    return ids;
  }

  cancel = (job: Job) => this.try(() => this.api.cancel(job.id));
  retry = (job: Job) => this.try(() => this.api.retry(job.id));
  /** Queues finished jobs again as one batch. */
  retryAll = (jobs: Job[]) => this.try(() => this.api.retryAll(jobs.map((j) => j.id)));
  move = (job: Job, before: number | null) => this.try(() => this.api.move(job.id, before));
  /** Pauses the queue and frees the GPU (a running job goes back to the queue), or resumes. */
  setPaused = (paused: boolean) => this.try(async () => (this.scheduler = await this.api.setPaused(paused)));

  async favorite(item: Item) {
    const show = (favorite: boolean) => {
      const changed = { ...item, favorite };
      this.items = upsertItem(this.items, changed, this.filter, this.next !== null);
      if (this.recent.some((i) => i.id === item.id)) this.recent = upsertItem(this.recent, changed, RESULTS, true);
      if (this.openID === item.id) this.openCopy = changed;
    };
    show(!item.favorite); // at once; the event confirms
    if ((await this.try(() => this.api.favorite(item.id, !item.favorite))) === undefined) show(item.favorite);
  }

  /** Deletes an item; true if it is gone. */
  async remove(item: Item): Promise<boolean> {
    if ((await this.try(() => this.api.remove(item.id))) === undefined) return false;
    this.items = removeItem(this.items, item.id);
    this.recent = removeItem(this.recent, item.id);
    return true;
  }

  /** "Delete all but favorites" is only offered in the plain results view: other filters hide what would go. */
  get canPrune(): boolean {
    const f = this.filter;
    return this.loaded && f.origin === "job" && !f.media && !f.kind && !f.favorites && !f.q && this.items.some((i) => !i.favorite);
  }

  async prune() {
    if (!this.canPrune) return;
    const through = this.items[0]?.id; // newest item shown: newer ones arrived after the user looked
    if (!through) return;
    const deleted = await this.try(() => this.api.prune(through));
    if (deleted !== undefined) {
      this.say(`Deleted ${deleted} ${deleted === 1 ? "item" : "items"}`);
      await this.try(() => Promise.all([this.loadGallery(), this.loadRecent()]));
    }
  }

  async upload(files: FileList | File[], { announce = true } = {}): Promise<Item[]> {
    const done: Item[] = [];
    for (const file of Array.from(files)) {
      const item = await this.try(() => this.api.upload(file));
      if (item) done.push(item);
    }
    if (announce && done.length) this.say(done.length === 1 ? "Uploaded" : `Uploaded ${done.length} files`); // the item event shows them
    return done;
  }
}

export const lab = new Lab();
