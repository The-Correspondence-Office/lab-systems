<script module lang="ts">
  import { lab } from "../lib/lab.svelte";

  // App imports Settings on every page, but only mounts the dialog on demand.
  const logoutKey = "lab.logout";
  function clearSession() {
    lab.user = null;
    location.reload();
  }
  if (typeof window !== "undefined") {
    function logoutMarker() {
      try { return localStorage.getItem(logoutKey); }
      catch { return undefined; }
    }
    const initialMarker = logoutMarker();
    window.addEventListener("storage", (event) => {
      if (event.key === logoutKey && event.newValue) clearSession();
    });
    // A page restored from the back/forward cache may have missed the storage event.
    window.addEventListener("pageshow", (event) => {
      if (event.persisted && lab.user && (initialMarker === undefined || initialMarker !== logoutMarker())) clearSession();
    });
  }
</script>

<script lang="ts">
  import { modal } from "../lib/modal";
  import Toasts from "./Toasts.svelte";
  import ApiKeys from "./ApiKeys.svelte";
  import Users from "./Users.svelte";

  let { onclose }: { onclose: () => void } = $props();
  let baseURL = $state(lab.settings?.base_url ?? "");
  let model = $state(lab.settings?.model ?? "");
  let apiKey = $state("");
  let models = $state<{ id: string; vision: boolean | null }[]>([]);
  let loading = $state(false);
  const admin = $derived(!!lab.user?.admin);
  type Tab = "account" | "keys" | "users" | "enhancer";
  let tab = $state<Tab>("account");
  const tabs = $derived<[Tab, string][]>([["account", "Account"], ["keys", "API keys"],
    ...(admin ? [["users", "Users"] as [Tab, string]] : []), ["enhancer", "Prompt enhancer"]]);

  let current = $state("");
  let next = $state("");
  async function changePassword(e: SubmitEvent) {
    e.preventDefault();
    if ((await lab.try(() => lab.api.changePassword(current, next))) === undefined) return;
    current = next = "";
    lab.say("Password changed; your other sessions ended");
  }
  let loggingOut = $state(false);
  let logoutFailed = $state(false);
  async function logout() {
    loggingOut = true;
    logoutFailed = false;
    try {
      await lab.api.logout();
    } catch {
      loggingOut = false;
      logoutFailed = true;
      return;
    }
    try {
      localStorage.setItem(logoutKey, String(Date.now()));
    } catch { /* Storage may be disabled. Still clear this tab. */ }
    clearSession();
  }

  async function loadModels() {
    loading = true;
    models = (await lab.try(() => lab.api.models(baseURL))) ?? [];
    loading = false;
  }

  async function save() {
    const saved = await lab.try(() => lab.api.saveSettings({ base_url: baseURL, model, ...(apiKey ? { api_key: apiKey } : {}) }));
    if (saved) {
      lab.settings = saved;
      lab.say("Settings saved");
      onclose();
    }
  }
</script>

<dialog class="backdrop" use:modal onclose={onclose} aria-labelledby="settings-title"
  onclick={(e) => { if (e.target === e.currentTarget) e.currentTarget.close(); }}>
  <div class="panel dialog">
    <h2 id="settings-title">Settings</h2>
    <div class="tabs" role="tablist">
      {#each tabs as [id, label] (id)}
        <button role="tab" aria-selected={tab === id} onclick={() => (tab = id)}>{label}</button>
      {/each}
    </div>
    {#if tab === "account"}
      <p>Logged in as <strong>{lab.user?.name}</strong>{admin ? " (admin)" : ""}.</p>
      <form class="grid" onsubmit={changePassword}>
        <label class="field"><span>Current password</span><input type="password" bind:value={current} autocomplete="current-password" required /></label>
        <label class="field"><span>New password · 8 or more characters</span><input type="password" bind:value={next} minlength="8" autocomplete="new-password" required /></label>
        <div class="row end"><button class="btn" disabled={!current || next.length < 8}>Change password</button></div>
      </form>
      <div class="row end">
        {#if logoutFailed}<p role="alert">Still signed in. Log out failed.</p>{/if}
        <button class="btn" disabled={loggingOut} onclick={logout}>{loggingOut ? "Logging out…" : logoutFailed ? "Retry" : "Log out"}</button>
      </div>
    {:else if tab === "keys"}
      <ApiKeys />
    {:else if tab === "users"}
      <Users />
    {:else}
      <p class="muted">The prompt enhancer uses an OpenAI-compatible LLM server. labd only calls hosts that its operator approved.{admin ? "" : " Only admins change it."}</p>
      <fieldset disabled={!admin}>
        <label class="field"><span>Server URL</span><input bind:value={baseURL} placeholder="http://enhancer.example:13305/api/v1" /></label>
        <label class="field"><span>API key {lab.settings?.has_api_key ? "· saved; leave empty to keep it" : "· optional"}</span>
          <input type="password" bind:value={apiKey} autocomplete="off" /></label>
        <div class="field">
          <span>Model</span>
          <div class="row">
            <input list="models" bind:value={model} />
            <button class="btn" disabled={!baseURL || loading} onclick={loadModels}>{loading ? "Loading…" : "List models"}</button>
          </div>
          <datalist id="models">{#each models as m}<option value={m.id}>{m.vision ? "vision" : m.vision === false ? "text only" : ""}</option>{/each}</datalist>
        </div>
      </fieldset>
      {#if admin}
        <div class="row end">
          <button class="btn" onclick={(e) => e.currentTarget.closest("dialog")?.close()}>Cancel</button>
          <button class="btn primary" disabled={!baseURL || !model} onclick={save}>Save</button>
        </div>
      {/if}
    {/if}
  </div>
  <Toasts />
</dialog>

<style>
  .backdrop[open] { display: grid; place-items: center; }
  .backdrop::backdrop { background: rgb(0 0 0 / 0.6); }
  .dialog { display: grid; gap: 12px; width: min(560px, 92vw); max-height: 90vh; overflow-y: auto; }
  .tabs { display: flex; flex-wrap: wrap; gap: 2px; border-bottom: 1px solid var(--line); }
  .tabs button { padding: 6px 10px; border: 0; border-radius: 6px 6px 0 0; background: none; color: var(--muted); }
  .tabs button[aria-selected="true"] { background: var(--raised); color: var(--text); }
  .grid, fieldset { display: grid; gap: 12px; }
  fieldset { margin: 0; padding: 0; border: 0; }
  .row { display: flex; gap: 8px; }
  .row input { flex: 1; }
  .end { justify-content: flex-end; }
  p { margin: 0; font-size: 0.85rem; }
</style>
