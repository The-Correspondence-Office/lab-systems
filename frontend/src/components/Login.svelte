<script lang="ts">
  // The login form. Accounts come from an admin (Settings → Users, or `labd user add` on the server).
  import { lab } from "../lib/lab.svelte";
  import { ApiError } from "../lib/api";

  let name = $state("");
  let password = $state("");
  let error = $state("");
  let busy = $state(false);

  async function submit(e: SubmitEvent) {
    e.preventDefault();
    busy = true;
    error = "";
    try {
      const user = await lab.api.login(name.trim(), password);
      // After an expired session the page still holds the old user's data: start clean.
      if (lab.started) location.reload();
      else lab.user = user;
    } catch (err) {
      error = err instanceof ApiError ? err.message : String(err);
    } finally {
      busy = false;
    }
  }
</script>

<main class="login">
  <form class="panel" onsubmit={submit}>
    <h1>Lab</h1>
    <label class="field"><span>Name</span><input bind:value={name} autocomplete="username" required /></label>
    <label class="field"><span>Password</span><input type="password" bind:value={password} autocomplete="current-password" required /></label>
    {#if error}<p class="bad" role="alert">{error}</p>{/if}
    <button class="btn primary" disabled={busy}>{busy ? "Logging in…" : "Log in"}</button>
    <p class="muted">No account? Ask the lab's admin.</p>
  </form>
</main>

<style>
  .login { display: grid; place-items: center; min-height: 100vh; padding: 16px; }
  form { display: grid; gap: 12px; width: min(340px, 100%); }
  h1 { margin: 0; font-size: 1.2rem; }
  p { margin: 0; font-size: 0.85rem; }
  .bad { color: var(--bad, #ff7d8e); }
</style>
