<script lang="ts">
  // Admin: make accounts, reset passwords, disable accounts, give admin rights.
  import { onMount } from "svelte";
  import { lab } from "../lib/lab.svelte";
  import type { User } from "../lib/types";

  let users = $state<User[]>([]);
  let name = $state("");
  let password = $state("");
  let admin = $state(false);
  let resetFor = $state<number | null>(null);
  let resetPassword = $state("");

  function reset(id: number | null) {
    resetPassword = "";
    resetFor = id;
  }

  const load = async () => (users = (await lab.try(() => lab.api.users())) ?? users);
  onMount(load);

  async function create(e: SubmitEvent) {
    e.preventDefault();
    if (!(await lab.try(() => lab.api.createUser(name.trim(), password, admin)))) return;
    lab.say(`Made ${name.trim()}`);
    name = password = "";
    admin = false;
    await load();
  }
  async function update(user: User, change: { password?: string; admin?: boolean; disabled?: boolean }) {
    if ((await lab.try(() => lab.api.updateUser(user.id, change))) === undefined) return;
    if (change.password) lab.say(`New password set for ${user.name}; their sessions and API keys ended`);
    if (resetFor === user.id) reset(null);
    await load();
  }
</script>

<p class="muted">Each user sees only their own gallery, jobs, datasets and LoRAs. The GPU queue is shared.</p>
<ul>
  {#each users as user (user.id)}
    {@const self = user.id === lab.user?.id}
    <li>
      <div class="row">
        <strong class="grow">{user.name}{user.admin ? " · admin" : ""}{user.disabled ? " · disabled" : ""}</strong>
        {#if !self}
          <button class="btn small" onclick={() => reset(resetFor === user.id ? null : user.id)}>Reset password</button>
          <button class="btn small" onclick={() => {
            if (confirm(`${user.admin ? "Remove admin rights from" : "Give admin rights to"} ${user.name}?`)) update(user, { admin: !user.admin });
          }}>{user.admin ? "Remove admin" : "Make admin"}</button>
          <button class="btn small" onclick={() => {
            if (user.disabled || confirm(`Disable ${user.name} and end their sessions?`)) update(user, { disabled: !user.disabled });
          }}>{user.disabled ? "Enable" : "Disable"}</button>
        {/if}
      </div>
      {#if resetFor === user.id}
        <p>Resetting the password for {user.name} ends all their sessions and revokes their API keys.</p>
        <form class="row" onsubmit={(e) => { e.preventDefault(); update(user, { password: resetPassword }); }}>
          <input type="password" bind:value={resetPassword} minlength="8" autocomplete="new-password" placeholder="New password, 8 or more characters" aria-label="New password for {user.name}" required />
          <button class="btn small" disabled={resetPassword.length < 8}>Set password for {user.name}</button>
          <button class="btn small" type="button" onclick={() => reset(null)}>Cancel</button>
        </form>
      {/if}
    </li>
  {/each}
</ul>
<form class="new" onsubmit={create}>
  <h3>New user</h3>
  <div class="row">
    <input bind:value={name} pattern="[A-Za-z0-9._\-]{'{'}1,40{'}'}" placeholder="Name" aria-label="Name" autocomplete="off" required />
    <input type="password" bind:value={password} minlength="8" placeholder="First password" aria-label="First password" autocomplete="new-password" required />
  </div>
  <div class="row">
    <label class="grow"><input type="checkbox" bind:checked={admin} /> Admin</label>
    <button class="btn" disabled={!name.trim() || password.length < 8}>Make user</button>
  </div>
</form>

<style>
  .row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  .row input:not([type="checkbox"]) { flex: 1; min-width: 140px; }
  .grow { flex: 1; min-width: 0; }
  ul { list-style: none; margin: 0; padding: 0; display: grid; gap: 8px; }
  li { display: grid; gap: 6px; padding-bottom: 8px; border-bottom: 1px solid var(--line); }
  .new { display: grid; gap: 8px; }
  h3 { margin: 0; font-size: 0.9rem; }
  p { margin: 0; font-size: 0.85rem; }
</style>
