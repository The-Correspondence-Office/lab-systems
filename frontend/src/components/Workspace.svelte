<script lang="ts">
  import { tick } from 'svelte';
  import { lab } from '../lib/lab.svelte';
  import type { Item } from '../lib/types';
  import CreatePanel from './CreatePanel.svelte';
  import Feed from './Feed.svelte';
  import Library from './Library.svelte';
  import Inspector from './Inspector.svelte';
  import Tile from './Tile.svelte';
  import ResultMedia from './ResultMedia.svelte';
  import SplitHandle from './SplitHandle.svelte';

  const create = $derived(lab.screen === 'create');
  const library = $derived(lab.screen === 'library');
  const items = $derived(library ? lab.items : lab.recent);
  let windowWidth = $state(1440);
  const maxLeft = $derived(Math.max(310,Math.min(520,Math.floor(windowWidth * 0.36))));
  const maxRight = $derived(Math.max(260,Math.min(500,Math.floor(windowWidth * 0.32))));
  let composer = $state(356);
  let inspector = $state(312);
  let collapsed = $state(false);
  let history = $state(false);
  // A transcription has no media tile. Its score is in the job history.
  $effect(() => {
    const newest = lab.jobs[0];
    if (newest?.meta?.score && !lab.recent.some(item => item.job_id === newest.id)) history = true;
  });
  let pinned = $state<Item>();
  let picked = $state<number>();
  let source = $state<Item>();
  let trail = $state<Item[]>([]);
  let bar: HTMLDivElement;
  const current = $derived(source ?? items.find(i => i.id === picked) ?? items[0]);
  const visible = $derived(!collapsed && !!current);
  const playing = $derived((create || library) && !lab.open);

  $effect(() => {
    if (windowWidth > 900 && composer > maxLeft) composer = maxLeft;
    if (windowWidth > 1050 && inspector > maxRight) inspector = maxRight;
  });
  $effect(() => {
    if (lab.screen && lab.filter) {
      source = undefined;
      trail = [];
    }
  });

  function inspect(item: Item) {
    picked = item.id;
    source = undefined;
    trail = [];
    void tick().then(() => bar?.scrollIntoView?.({block:'start'}));
  }

  function follow(item: Item) {
    if (current) trail.push(current);
    source = item;
  }
</script>

{#snippet inspectorPanel(item:Item)}
    <aside>
      <div class="workbar"><h2>Inspector</h2>
        {#if trail.length}<button class="btn small" onclick={()=>source=trail.pop()}>← Back</button>{/if}
      </div>
      {#key item.id}<Inspector {item} inspect={follow}/>{/key}
    </aside>
{/snippet}

<svelte:window bind:innerWidth={windowWidth}/>

<div hidden={!create && !library} class="workspace" class:library class:visible
  style:--composer="{composer}px" style:--inspector="{inspector}px">
  <div hidden={!create} class="screen create"><CreatePanel /></div>
  {#if create}<SplitHandle side="composer" bind:width={composer} min={310} max={maxLeft} initial={356}/>{/if}
  <section class="work">
    <div class="workbar" bind:this={bar}>
      <h2 class="grow">{pinned ? `Compare #${pinned.id}` : current ? `${current.origin==='upload'?'Upload':'Result'} #${current.id}` : 'Results'}</h2>
      {#if pinned}<button class="btn small" onclick={()=>pinned=undefined}>End comparison</button>
      {:else if current}<button class="btn small" onclick={()=>pinned=current}>Pin to compare</button>{/if}
      {#if current}
        <button class="btn small" onclick={()=>lab.show(current!,source?[current!]:items)}>Expand</button>
        <button class="btn small" aria-expanded={visible} onclick={()=>collapsed=!collapsed}>{collapsed?'Show':'Hide'} inspector</button>
      {/if}
    </div>
    {#if playing && current}
      <div class="stage" class:pair={pinned}>
        {#if pinned}<div class="media"><ResultMedia item={pinned}/></div>{/if}
        {#if current.id!==pinned?.id}<div class="media"><ResultMedia item={current}/></div>{:else}<p>Choose another result below.</p>{/if}
      </div>
    {/if}
    {#if windowWidth <= 1050 && visible && playing && current}{@render inspectorPanel(current)}{/if}
    <div class="screen library" hidden={!library}><Library {inspect} /></div>
    {#if create}
      <div class="workbar"><h2 class="grow">Recent</h2>
        {#if picked || source}<button class="btn small" onclick={()=>{picked=undefined;source=undefined;trail=[]}}>Follow latest</button>{/if}
        <button class="btn ghost" onclick={()=>lab.screen='library'}>View all →</button>
      </div>
      <div class="strip">
        {#each lab.recent.slice(0,20) as item (item.id)}
          <Tile {item} selected={item.id===current?.id} label="Inspect {item.media}" onopen={inspect}/>
        {:else}<p class="muted">Queue a job to see results here.</p>{/each}
      </div>
      <details bind:open={history}>
        <summary>Generation history · {lab.jobs.length} jobs</summary>
        {#if history}<Feed {inspect} />{/if}
      </details>
    {/if}
  </section>
  {#if windowWidth > 1050 && visible && playing && current}
    <SplitHandle side="inspector" bind:width={inspector} min={260} max={maxRight} initial={312}/>
    {@render inspectorPanel(current)}
  {/if}
</div>

<style>
  .workspace { display:grid; align-items:start; grid-template-columns:var(--composer) 10px minmax(0,1fr); }
  .workspace.visible { grid-template-columns:var(--composer) 10px minmax(0,1fr) 10px var(--inspector); }
  .workspace.library { grid-template-columns:minmax(0,1fr); }
  .workspace.library.visible { grid-template-columns:minmax(0,1fr) 10px var(--inspector); }
  .workspace[hidden], .screen[hidden] { display:none; }
  .create, aside { position:sticky; top:var(--top); height:calc(100dvh - var(--top)); min-width:0; background:var(--panel); }
  aside { overflow:auto; padding:16px; overflow-wrap:anywhere; }
  .work { padding:16px 10px 48px; min-width:0; }
  .workbar { display:flex; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:12px; scroll-margin-top:calc(var(--top) + 12px); }
  .workbar .grow { flex:1 1 auto; }
  .stage { display:grid; grid-template-columns:minmax(0,1fr); align-items:center; text-align:center; gap:8px; margin-bottom:16px; overflow:hidden; background:#050509; border:1px solid var(--line); border-radius:12px; }
  .stage.pair { grid-template-columns:repeat(2,minmax(0,1fr)); }
  .media { height:clamp(260px,56dvh,980px); display:grid; grid-template:minmax(0,1fr) / minmax(0,1fr); }
  .strip { display:flex; gap:10px; --h:104px; overflow-x:auto; padding-bottom:10px; }
  .strip :global(.tile) { flex-shrink:0; }
  .screen.library { margin-top:20px; }
  summary { padding:14px 0; cursor:pointer; border-top:1px solid var(--line); font-weight:600; }
  @media (max-width:1050px) {
    .workspace.visible { grid-template-columns:var(--composer) 10px minmax(0,1fr); }
    .workspace.visible.library { grid-template-columns:minmax(0,1fr); }
    .workspace :global([aria-label="Resize inspector"]) { display:none; }
    aside { height:auto; max-height:40dvh; margin-bottom:14px; position:static; }
  }
  @media (max-width:900px) {
    .workspace,.workspace.visible { grid-template-columns:minmax(0,1fr); }
    .workspace :global([role="separator"]) { display:none; }
    .create { position:static; height:auto; }
    .media { height:40dvh; }
    .stage.pair { grid-template-columns:minmax(0,1fr); }
  }
</style>
