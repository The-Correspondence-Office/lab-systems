<script lang="ts">
  import type { Api } from '../lib/api';
  import type { Item, Media, InputSpec } from '../lib/types';
  import { meshPreview } from '../lib/meshPreview';
  let { api, slot, select }: {
    api: Api; slot: InputSpec; select: (i:Item)=>void;
  } = $props();
  let media = $state<Media>();
  let source = $state('All');
  let query = $state('');
  let items = $state.raw<Item[]>([]);
  let next = $state<number|null>(null);
  let loading = $state(false);
  let error = $state('');
  let request = 0;
  let filter = $derived({media:media ?? slot.media[0],kind:slot.source_kind,
    favorites:source==='Favorites',origin:slot.source_kind?'job' as const:source==='Uploads'?'upload' as const:undefined,q:query.trim()||undefined});
  async function load(before?:number) {
    const key=++request;
    loading=true; error='';
    try {
      const page=await api.items(filter,before,36);
      if(key!==request)return;
      const matches = page.items.filter(item => slot.media.includes(item.media)
        && (!slot.source_kind || (item.origin === 'job' && item.kind === slot.source_kind)));
      items=before?[...items,...matches]:matches;
      next=page.next;
    } catch(e){if(key===request)error=String(e)}
    finally{if(key===request)loading=false}
  }
  $effect(()=>{
    const timer=setTimeout(()=>load(),filter.q?250:0);
    items=[];next=null;loading=true;
    return ()=>{request++;clearTimeout(timer)};
  });
  function still(node:HTMLImageElement,url:string){return {destroy:meshPreview(node,url,src=>node.src=src)}}
</script>
  <div class="filters">
    <input type="search" bind:value={query} placeholder="Search prompts" aria-label="Search prompts" />
    <select aria-label="Media" bind:value={media}>
      {#each slot.media as m}<option value={m}>{m}</option>{/each}
    </select>
    <select aria-label="Collection" bind:value={source}>{#each slot.source_kind ? ['All','Favorites'] : ['All','Favorites','Uploads'] as name}<option>{name}</option>{/each}</select>
  </div>
<div class="gallery">
  {#each items as item (item.id)}
    <article>
      <button onclick={()=>select(item)} aria-label="Add {item.media} {item.id}">
        {#if item.thumb}<img loading="lazy" src={item.thumb} alt="" />
        {:else if item.media==='mesh'}<img alt="GLB" use:still={item.url}/>
        {:else}<strong>{item.kind ?? item.media}</strong>{/if}
        <span>{item.favorite?'★ ':''}{item.media} #{item.id} {item.duration?`· ${item.duration.toFixed(1)}s`:''}</span>
      </button>
      {#if item.media==='audio'}
        <audio controls preload="none" src={item.url}></audio>
      {/if}
    </article>
  {/each}
</div>
{#if loading}<p>Loading…</p>{:else if error}<p role="alert">{error} <button onclick={()=>load(next??undefined)}>Retry</button></p>
{:else if !items.length && !next}<p>No matching items.</p>
{:else if next}<button class="btn" onclick={()=>load(next!)}>Show more</button>{/if}
<style>
  .filters{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0}
  .filters input{flex:1 1 140px;min-width:0}
  .filters>*{background:var(--field);color:var(--text);border:1px solid var(--line-strong);padding:9px;border-radius:8px}

  .gallery{display:grid;gap:10px;grid-template-columns:repeat(auto-fill,minmax(min(164px,100%),1fr));margin:14px 0}


  article{min-width:0}
  button:not(.btn){display:grid;grid-template-rows:1fr auto;align-items:center;background:#090a10;width:100%;height:145px;padding:0;border:2px solid transparent;border-radius:10px;overflow:hidden;text-align:left}

  button:hover{border-color:#88859f}
  button:not(.btn){color:var(--text)}
  span,strong,p{padding:6px;font-size:12px;overflow-wrap:anywhere}
  span{color:#cccbd8}
  img{width:100%;height:100%;min-height:0;object-fit:cover}
  audio{width:100%;height:36px}
  p{max-height:5em;overflow:auto}

</style>
