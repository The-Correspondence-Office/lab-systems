<script lang="ts">
  import type { Item } from '../lib/types';
  import ImageViewer from './ImageViewer.svelte';
  import MeshViewer from './MeshViewer.svelte';
  import SceneViewer from './SceneViewer.svelte';
  let { item, expanded = false }: { item: Item; expanded?: boolean } = $props();
</script>

{#key item.id}
  {#if item.media === 'video'}
    <!-- svelte-ignore a11y_media_has_caption (Generated videos have no caption track.) -->
    <video controls playsinline preload="metadata" autoplay={expanded} loop={expanded} src={item.url} poster={item.thumb ?? undefined}></video>
  {:else if item.media === 'audio'}
    <div class="player">
      <audio controls preload="metadata" autoplay={expanded} src={item.url}></audio>
      {#if item.kind === 'ace.t2m'}<a class="btn small" href="https://acemusic.ai" target="_blank" rel="noopener noreferrer">ACE Music</a>{/if}
    </div>
  {:else if item.media === 'mesh'}<MeshViewer {item} />
  {:else if item.media === 'scene'}<SceneViewer base={item.url} kind={item.kind} />
  {:else}<ImageViewer {item} />{/if}
{/key}

<style>
  .player { display:grid; justify-items:center; align-self:center; justify-self:center; gap:12px; width:min(96%,460px); }
  audio { width:100%; }
  video { width:100%; height:100%; object-fit:contain; border-radius:8px; }
</style>
