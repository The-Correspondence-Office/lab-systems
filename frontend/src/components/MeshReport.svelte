<script lang="ts">
  import { labelOf } from "../lib/form";
  let { meta }: { meta: Record<string, unknown> } = $props();
  const reports = $derived([meta.source, ...(Array.isArray(meta.outputs) ? meta.outputs : [])]);
</script>

{#each reports as report, i}
  {#if report}
    <details>
      <summary>{i ? report.file : "Source"} · {report.triangles.toLocaleString()} triangles</summary>
      <dl class="num">
        {#each Object.entries(report) as [key, value]}
          {#if typeof value === "number"}<dt>{labelOf(key)}</dt><dd>{value.toLocaleString()}</dd>{/if}
        {/each}
      </dl>
    </details>
  {/if}
{/each}
