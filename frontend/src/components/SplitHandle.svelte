<script lang="ts">
  let { side, width = $bindable(), min, max, initial }: {
    side: 'composer' | 'inspector'; width: number; min: number; max: number; initial: number;
  } = $props();
  const sign = $derived(side === 'composer' ? 1 : -1);
  let start = 0;
  function resize(value: number) {
    width = Math.min(max, Math.max(min, value));
  }
</script>

<!-- svelte-ignore a11y_no_noninteractive_tabindex, a11y_no_noninteractive_element_interactions (Focusable ARIA window splitter with keyboard controls.) -->
<div role="separator" aria-orientation="vertical" aria-label="Resize {side}" tabindex="0"
  aria-valuemin={min} aria-valuemax={max} aria-valuenow={width}
  title="Drag or use arrow keys to resize. Double-click to reset."
  onpointerdown={e => {
    start = width - sign * e.clientX;
    e.currentTarget.setPointerCapture(e.pointerId);
  }}
  onpointermove={e => { if (e.currentTarget.hasPointerCapture(e.pointerId)) resize(start + sign * e.clientX); }}
  ondblclick={() => resize(initial)}
  onkeydown={e => {
    if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') resize(width + (e.key === 'ArrowLeft' ? -16 : 16) * sign);
    else if (e.key === 'Home') resize(min);
    else if (e.key === 'End') resize(max);
    else return;
    e.preventDefault();
  }}></div>
<style>
  div { position: sticky; top: var(--top); height: calc(100dvh - var(--top)); width: 10px; display: grid; place-items: center; cursor: col-resize; touch-action: none; user-select: none; }
  div::before { content: ''; width: 3px; height: 40px; background: var(--line-strong); border-radius: 6px; }
  div:hover::before, div:focus-visible::before { background: var(--accent); }
</style>
