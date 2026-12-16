// @vitest-environment jsdom
import { expect, it } from 'vitest';
import { mount, unmount } from 'svelte';
import MeshReport from './MeshReport.svelte';

it('shows the original and each level with its triangle count', async () => {
  const meta = { source: { triangles: 200 }, outputs: [{ file: 'lod-1.glb', triangles: 100 }, { file: 'lod-2.glb', triangles: 50 }] };
  const app = mount(MeshReport, { target: document.body, props: { meta } });
  expect(document.body.textContent).toMatch(/Source.*Triangles.*200.*lod-1.glb.*100.*lod-2.glb.*50/s);
  await unmount(app);
});
