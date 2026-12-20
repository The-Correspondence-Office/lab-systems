// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest';
import { mount, tick, unmount } from 'svelte';
import { lab } from '../lib/lab.svelte';
import type { Item, Job } from '../lib/types';
import ResultMedia from './ResultMedia.svelte';

const item: Item = { id: 7, job_id: 6, origin: 'job', media: 'image', mime: 'image/png', size: 10, favorite: false, created: 0, output: 0, url: '/7', thumb: null };
let app: ReturnType<typeof mount>;
afterEach(async () => { await unmount(app); vi.restoreAllMocks(); });

it('switches between one image and nine copies', async () => {
  app = mount(ResultMedia, { target: document.body, props: { item, expanded: true } });
  const toggle = document.querySelector<HTMLButtonElement>('button[aria-pressed]')!;
  expect(document.images).toHaveLength(1);
  toggle.click();
  await tick();
  expect(document.images).toHaveLength(9);
  toggle.click();
  await tick();
  expect(document.images).toHaveLength(1);
});

it('offers the material and map downloads from any sibling', async () => {
  const outputs = Array.from({ length: 5 }, (_, output) => ({ ...item, kind: 'tatami.material', output, id: 7 + output, url: `/map/${output}` }));
  vi.spyOn(lab.api, 'job').mockResolvedValue({ outputs } as Job & { outputs: Item[] });
  app = mount(ResultMedia, { target: document.body, props: { item: outputs[2], expanded: true } });
  await vi.waitFor(() => expect(document.body.textContent).toContain('Roughness'));
  expect(document.querySelector('a[href="/map/3"]')?.textContent).toContain('Roughness');
  expect(document.querySelector('a[href="/api/items/9/material.zip"]')).toBeTruthy();
});
