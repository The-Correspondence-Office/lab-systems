import { expect, it, vi } from "vitest";
import { BoxGeometry, Group, Mesh } from "three";
import { geometryFile, parseMesh, counts } from "./mesh";

function glb(properties: object) {
  const json = JSON.stringify({asset:{version:"2.0"}, scenes:[{}], ...properties});
  const bytes = new Uint8Array(20 + Math.ceil(json.length / 4) * 4).fill(32);
  new Uint32Array(bytes.buffer).set([0x46546c67, 2, bytes.length, bytes.length - 20, 0x4e4f534a]);
  bytes.set(new TextEncoder().encode(json), 20);
  return bytes.buffer;
}

it("rejects external GLB resources before loading", async () => {
  const fetch = vi.spyOn(globalThis, "fetch").mockRejectedValue(new Error("unexpected request"));
  try {
    await expect(parseMesh(glb({buffers:[{uri:"../private"}]}))).rejects.toThrow(/external/i);
    await expect(parseMesh(glb({images:[{uri:"https://example.org/image.png"}]}))).rejects.toThrow(/external/i);
    expect(fetch).not.toHaveBeenCalled();
  } finally { fetch.mockRestore(); }
});

it("counts indexed triangles and exports transformed geometry", async () => {
  const root = new Group();
  root.position.x = 5;
  root.add(new Mesh(new BoxGeometry()));
  expect(counts(root)).toEqual({vertices:24, triangles:12, meshes:1});
  expect(await geometryFile(root, "obj").text()).toContain("v 5.5 ");
  expect(geometryFile(root, "stl").size).toBe(84 + 50 * 12);
});

it('keeps animation clips for mesh playback', async () => {
  const data = glb({ scenes: [{nodes:[0]}], nodes:[{}], animations:[{name:'Step', channels:[], samplers:[]}] });
  expect((await parseMesh(data)).animations.map(c => c.name)).toEqual(['Step']);
});
