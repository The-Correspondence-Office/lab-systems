import { expect, it, vi } from "vitest";
import { PerspectiveCamera, Vector2, Vector3 } from "three";
import { pose, project } from "./scene";
import { splats } from "./splats";
import { depthOrder } from "./depthOrder";

it("projects OpenCV world points at their source pixels including an off-center principal point", () => {
  const frame = { width: 640, height: 480, intrinsics: [[400,0,300],[0,420,200],[0,0,1]],
    c2w: [[0,0,1,5],[0,1,0,1],[-1,0,0,0],[0,0,0,1]] };
  const camera = new PerspectiveCamera();
  camera.applyMatrix4(pose(frame));
  camera.updateMatrixWorld();
  project(camera, frame, 640, 480);
  const p = new Vector3(7, 1.5, -1).project(camera);
  expect((1 + p.x) * 320).toBeCloseTo(500);
  expect((1 - p.y) * 240).toBeCloseTo(305);
});

it("orders translucent splats back to front as the camera turns", () => {
  const xyz = new Float32Array([0,0,3, 0,0,1, 0,0,5]);
  expect([...depthOrder(xyz, [0,0,1])]).toEqual([2,0,1]);
  expect([...depthOrder(xyz, [0,0,-1])]).toEqual([1,0,2]);
});

it("keeps close splats in order even with a distant outlier", () => {
  const xyz = new Float32Array([0,0,1, 0,0,1.01, 0,0,1e6, 0,0,-10]);
  expect([...depthOrder(xyz, [0,0,1])]).toEqual([2,1,0,3]);
});

it("reorders motion records when centers cross, relative to each center time", () => {
  const motion = new Float32Array(26);
  motion.set([0,0,2, 0,0,2, 4,1]);
  motion.set([0,0,3, 0,0,0, 4,1], 13);
  expect([...depthOrder(motion, [0,0,1], 4)]).toEqual([1,0]);
  expect([...depthOrder(motion, [0,0,1], 5)]).toEqual([0,1]);
});

it("advances shader time only with the corresponding sorted order", () => {
  const worker = { postMessage: vi.fn(), terminate() {}, onmessage: null as null | ((e: { data: Uint32Array }) => void) };
  vi.stubGlobal("Worker", class { constructor() { return worker; } });
  try {
    const cloud = splats(new ArrayBuffer(52), new Vector2(), vi.fn(), vi.fn(), true);
    const camera = new PerspectiveCamera();
    cloud.update(camera, 2);
    cloud.update(camera, 3);
    worker.onmessage!({ data: new Uint32Array([0]) });
    cloud.update(camera, 3);
    expect(cloud.object.material.uniforms.time.value).toBe(2);
    worker.onmessage!({ data: new Uint32Array([0]) });
    expect(cloud.object.material.uniforms.time.value).toBe(3);
    cloud.dispose();
  } finally { vi.unstubAllGlobals(); }
});
