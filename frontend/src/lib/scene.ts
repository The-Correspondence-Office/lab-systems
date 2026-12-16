import * as T from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { splats } from "./splats";

export interface Frame {
  c2w: number[][];
  intrinsics: number[][];
  width: number;
  height: number;
}

// OpenCV looks along +Z with Y down. Three looks along -Z with Y up.
export function pose(frame: Frame) {
  return new T.Matrix4().fromArray(frame.c2w.flat()).transpose().scale(new T.Vector3(1,-1,-1));
}

export function project(camera: T.PerspectiveCamera, frame: Frame, width: number, height: number) {
  const { width: w, height: h, intrinsics: [[fx,,cx],[,fy,cy]] } = frame;
  const scale = Math.min(width / w, height / h);
  const left = (w - width / scale) / 2 - cx;
  const top = cy - (h - height / scale) / 2;
  const { near, far } = camera;
  camera.projectionMatrix.makePerspective(left * near / fx, (left + width / scale) * near / fx,
    top * near / fy, (top - height / scale) * near / fy, near, far);
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
  camera.fov = T.MathUtils.radToDeg(2 * Math.atan(height / (2 * scale * fy)));
}

function frustums(frames: Frame[]) {
  const vertices: T.Vector3[] = [];
  for (const frame of frames) {
    const { width, height, intrinsics: [[fx,,cx],[,fy,cy]] } = frame;
    const origin = new T.Vector3();
    const matrix = pose(frame);
    const corners = [[0,0],[width,0],[width,height],[0,height]].map(([x,y]) =>
      new T.Vector3((x-cx)/fx, (cy-y)/fy, -1).multiplyScalar(.05).applyMatrix4(matrix));
    origin.setFromMatrixPosition(matrix);
    corners.forEach((p,i) => vertices.push(origin, p, p, corners[(i+1)%4]));
  }
  const lines = new T.LineSegments(new T.BufferGeometry().setFromPoints(vertices),
    new T.LineBasicMaterial({ color: 0x58edff, depthTest: false, transparent: true }));
  lines.renderOrder = 1;
  return lines;
}

function points(data: ArrayBuffer) {
  // WorldMirror writes packed little-endian XYZ floats and three sRGB bytes.
  const header = new TextDecoder().decode(data.slice(0, 1024)).split("end_header\n")[0] + "end_header\n";
  const count = Number(header.match(/element vertex (\d+)/)?.[1]);
  if (!count || header.length + count * 15 !== data.byteLength) throw Error("Invalid point cloud.");
  const view = new DataView(data, header.length);
  const xyz = new Float32Array(count * 3), rgb = new Float32Array(count * 3);
  const linear = Float32Array.from({ length: 256 }, (_, i) => new T.Color().setRGB(i/255, 0, 0, T.SRGBColorSpace).r);
  for (let i = 0; i < count; i++) {
    for (let j = 0; j < 3; j++) {
      xyz[3*i+j] = view.getFloat32(i*15 + j*4, true);
      rgb[3*i+j] = linear[view.getUint8(i*15 + 12+j)];
    }
  }
  const geometry = new T.BufferGeometry();
  geometry.setAttribute("position", new T.BufferAttribute(xyz, 3));
  geometry.setAttribute("color", new T.BufferAttribute(rgb, 3));
  const material = new T.PointsMaterial({ vertexColors: true, size: 2, sizeAttenuation: false });
  const object = new T.Points(geometry, material);
  return { object, centers: geometry.getAttribute("position").array,
    dispose() { geometry.dispose(); material.dispose(); } };
}

export function viewer(canvas: HTMLCanvasElement, frames: Frame[], fail: (message: string) => void) {
  const first = frames[0];
  const initial = pose(first);
  const scene = new T.Scene();
  const camera = new T.PerspectiveCamera();
  camera.up.setFromMatrixColumn(initial, 1).normalize();
  const size = new T.Vector2();
  const renderer = new T.WebGLRenderer({ canvas });
  renderer.setClearColor(0x101115);
  const orbit = new OrbitControls(camera, canvas);
  const events = new AbortController();
  const keys = new Set<string>();
  let cloud: ReturnType<typeof points | typeof splats> | undefined;
  let overlay = frustums(frames);
  scene.add(overlay);
  let seconds = 0, distance = 1, pending = 0, last = 0;

  function redraw() {
    if (!pending) pending = requestAnimationFrame(draw);
  }
  function draw(time: number) {
    pending = 0;
    if (keys.size) {
      const axis = (a: string, b: string) => Number(keys.has(a)) - Number(keys.has(b));
      const step = distance * Math.min(.05, (time - last) / 1000);
      camera.translateX(axis("d", "a") * step);
      camera.translateY(axis("e", "q") * step);
      camera.translateZ(axis("s", "w") * step);
      redraw();
    }
    last = time;
    if (cloud && "update" in cloud) cloud.update(camera, seconds);
    renderer.render(scene, camera);
  }
  function resize() {
    const { clientWidth: w, clientHeight: h } = canvas;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    size.set(w, h);
    project(camera, first, w, h);
    redraw();
  }
  function target() {
    camera.getWorldDirection(orbit.target).multiplyScalar(distance).add(camera.position);
  }
  function reset() {
    camera.position.setFromMatrixPosition(initial);
    camera.quaternion.setFromRotationMatrix(initial);
    target();
    orbit.update();
    redraw();
  }
  const observer = new ResizeObserver(resize);
  observer.observe(canvas);
  orbit.addEventListener("change", redraw);
  const opts = { signal: events.signal };
  canvas.addEventListener("pointerdown", e => {
    canvas.focus({ preventScroll: true });
    if (!orbit.enabled) canvas.setPointerCapture(e.pointerId);
  }, opts);
  canvas.addEventListener("pointermove", e => {
    if (orbit.enabled || !e.buttons) return;
    camera.rotateOnWorldAxis(camera.up, -e.movementX * .004);
    camera.rotateX(-e.movementY * .004);
    redraw();
  }, opts);
  canvas.addEventListener("keydown", e => {
    if (orbit.enabled || e.ctrlKey || e.metaKey || !/^[wasdqe]$/i.test(e.key)) return;
    keys.add(e.key.toLowerCase());
    redraw();
  }, opts);
  canvas.addEventListener("keyup", e => keys.delete(e.key.toLowerCase()), opts);
  canvas.addEventListener("blur", () => keys.clear(), opts);
  window.addEventListener("blur", () => keys.clear(), opts);
  resize();
  return {
    seek(time: number) { seconds = time; redraw(); },
    load(data: ArrayBuffer, gaussian: boolean, motion = false) {
      const next = gaussian ? splats(data, size, redraw, fail, motion) : points(data);
      if (cloud) {
        scene.remove(cloud.object);
        cloud.dispose();
      } else {
        // Use median positive camera depth, not the bounds of distant outliers.
        const depths: number[] = [];
        const worldToCamera = initial.clone().invert();
        const v = new T.Vector3();
        const stride = 3 * Math.max(1, Math.floor(next.centers.length / 30000));
        for (let i = 0; i < next.centers.length; i += stride) {
          v.fromArray(next.centers, i).applyMatrix4(worldToCamera);
          if (v.z < 0) depths.push(-v.z);
        }
        distance = depths.sort((a,b) => a-b)[Math.floor(depths.length/2)] || 1;
        camera.near = distance / 1000;
        camera.far = distance * 1000;
        resize();
        reset();
      }
      cloud = next;
      scene.add(next.object);
      redraw();
    },
    cameras(show: boolean) { overlay.visible = show; redraw(); },
    fly(enabled: boolean) {
      orbit.enabled = !enabled;
      if (enabled) canvas.focus({ preventScroll: true });
      else { keys.clear(); target(); }
    },
    reset,
    dispose() {
      events.abort(); observer.disconnect(); orbit.dispose(); cancelAnimationFrame(pending);
      cloud?.dispose(); overlay.geometry.dispose(); overlay.material.dispose(); renderer.dispose();
    },
  };
}
