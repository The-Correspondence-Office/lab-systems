import * as T from "three";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OBJExporter } from "three/addons/exporters/OBJExporter.js";
import { STLExporter } from "three/addons/exporters/STLExporter.js";

export async function parseMesh(data: ArrayBuffer) {
  if (data.byteLength < 20 || new DataView(data).getUint32(0, true) !== 0x46546c67) throw Error("Expected a GLB file.");
  // Only embedded buffer views. Three creates local object URLs for their textures.
  const manager = new T.LoadingManager().setURLModifier(url => {
    if (!url.startsWith("blob:")) throw Error("External resources are not allowed.");
    return url;
  });
  const loader = new GLTFLoader(manager).register(({ json }) => {
    for (const resource of [...(json.buffers ?? []), ...(json.images ?? [])]) {
      if (resource.uri !== undefined) throw Error("External resources are not allowed. Use a self-contained GLB.");
    }
    return { name: "embeddedOnly" };
  });
  const { scene, animations } = await loader.parseAsync(data, "");
  scene.animations = animations;
  return scene;
}

export function counts(root: T.Object3D) {
  let vertices = 0, triangles = 0, meshes = 0;
  root.traverse(node => {
    if (!(node instanceof T.Mesh)) return;
    meshes++;
    const n = node.geometry.attributes.position.count;
    vertices += n;
    triangles += (node.geometry.index?.count ?? n) / 3;
  });
  return { vertices, triangles, meshes };
}

export function geometryFile(root: T.Object3D, format: "obj" | "stl") {
  // Keep world coordinates, omit the viewer, material references and user-supplied names.
  root.updateMatrixWorld(true);
  const geometry = new T.Group();
  root.traverse(node => {
    if (!(node instanceof T.Mesh)) return;
    const copy = new T.Mesh(node.geometry);
    copy.matrixAutoUpdate = false;
    copy.matrix.copy(node.matrixWorld);
    geometry.add(copy);
  });
  geometry.updateMatrixWorld(true);
  return format === "obj" ? new Blob([new OBJExporter().parse(geometry)], { type: "model/obj" })
    : new Blob([new STLExporter().parse(geometry, { binary: true })], { type: "model/stl" });
}

export type Mode = "Material" | "Solid" | "Wireframe" | "Normals" | "Base color" | "Roughness" | "Metalness" | "Normal map";

function inspect(mode: Mode, source: T.Material) {
  const side = T.DoubleSide;
  if (mode === "Solid") return new T.MeshStandardMaterial({ color: 0xcad5df, side });
  if (mode === "Wireframe") return new T.MeshBasicMaterial({ wireframe: true, color: 0x99dfff });
  if (mode === "Normals") return new T.MeshNormalMaterial({ side });
  const pbr = source as T.MeshStandardMaterial;
  if (mode === "Base color") return new T.MeshBasicMaterial({ side, color: pbr.color, map: pbr.map, vertexColors: source.vertexColors });
  if (mode === "Normal map") return new T.MeshBasicMaterial({ side, map: pbr.normalMap ?? null, color: pbr.normalMap ? 0xffffff : 0x8080ff });
  // glTF packs linear roughness in green and metalness in blue, scaled by the material factor.
  const rough = mode === "Roughness";
  const map = rough ? pbr.roughnessMap : pbr.metalnessMap;
  const factor = rough ? pbr.roughness ?? 1 : pbr.metalness ?? 0;
  const material = new T.MeshBasicMaterial({ side, map: map ?? null, color: new T.Color().setScalar(factor) });
  if (map) {
    material.customProgramCacheKey = () => mode;
    material.onBeforeCompile = shader => {
      shader.fragmentShader = shader.fragmentShader.replace("#include <map_fragment>",
        `diffuseColor.rgb *= texture2D(map, vMapUv).${rough ? "g" : "b"};`);
    };
  }
  return material;
}

export function release(root: T.Object3D) {
  const textures = new Set<T.Texture>();
  const skeletons = new Set<T.Skeleton>();
  root.traverse(node => {
    if (!(node instanceof T.Mesh || node instanceof T.Line || node instanceof T.Points)) return;
    if (node instanceof T.SkinnedMesh) skeletons.add(node.skeleton);
    node.geometry.dispose();
    for (const material of [node.material].flat()) {
      for (const value of Object.values(material)) if (value instanceof T.Texture) textures.add(value);
      material.dispose();
    }
  });
  for (const skeleton of skeletons) skeleton.dispose();
  for (const texture of textures) {
    texture.dispose();
    if (typeof ImageBitmap !== "undefined" && texture.image instanceof ImageBitmap) texture.image.close();
  }
}

function studio(canvas: HTMLCanvasElement) {
  const renderer = new T.WebGLRenderer({ canvas, antialias: true });
  renderer.setClearColor(0x191e27);
  const scene = new T.Scene();
  // Metals need a scene to reflect, even with direct lights.
  const room = new RoomEnvironment();
  const generator = new T.PMREMGenerator(renderer);
  const reflections = generator.fromScene(room, 0.16);
  scene.environment = reflections.texture;
  room.dispose();
  generator.dispose();
  const sky = new T.HemisphereLight(0xffffff, 0x787d98);
  const key = new T.DirectionalLight();
  key.position.set(3, 4, 5);
  scene.add(sky, key);
  function light(level: number) {
    scene.environmentIntensity = 0.7 * level;
    sky.intensity = 0.15 * level;
    key.intensity = 0.9 * level;
  }
  light(1);
  return { scene, renderer, light, reflections };
}

function frame(root: T.Group) {
  const bounds = new T.Box3().setFromObject(root, true).getBoundingSphere(new T.Sphere());
  const r = bounds.radius;
  const stats = counts(root);
  if (!stats.meshes || !Number.isFinite(r) || r <= 0) throw Error("No visible geometry in this GLB.");
  const camera = new T.PerspectiveCamera(40, 1, r / 1000, r * 200);
  function position() {
    const distance = r * 3.3 / Math.min(camera.aspect, 1);
    camera.position.copy(bounds.center).add(new T.Vector3(0.35, 0.2, 1).normalize().multiplyScalar(distance));
    camera.lookAt(bounds.center);
  }
  return { bounds, stats, camera, position };
}

// One offscreen context for all tiles. Keep only the JPEG after each render.
let still: ReturnType<typeof studio> | undefined;
export async function meshStill(url: string, signal: AbortSignal) {
  const response = await fetch(url, { signal, mode: "same-origin", redirect: "error" });
  if (!response.ok) throw Error("Could not load this GLB.");
  const root = await parseMesh(await response.arrayBuffer());
  try {
    const { camera, position } = frame(root);
    position();
    // A plain shape has no texture. Use a matte surface to show its contours.
    root.traverse(node => {
      if (node instanceof T.Mesh && node.material instanceof T.MeshStandardMaterial && !node.material.map) {
        node.material.color.multiplyScalar(0.55);
      }
    });
    still ??= studio(document.createElement("canvas"));
    const { renderer, scene } = still;
    renderer.setSize(320, 320, false);
    scene.add(root);
    renderer.render(scene, camera);
    return renderer.domElement.toDataURL("image/jpeg", 0.9);
  } finally {
    still?.renderer.renderLists.dispose();
    root.removeFromParent();
    release(root);
  }
}

export function viewer(canvas: HTMLCanvasElement, root: T.Group) {
  const { bounds, stats, camera, position } = frame(root);
  const { renderer, scene, light, reflections } = studio(canvas);
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  scene.add(root);
  const controls = new OrbitControls(camera, canvas);
  controls.maxDistance = bounds.radius * 100;
  const originals = new Map<T.Mesh, T.Material | T.Material[]>();
  root.traverse(node => {
    if (node instanceof T.Mesh) originals.set(node, node.material);
    if (node instanceof T.SkinnedMesh) node.frustumCulled = false;
  });
  const overrides = new Map<T.Material, T.Material>();
  function restore() {
    originals.forEach((material, mesh) => mesh.material = material);
    overrides.forEach(material => material.dispose());
    overrides.clear();
  }
  const render = () => renderer.render(scene, camera);
  const mixer = new T.AnimationMixer(root);
  const clip = root.animations[0];
  if (clip) mixer.clipAction(clip).play();
  let tick = 0, previous = 0;
  function play(enabled: boolean) {
    cancelAnimationFrame(tick);
    if (!enabled || !clip) return;
    previous = performance.now();
    function update(now: number) {
      mixer.update(Math.max(0, now - previous) / 1000);
      previous = now;
      render();
      tick = requestAnimationFrame(update);
    }
    tick = requestAnimationFrame(update);
  }
  function reset() {
    controls.target.copy(bounds.center);
    position();
    controls.update();
    render();
  }
  let framed = false;
  function resize() {
    const { clientWidth: w, clientHeight: h } = canvas;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    if (framed) render();
    else { reset(); framed = true; }
  }
  const observer = new ResizeObserver(resize);
  observer.observe(canvas);
  controls.addEventListener("change", render);
  return {
    stats, reset, play, animated: !!clip,
    rotate(angle: number) { controls.rotateLeft(angle); controls.update(); },
    light(level: number) { light(level); render(); },
    mode(mode: Mode) {
      restore();
      function replace(source: T.Material) {
        if (!overrides.has(source)) overrides.set(source, inspect(mode, source));
        return overrides.get(source)!;
      }
      if (mode !== "Material") originals.forEach((mat, mesh) => mesh.material = Array.isArray(mat) ? mat.map(replace) : replace(mat));
      render();
    },
    export: (format: "obj" | "stl") => geometryFile(root, format),
    dispose() {
      play(false);
      mixer.uncacheRoot(root);
      observer.disconnect();
      controls.dispose();
      restore();
      release(root);
      reflections.dispose();
      renderer.dispose();
    },
  };
}
