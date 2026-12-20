import * as T from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

export type Shape = 'Plane' | 'Sphere' | 'Box';

function geometry(shape: Shape) {
  if (shape === 'Sphere') return new T.SphereGeometry(1, 192, 128);
  if (shape === 'Box') return new T.BoxGeometry(1.35, 1.35, 1.35, 96, 96, 96);
  return new T.PlaneGeometry(2, 2, 256, 256);
}

export function viewer(canvas: HTMLCanvasElement, images: HTMLImageElement[]) {
  const renderer = new T.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setClearColor(0x191e27);
  const textures = images.map(image => {
    const texture = new T.Texture(image);
    texture.wrapS = texture.wrapT = T.RepeatWrapping;
    texture.needsUpdate = true;
    return texture;
  });
  const [map, normalMap, displacementMap, roughnessMap, aoMap] = textures;
  map.colorSpace = T.SRGBColorSpace;
  const material = new T.MeshStandardMaterial({ map, normalMap, displacementMap, roughnessMap, aoMap, side: T.DoubleSide });
  let shape: Shape = 'Plane';
  const mesh = new T.Mesh<T.BufferGeometry>(geometry(shape), material);
  const light = new T.DirectionalLight(0xffffff, 3);
  const scene = new T.Scene();
  scene.add(mesh, light, new T.AmbientLight(0xffffff, 0.85));
  const camera = new T.PerspectiveCamera(40, 1, 0.01, 100);
  camera.position.z = 3.25;
  const controls = new OrbitControls(camera, canvas);
  controls.enablePan = false;
  controls.minDistance = 1.4;
  controls.maxDistance = 10;
  const draw = () => renderer.render(scene, camera);
  controls.addEventListener('change', draw);
  const observer = new ResizeObserver(() => {
    const { clientWidth: w, clientHeight: h } = canvas;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.zoom = controls.zoom0 = Math.min(camera.aspect, 1);
    camera.updateProjectionMatrix();
    draw();
  });
  observer.observe(canvas);

  return {
    update(next: Shape, direction: number, repeats: number, normal: number, height: number) {
      if (shape !== next) {
        shape = next;
        mesh.geometry.dispose();
        mesh.geometry = geometry(shape);
        mesh.rotation.set(shape === 'Box' ? 0.35 : 0, shape === 'Box' ? -0.55 : 0, 0);
        controls.reset();
      }
      const angle = T.MathUtils.degToRad(direction);
      light.position.set(Math.cos(angle), Math.sin(angle), 0.7);
      for (const texture of textures) texture.repeat.setScalar(repeats);
      material.normalScale.setScalar(normal);
      material.displacementScale = height;
      material.displacementBias = -height / 2;
      draw();
    },
    reset: () => controls.reset(),
    dispose() {
      observer.disconnect();
      controls.dispose();
      mesh.geometry.dispose();
      material.dispose();
      for (const texture of textures) texture.dispose();
      renderer.dispose();
    },
  };
}
