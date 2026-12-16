import * as T from "three";

// Two integer texels per static splat, four per motion record (padded so
// records never cross rows). Only the draw order and time change per frame.
const vertexShader = `
  uniform highp usampler2D records;
  uniform vec2 viewportSize;
  uniform float time;
  in uint record;
  out vec2 sigma;
  out vec4 rgba;
  vec4 bytes(uint v) { return vec4(uvec4(v, v>>8u, v>>16u, v>>24u) & 255u); }
  void main() {
    int i = int(record) * TEXELS;
    int width = textureSize(records, 0).x;
    ivec2 uv0 = ivec2(i % width, i / width);
    vec4 a = uintBitsToFloat(texelFetch(records, uv0, 0));
    #ifdef MOTION
      vec4 motion = uintBitsToFloat(texelFetch(records, uv0 + ivec2(1,0), 0));
      float dt = time - motion.z;
      a.xyz += vec3(a.w, motion.xy) * dt;
    #endif
    vec3 p = (modelViewMatrix * vec4(a.xyz, 1.)).xyz;
    vec4 clip = projectionMatrix * vec4(p, 1.);
    gl_Position = vec4(2., 2., 2., 1.);
    // Off-axis centers near the eye can project to screen-sized streaks.
    // Keep a margin for splats that overlap the edge of the viewport.
    if (abs(clip.z) >= clip.w || any(greaterThan(abs(clip.xy), vec2(1.3 * clip.w)))) return;

    #ifdef MOTION
      uvec4 b = texelFetch(records, uv0 + ivec2(2,0), 0);
      vec3 s = uintBitsToFloat(b.xyz);
      rgba = bytes(b.w) / 255.;
      rgba.a *= exp(-.5 * dt * dt / max(motion.w, 1e-12));
      uint rotation = texelFetch(records, uv0 + ivec2(3,0), 0).x;
    #else
      uvec4 b = texelFetch(records, uv0 + ivec2(1,0), 0);
      vec3 s = vec3(a.w, uintBitsToFloat(b.xy));
      rgba = bytes(b.z) / 255.;
      uint rotation = b.w;
    #endif
    vec4 q = normalize(bytes(rotation) - 128.);
    float w=q.x, x=q.y, y=q.z, z=q.w;
    mat3 axes = mat3(modelViewMatrix) * mat3(
      s.x * vec3(1.-2.*(y*y+z*z), 2.*(x*y+w*z), 2.*(x*z-w*y)),
      s.y * vec3(2.*(x*y-w*z), 1.-2.*(x*x+z*z), 2.*(y*z+w*x)),
      s.z * vec3(2.*(x*z+w*y), 2.*(y*z-w*x), 1.-2.*(x*x+y*y)));

    // The perspective approximation breaks down when the splat crosses the eye.
    float depthSigma = length(vec3(axes[0].z, axes[1].z, axes[2].z));
    if (clip.w <= 3. * depthSigma) return;
    rgba.a *= smoothstep(3. * depthSigma, 6. * depthSigma, clip.w);

    // Project the three scaled axes through the perspective Jacobian.
    // Cholesky factor of the 2D covariance (+ subpixel low-pass filter).
    vec2 f = .5 * viewportSize * vec2(projectionMatrix[0][0], projectionMatrix[1][1]) / clip.w;
    vec3 u = f.x * vec3(1., 0., p.x / clip.w) * axes;
    vec3 v = f.y * vec3(0., 1., p.y / clip.w) * axes;
    float l = sqrt(dot(u,u) + .3);
    float m = dot(u,v) / l;
    float n = sqrt(max(.3, dot(v,v) + .3 - m*m));
    sigma = position.xy * 3.;
    clip.xy += 2. * clip.w * (mat2(l,m,0.,n) * sigma) / viewportSize;
    gl_Position = clip;
  }`;

const fragmentShader = `
  in vec2 sigma;
  in vec4 rgba;
  void main() {
    float r2 = dot(sigma, sigma);
    if (r2 > 9.) discard;
    gl_FragColor = vec4(rgba.rgb, rgba.a * exp(-.5*r2));
  }`;

export function splats(data: ArrayBuffer, size: T.Vector2, redraw: () => void, fail: (message: string) => void, motion = false) {
  const texels = motion ? 4 : 2;
  const stride = motion ? 13 : 8;
  const count = data.byteLength / (stride * 4);
  if (!count || !Number.isInteger(count)) throw Error(motion ? "Invalid motion.bin" : "Invalid scene.splat");
  const width = Math.min(count * texels, 4096), height = Math.ceil(count * texels / width);
  const pixels = new Uint32Array(width * height * 4);
  const words = new Uint32Array(data);
  if (motion) {
    for (let i = 0; i < count; i++) {
      for (let j = 0; j < stride; j++) pixels[i*16+j] = words[i*stride+j];
    }
  } else pixels.set(words);
  const records = new T.DataTexture(pixels, width, height, T.RGBAIntegerFormat, T.UnsignedIntType);
  records.needsUpdate = true;
  const centers = new Float32Array(count * 3);
  const floats = new Float32Array(data);
  for (let i = 0; i < count; i++) {
    for (let j = 0; j < 3; j++) centers[i*3+j] = floats[i*stride+j];
  }
  const geometry = new T.InstancedBufferGeometry();
  geometry.setAttribute("position", new T.Float32BufferAttribute([-1,-1,0, 1,-1,0, 1,1,0, -1,1,0], 3));
  geometry.setIndex([0,1,2, 0,2,3]);
  const order = new T.InstancedBufferAttribute(new Uint32Array(count), 1).setUsage(T.DynamicDrawUsage);
  geometry.setAttribute("record", order);
  geometry.instanceCount = 0;
  const material = new T.ShaderMaterial({
    defines: { TEXELS: texels, MOTION: motion },
    uniforms: { time: { value: 0 }, records: { value: records }, viewportSize: { value: size } },
    vertexShader, fragmentShader, transparent: true, depthWrite: false,
  });
  const object = new T.Mesh(geometry, material);
  object.frustumCulled = false;
  const worker = new Worker(new URL("./sort.worker.ts", import.meta.url), { type: "module" });
  const direction = new T.Vector3();
  let busy = false, sortedTime: number | undefined;
  worker.onerror = () => fail(motion ? "Could not sort motion.bin." : "Could not sort the scene. Try Point cloud.");
  worker.onmessage = ({ data }) => {
    order.array.set(data);
    order.needsUpdate = true;
    // Only one sort is in flight. Keep the prior time until its replacement order is ready.
    if (sortedTime !== undefined) material.uniforms.time.value = sortedTime;
    geometry.instanceCount = count;
    busy = false;
    redraw();
  };
  return {
    object, centers,
    update(camera: T.Camera, time: number) {
      if (busy || ((!motion || time === sortedTime) && direction.distanceToSquared(camera.getWorldDirection(new T.Vector3())) < 1e-8)) return;
      if (!direction.lengthSq()) {
        const source = motion ? floats : centers;
        worker.postMessage(source, [source.buffer]);
      }
      sortedTime = motion ? time : undefined;
      busy = true;
      worker.postMessage({ direction: camera.getWorldDirection(direction).toArray(), time: sortedTime });
    },
    dispose() { worker.terminate(); records.dispose(); geometry.dispose(); material.dispose(); },
  };
}
