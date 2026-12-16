// Translation adds the same depth to every center. Re-sort on rotation or a change in time.
export function depthOrder(xyz: Float32Array, [x, y, z]: number[], time?: number) {
  // Static centers are packed xyz. Motion uses the original 52-byte records.
  const stride = time === undefined ? 3 : 13;
  const depth = new Float32Array(xyz.length / stride);
  const key = new Uint32Array(depth.buffer);
  let order = new Uint32Array(depth.length), temp = new Uint32Array(depth.length);
  for (let i = 0; i < depth.length; i++) {
    const j = i * stride;
    let d = xyz[j]*x + xyz[j+1]*y + xyz[j+2]*z;
    if (time !== undefined) d += (time - xyz[j+6]) * (xyz[j+3]*x + xyz[j+4]*y + xyz[j+5]*z);
    depth[i] = d;
    // Map float bits to unsigned keys in descending depth order.
    key[i] = key[i] & 0x80000000 ? key[i] : key[i] ^ 0x7fffffff;
    order[i] = i;
  }
  // Two stable radix passes keep close surfaces distinct even with far outliers.
  const counts = new Uint32Array(65536);
  for (const shift of [0, 16]) {
    counts.fill(0);
    for (let i = 0; i < key.length; i++) counts[(key[i] >>> shift) & 65535]++;
    for (let i = 1; i < counts.length; i++) counts[i] += counts[i-1];
    for (let i = order.length - 1; i >= 0; i--) temp[--counts[(key[order[i]] >>> shift) & 65535]] = order[i];
    [order, temp] = [temp, order];
  }
  return order;
}
