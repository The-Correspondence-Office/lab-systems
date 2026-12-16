import { depthOrder } from "./depthOrder";

let centers: Float32Array;
self.onmessage = ({ data }) => {
  if (data instanceof Float32Array) centers = data;
  else {
    const order = depthOrder(centers, data.direction, data.time);
    self.postMessage(order, { transfer: [order.buffer] });
  }
};
