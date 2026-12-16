// Keep this prompt contract in step with backend/internal/enhancer/moss.go.
export type Canvas = { width: number; height: number };
export type Box = [number, number, number, number]; // left, top, right, bottom in pixels
export const labels = ["object", "character", "text"] as const;
export type LayoutItem = {
  label: typeof labels[number]; caption: string; bbox: Box; text?: string;
  tags?: string[]; palette?: string[];
};
export type Layout = {
  summary: { caption: string; meta?: string[]; canvas?: "single" | "multi_panel" | "collage"; palette?: string[] };
  items: LayoutItem[];
};

export function validDimension(n: unknown): n is number {
  return typeof n === "number" && n >= 512 && n <= 2048 && n % 16 === 0;
}

function fields(value: unknown, required: string[], optional: string[], at: string): asserts value is Record<string, unknown> {
  if (value === null || typeof value !== "object" || Array.isArray(value)) throw new Error(`${at} must be an object.`);
  for (const key of Object.keys(value)) {
    if (!required.includes(key) && !optional.includes(key)) throw new Error(`${at} has an unsupported field: ${key}.`);
  }
  for (const key of required) if (!Object.hasOwn(value, key)) throw new Error(`${at} is missing ${key}.`);
}

const nonempty = (value: unknown) => typeof value === "string" && /\P{White_Space}/u.test(value);
function strings(value: Record<string, unknown>, keys: string[], at: string) {
  for (const key of keys) {
    if (!Object.hasOwn(value, key)) continue;
    const list = value[key];
    if (!Array.isArray(list) || !list.every(nonempty)) throw new Error(`${at} ${key} must be a list of nonempty strings.`);
  }
}

// JSON.parse checks syntax, but loses duplicate keys and the spelling of numbers.
// Walk its already-valid tokens to reject ambiguous imports and non-integer canvas tokens.
function parseDraft(raw: string): unknown {
  let value: unknown;
  try { value = JSON.parse(raw); } catch { throw new Error("The existing prompt is not valid JSON."); }
  const tokens = raw.matchAll(/"(?:[^"\\]|\\[\s\S])*"|[{}\[\],:]|[^\s"{}\[\],:]+/g);
  const next = () => tokens.next().value?.[0];
  function check(token: string | undefined, depth: number) {
    if (depth > 64) throw new Error("The existing prompt has too many nested JSON levels.");
    if (token === "{") {
      const keys = new Set<string>();
      for (let keyToken = next(); keyToken !== "}"; keyToken = next()) {
        const key: string = JSON.parse(keyToken!);
        if (keys.has(key)) throw new Error(`The existing prompt has a duplicate JSON key: ${key}.`);
        keys.add(key);
        next(); // colon
        const field = next();
        if (depth === 0 && (key === "width" || key === "height") && !/^\d+$/.test(field ?? "")) {
          throw new Error(`Layout ${key} must be an integer.`);
        }
        check(field, depth + 1);
        if (next() === "}") break;
      }
    } else if (token === "[") {
      for (let entry = next(); entry !== "]"; entry = next()) {
        check(entry, depth + 1);
        if (next() === "]") break;
      }
    }
  }
  check(next(), 0);
  return value;
}

export function validBox(box: unknown, { width, height }: Canvas): box is Box {
  if (!Array.isArray(box) || box.length !== 4 || !box.every(Number.isFinite)) return false;
  const [left, top, right, bottom] = box;
  return 0 <= left && left < right && right <= width && 0 <= top && top < bottom && bottom <= height;
}

function centeredBox(box: Box, { width, height }: Canvas, at: string): Box {
  // Go rounds the binary float to 9 decimal places before rounding outwards.
  const [left, top, right, bottom] = box.map((n) => Number(n.toFixed(9)));
  const result: Box = [Math.floor(top) - height / 2, Math.floor(left) - width / 2,
    Math.ceil(bottom) - height / 2, Math.ceil(right) - width / 2];
  if (result[0] >= result[2] || result[1] >= result[3]) throw new Error(`${at} is too small at export precision.`);
  return result;
}

export function openLayout(prompt: string, canvas: Canvas): Layout {
  const start = prompt.trimStart();
  // Treat object drafts as structured, like prepareMoss. Reject common wrappers
  // around layout JSON rather than nesting an unsupported layout in a caption.
  if (/^(?:```\s*json\b|```\s*[{\[]|\[\s*[{\]])/i.test(start)) {
    throw new Error("Use one MOSS JSON object without an array or code fence.");
  }
  if (!start.startsWith("{")) return { summary: { caption: prompt }, items: [] };
  const root = parseDraft(start);
  fields(root, [], ["caption", "summary", "items", "bbox_coord_space", "bbox_format", "width", "height"], "Prompt");
  if (Object.hasOwn(root, "caption")) {
    fields(root, ["caption"], [], "Caption draft");
    if (!nonempty(root.caption)) throw new Error("Caption must be nonempty text.");
    return { summary: { caption: root.caption as string }, items: [] };
  }

  const centered = root.bbox_coord_space === "abs_centralized";
  const required = ["summary", "items", "bbox_coord_space", "bbox_format"];
  if (!centered) required.push("width", "height");
  fields(root, required, [], "Layout");
  if (centered ? root.bbox_format !== "yxyx" : root.bbox_coord_space !== "abs" || root.bbox_format !== "xyxy") {
    throw new Error("Layout coordinates must use abs/xyxy or abs_centralized/yxyx.");
  }
  const { width, height } = canvas;
  if (!centered && (root.width !== width || root.height !== height)) {
    throw new Error(`The layout canvas (${root.width} × ${root.height}) does not match the current canvas (${width} × ${height}). No rescaling was done.`);
  }
  const { summary, items } = root;
  fields(summary, ["caption"], ["meta", "canvas", "palette"], "Summary");
  if (!nonempty(summary.caption)) throw new Error("Scene caption must be nonempty text.");
  if (Object.hasOwn(summary, "canvas") && !["single", "multi_panel", "collage"].some((value) => value === summary.canvas)) {
    throw new Error("Summary canvas must be single, multi_panel or collage.");
  }
  strings(summary, ["meta", "palette"], "Summary");
  if (!Array.isArray(items) || !items.length) throw new Error("A layout must contain at least one box in a flat items array.");
  return { summary: summary as Layout["summary"], items: items.map((item: unknown, index) => {
    const at = `Box ${index + 1}`;
    fields(item, ["label", "caption", "bbox"], ["text", "tags", "palette"], at);
    if (!labels.some((label) => label === item.label)) throw new Error(`${at} must be an object, character or text box.`);
    strings(item, ["tags", "palette"], at);
    let bbox = item.bbox;
    if (centered) {
      if (!Array.isArray(bbox) || bbox.length !== 4 || !bbox.every(Number.isInteger)) throw new Error(`${at} must have four integer centered edges.`);
      const [top, left, bottom, right] = bbox;
      bbox = [left + width / 2, top + height / 2, right + width / 2, bottom + height / 2];
    }
    checkItem({ ...item, bbox }, canvas, at);
    return { ...item, bbox } as LayoutItem;
  }) };
}

function checkItem(item: { caption?: unknown; label?: unknown; text?: unknown; bbox?: unknown }, canvas: Canvas, at: string): Box {
  if (!nonempty(item.caption)) throw new Error(`${at}: enter a box caption.`);
  if ((item.label === "text" || Object.hasOwn(item, "text")) && !nonempty(item.text)) throw new Error(`${at}: enter the exact text.`);
  if (!validBox(item.bbox, canvas)) throw new Error(`${at}: enter four edges with positive area inside the ${canvas.width} × ${canvas.height} canvas.`);
  return centeredBox(item.bbox, canvas, at);
}

export type EditItem = Omit<LayoutItem, "bbox"> & { bbox: Array<number | undefined> };

export function compileLayout(summary: Layout["summary"], items: EditItem[], canvas: Canvas): string {
  if (!nonempty(summary.caption)) throw new Error("Enter a scene caption.");
  if (!items.length) throw new Error("Add at least one box to apply a layout.");
  const prompt = JSON.stringify({ bbox_coord_space: "abs_centralized", bbox_format: "yxyx", summary,
    items: items.map((item, i) => ({ ...item, bbox: checkItem(item, canvas, `Box ${i + 1}`) })) })
    .replace(/\u2028/g, "\\u2028").replace(/\u2029/g, "\\u2029");
  if ([...prompt].length > 16000) throw new Error("The layout exceeds 16,000 characters. Shorten the captions or text.");
  return prompt;
}
