import type { Kind } from "./types";

export const categories = ["Image", "Video", "3D", "Music", "Audio", "Speech", "Segmentation"] as const;

export interface Family {
  category: typeof categories[number];
  id: string;
  name: string;
  tasks: { kind: Kind; label: string }[];
}

const SEPARATOR = " · ";

/** Kind titles are "Family · task". A title without the family's name is its own task label. */
export function families(kinds: Kind[]): Family[] {
  const out: Family[] = [];
  for (const kind of kinds) {
    const hunyuan = kind.id.startsWith("hunyuan3d.");
    const speech = kind.form === "speech";
    const title = speech ? kind.title.replace(/^Speech · /, "") : kind.title;
    const model = title.split(SEPARATOR)[0];
    const size = speech ? /^VibeVoice (1\.5B|7B)$/.exec(model)?.[1] : undefined;
    const name = hunyuan ? "Hunyuan3D 2.1" : size ? "VibeVoice" : model;
    const category = kind.output === "mesh" || kind.output === "scene" ? "3D" : speech ? "Speech" : kind.form === "sam3" ? "Segmentation" :
      kind.output === "video" ? "Video" : kind.form === "ace" ? "Music" : kind.output === "audio" ? "Audio" : "Image";
    const id = hunyuan ? "3D:hunyuan3d" : speech ? `speech:${name}` : `${category}:${kind.form}`;
    let family = out.find((f) => f.id === id);
    if (!family) out.push(family = { id, category, name, tasks: [] });
    const prefix = family.name + SEPARATOR;
    const rest = hunyuan ? kind.id.slice("hunyuan3d.".length) : size ?? (title.startsWith(prefix) ? title.slice(prefix.length) : title);
    family.tasks.push({ kind, label: rest.charAt(0).toUpperCase() + rest.slice(1) });
  }
  return out;
}

/** The task to show after a switch to another family: the same task if it has one, else its first available task. */
export function taskIn(family: Family, label?: string): Kind {
  return (family.tasks.find((t) => t.label === label && t.kind.available) ?? family.tasks.find((t) => t.kind.available) ?? family.tasks[0]).kind;
}
