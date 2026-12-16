import { expect, it } from "vitest";
import { families, taskIn } from "./families";
import type { Kind } from "./types";

const kind = (id: string, title: string, available = true): Kind => ({ id, title, form: id.split(".")[0], params: {}, inputs: [],
  output: "image", max_runtime_s: 1, worker: "w", available, reason: available ? null : "off" });

it("splits kind titles into a family and its tasks", () => {
  const out = families([kind("qwen.t2i", "Qwen · text to image"), kind("krea.t2i", "Krea 2 · text to image"),
    kind("qwen.edit", "Qwen · edit"), kind("qwen.classic", "Upscale · classic pixel model"), kind("mock.one", "Mock")]);
  expect(out.map((f) => [f.name, f.tasks.map((t) => t.label)])).toEqual([
    ["Qwen", ["Text to image", "Edit", "Upscale · classic pixel model"]],
    ["Krea 2", ["Text to image"]],
    ["Mock", ["Mock"]],
  ]);
});

it("keeps the task across a family switch when the new family can run it", () => {
  const [qwen, flux] = families([kind("qwen.t2i", "Qwen · text to image"), kind("qwen.edit", "Qwen · edit"),
    kind("flux3.t2i", "FLUX 3 Klein · text to image", false), kind("flux3.edit", "FLUX 3 Klein · edit")]);
  expect(taskIn(qwen, "Edit").id).toBe("qwen.edit");
  expect(taskIn(flux, "Text to image").id).toBe("flux3.edit"); // unavailable: the first task that can run
  expect(taskIn(qwen, "Image to video").id).toBe("qwen.t2i");
});

it('groups speech modes by model and keeps audio editing out of Music', () => {
  const modes = ['design', 'clone'].map(name => ({ ...kind(`qwen3tts.${name}`, `Speech · Qwen3-TTS · ${name}`), form: 'speech', output: 'audio' as const }));
  const [tts, stems] = families([...modes, { ...kind('demucs.separate', 'Demucs · separate stems'), output: 'audio' }]);
  expect(tts.name).toBe('Qwen3-TTS');
  expect(tts.tasks.map(t => t.label)).toEqual(['Design', 'Clone']);
  expect(stems.category).toBe('Audio');
});
