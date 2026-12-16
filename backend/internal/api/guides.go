package api

import (
	"net/http"

	"labd/internal/enhancer"
	"labd/internal/kinds"
)

// These kinds take prompts but have no remote enhancer.
const vibeGuide = `Use plain text for one voice. For dialogue start each line with Speaker 1: through Speaker 4: and number speakers without gaps. Choose voice_1 through voice_4 by name. Recordings in inputs.reference override presets in speaker order, one per speaker, up to 30 seconds each.`

const samGuide = `Name objects with short phrases separated by commas. Each phrase finds one object. Use flag:3 for up to three flags. Leave the prompt empty if you supply boxes or points instead.`

var localGuides = map[string]string{
	"mmaudio.foley":        `Describe audible actions and the setting, not camera movement. The video supplies timing. Output is a separate WAV.`,
	"mmaudio.sound":        `Describe what to hear and how the sound changes. Example: One heavy brass bell rings, then fades in a stone hall.`,
	"gvhmr.capture":        `Supply a steady video of one person with 121 usable frames. Set target_fps to 20 for a six-second movement. Download motion.bvh for body animation.`,
	"qwen3tts.custom":      customDialogue,
	"qwen3tts.design":      designDialogue,
	"qwen3tts.clone":       cloneDialogue,
	"fdanyone.views":       `Supply one video in inputs.video. Keep the subject in frame. You can add videos of the same subject in inputs.references. Use the resulting scene as inputs.views for fdanyone.reconstruct.`,
	"fdanyone.reconstruct": `Supply one scene from fdanyone.views in inputs.views. Use its item ID or link to output 0 of the views job. Read orbit.mp4 from the resulting scene to preview the reconstruction.`,

	"worldmirror.images":  `Supply 2 to 32 photos in inputs.images. Show the same still scene from different positions. Keep overlap between adjacent views and use steady lighting.`,
	"worldmirror.video":   `Supply one continuous clip in inputs.video. Move the camera slowly through a still scene. Avoid cuts, zoom and motion blur.`,
	"hunyuan3d.shape":     `Supply one image of a single object in inputs.image. Show the whole object from a three-quarter angle, with space around it. A transparent background works well. Hidden surfaces are inferred. For text input, generate an image first and reference its job as the image input.`,
	"hunyuan3d.textured":  `Supply one image in inputs.image. Show one complete object against a plain background with soft even lighting and no cast shadows. The result is a GLB with PBR materials.`,
	"hunyuan3d.retexture": `Supply a standalone GLB in inputs.mesh and a reference image in inputs.image. Use a reference that matches the shape and shows the desired colors and finish.`,
	"voxcpm.tts":          `Write only the words to speak in prompt. Use instruction for delivery, for example: Warm, unhurried narrator. With a reference clip, use reference_text for an exact transcript to continue the recording instead of using instruction.`,
	"omnivoice.tts":       `Write the script in the target language. Put comma-separated voice tags in instruction, for example: female, low pitch, British accent. With a reference clip, include its exact transcript in reference_text. Non-commercial use only.`,
	"irodori.tts":         `Write Japanese speech in prompt. Example: [calm]おはようございます。[pause]今日はいい天気ですね。 Use instruction for delivery style and voice_caption for the speaker. A reference clip replaces voice_caption. Add reference_text to continue the recording.`,
	"vibevoice.tts":       vibeGuide,
	"vibevoice7b.tts":     vibeGuide,
	"ace.t2m":             `Describe genre, mood, instruments, tempo and vocal style in prompt. Example: Dream pop, 108 BPM, soft alto voice, warm synth bass and brushed drums. Put sung words in lyrics with [Verse] and [Chorus] labels. Leave lyrics empty for instrumental music. Match the amount of text to duration. Set abc to true to generate a score or supply ABC notation in score to guide melody, chords and tempo. For a non-commercial cover, put one audio item in inputs.reference instead of score. Match duration to the recording. Use melody_only to allow new chords.`,
	"flux3.t2i":           `Write a complete scene description. Name the subject, action, setting, framing, light and medium. Quote exact visible text and say where it belongs. Lab sends the prompt without automatic expansion.`,
	"flux3.edit":          `Identify the input images by their order. Say what to take from each reference and which features to preserve. Example: Keep the pose and background of the first image. Replace the coat with the blue jacket from the second image.`,
	"zimage.t2i":          `Describe what should be visible in natural language. Specify the subject, layout, camera angle, lighting and style. Quote any lettering exactly. Example: A red enamel sign reading "OPEN" in white letters on a dark wooden door, front view, soft morning light.`,
	"qwen.upscale":        `Describe details to preserve or clarify in the first image. If you add references, identify the detail each supplies. Example: Keep the original framing and colors. Restore the weave of the blue fabric using the second image. Set scale separately.`,
	"h3.inpaint":          `Describe the whole shot, including the replacement inside the white mask and its surroundings. For video, include motion and timing. Example: A paper lantern sways gently in place, lit from the left by the setting sun.`,
	"sam3.image":          samGuide,
	"sam3.video":          samGuide,
}

func guidePath(k kinds.Kind) string {
	if enhancer.RuleSetExists(k.Enhance) || localGuides[k.ID] != "" {
		return "/api/kinds/" + k.ID + "/prompt-guide"
	}
	return ""
}

func (s *Server) promptGuide(w http.ResponseWriter, r *http.Request) {
	k, ok := s.kinds.Kind(r.PathValue("kind"))
	if !ok || guidePath(k) == "" {
		writeError(w, 404, "no prompt guide for this kind")
		return
	}
	rules := localGuides[k.ID]
	if enhancer.RuleSetExists(k.Enhance) {
		var err error
		rules, _, err = enhancer.RulesText(k.Enhance)
		if err != nil {
			writeError(w, 500, "cannot read prompt rules")
			return
		}
	}
	out := map[string]any{"kind": k.ID}
	if examples := directions[k.ID]; len(examples) > 0 {
		out["examples"] = examples
		out["advice"] = rules
		for _, example := range examples {
			rules += "\n\n" + example.Title + "\n" + example.Instruction
		}
	}
	out["rules"] = rules
	writeJSON(w, 200, out)
}
