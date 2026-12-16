package api

// Adapted from the CustomVoice, VoiceDesign and design-to-clone examples at
// https://github.com/QwenLM/Qwen3-TTS. Lab calls instruct "instruction".
const shotTiming = `

Fit the shot
Record one character per take. For a four-second close-up, try "You're here. I thought I'd lost you." Leave space for the reaction. Listen against the picture before lip sync. If the line runs long, cut words before speeding up the delivery. For a pause that must line up with a cut, record the two phrases separately and place them in the edit. max_new_tokens limits generation, not duration. A low limit can cut off the last word.

Keep the voice or reference, script and seed fixed when you test one change. Then vary the seed for alternate takes. Check the words, not just the emotion. In Lab, Ryan took 2.32 s, 3.52 s and 7.36 s for that same line with different directions. These are examples, not timing presets.`

const customDialogue = `Custom Voice · Direct the performance
Put only the spoken words in Spoken text (prompt). Select the language and speaker. For English, try Ryan for strong rhythm or Aiden for a clear American midrange. Put acting notes in Instruction (instruction), not in brackets in the script. Use one job per speaker.

Start with one playable cue: "Barely contain your excitement." For a more precise take, describe who is listening, what the speaker is hiding and where it slips out. Try: "You're trying to sound [emotion]. Start [pace and volume]. On [word], let [real feeling] show. Finish [change in pitch or breath]."

Try the directions on "You're here. I thought I'd lost you." Change one cue at a time. A shift in pace or tone is a useful first test. A laugh, a breath on a specific word or an exact pause may not happen. If the emotional turn gets lost, split the line.` + shotTiming

const designDialogue = `Voice Design · Cast a character
Put only dialogue in Spoken text (prompt). Set the language. Instruction (instruction) is required. Describe the voice first, then how this moment changes it. Try: "[Age and character], [accent], [pitch and texture]. Usually [rhythm]. When [event], [audible change]." Choose a few traits that work together. An accent is a request, not a guarantee.

Audition line: "The signal's back. Wait. That's my voice." Try the same words with each character. For a stronger turn, start in disbelief and let panic creep in on the last sentence. Avoid stacking emotions without saying when they change.

For a recurring character, save a clear take with the voice you want. In Voice Clone, attach that take as Reference, put its exact words in Reference text and write the next line in Spoken text. Keep a separate reference for each delivery you want to reuse.` + shotTiming

const cloneDialogue = `Voice Clone · Match a performance
Use one clear recording of a voice you have permission to use, up to 30 seconds. Choose a single speaker without music or other voices. A saved Voice Design take works too. Pick a reference close to the intended mood and distance from the microphone.

Reference (inputs.reference): a quiet, urgent take.
Reference text (reference_text): "Keep the lights off. They can see us from the road."
Spoken text (prompt): "Stay down. I'll tell you when it's safe."

Enter the exact words you hear in the reference, without the quotation marks. If the recording differs from the original script, transcribe the recording. Leave Reference text blank to use only the speaker embedding. Compare both takes if the rhythm sounds wrong.

Clone has no instruction field. Never put acting notes in the transcript or spoken line. For a louder reply, switch to a more forceful recording of the same voice, or switch to a preset speaker in Custom Voice for direct control. The preset will not retain the cloned voice. Matching a voice does not guarantee the same emotion.` + shotTiming

type direction struct {
	Title       string `json:"title"`
	Instruction string `json:"instruction"`
}

var directions = map[string][]direction{
	"qwen3tts.custom": {
		{"Relief after a scare", "Start with a small gasp of surprise. Let the second sentence tumble out on a relieved, almost laughing breath. Soften the last word."},
		{"Anger held in check", "Speak quietly through a tight jaw. Clip the first sentence short. Hold back for a beat, then hit the last few words hard without shouting."},
		{"Fear of being overheard", "Whisper to someone inches away. Rush the first words, hesitate, then drop to a thin, shaky voice as if someone outside just stopped to listen."},
		{"Joy breaking through", "You have to stay quiet, but you can't stop smiling. Let the pitch jump up in surprise, then let a short laugh escape before the second sentence."},
		{"Grief behind a brave face", "Start steady and matter-of-fact. Slow down halfway through. Let the voice catch once, recover, and finish almost flat."},
		{"Suspicion instead of welcome", "Sound friendly at first, but leave a silence after the greeting. Lower your pitch and stretch the last stressed word as if testing an alibi."},
		{"Panic turning into command", "Start breathless and too fast. Take one deliberate breath, then give the last sentence in a low, firm voice with crisp consonants."},
		{"Exhausted sarcasm", "Use a dry, tired voice. Put too much cheerful emphasis on the opening words. Let the smile vanish and drag out the ending."},
	},
	"qwen3tts.design": {
		{"Pilot losing composure", "Woman in her thirties, light Irish accent, low clear alto with a grainy edge. Short, precise radio calls. Start with professional calm. At the discovery, hesitate and let a higher, breathier note of panic slip through."},
		{"Rookie finding courage", "Young adult man, soft American tenor, light nasal resonance. He starts a little too quickly and squeezes the vowels when nervous. On the last phrase, steady the breath and finish with a fuller, more confident sound."},
		{"Veteran hiding bad news", "Woman in her sixties with a warm, resonant lower register and a measured northern English accent. She normally speaks in long even phrases. Break that rhythm with a sudden stop, then deliver the last words very gently."},
		{"Delighted inventor", "Middle-aged man with a bright, slightly reedy voice and a quick, bouncing rhythm. Let disbelief turn into delight. Lift the pitch in small steps and finish with a breathless grin."},
	},
}
