# Make a Christmas greeting

1. **Image:** Use Z-Image Turbo to make a portrait of a woman in a Christmas sweater petting a kitten. Have her look at the camera and keep her full face in view.
2. **Voice:** In Qwen3-TTS, choose **Voice Design**. Enter “Merry Christmas!” as the spoken text. Describe the delivery separately: warm, with a smile in her voice.
   In an audio editor, pad the recording to four seconds with 0.8 seconds of silence before the first word.
3. **Video:** Choose **H3 · Ref2VA**. Add the portrait under Images and the padded recording under Audio. Enter the prompt below and set the duration to four seconds. H3 generates the performance and speech together. For this example we used Native quality, INT8, 30 steps and Turbo off.

<details>
<summary>Show the H3 prompt</summary>

```text
subject_definitions:
<Subject 1> is the woman in the red Christmas sweater holding the ginger kitten in <Picture 1>.
<Audio 1> is the voice of <Subject 1> (S1).
summary:
[reference generation + audio reuse] One warm Christmas greeting to the viewer.
retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - face, hair, sweater, kitten, background and lighting.
<Audio 1>: fully_copy - identical final soundtrack.
detailed_description:
Natural live-action holiday portrait, soft window light, warm Christmas tree lights. No graphics or writing.
[Shot 1] Locked camera. Medium close-up matching <Picture 1>. <Subject 1> gently scratches the kitten under the chin. Looking directly into the lens, <Subject 1> (S1) speaks naturally in exact sync with <Audio 1> from 0.8 seconds: <d>[English] Merry Christmas!</d> Her eyes brighten and she holds a warm smile as the kitten closes its eyes and leans into her hand.
overall_soundscape:
<Audio 1> alone including pauses.
non_diegetic_music:
N/A
```

</details>

![H3 Ref2VA with the Christmas portrait and spoken greeting](screenshots/motion.webp)
