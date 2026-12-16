# LoRA training guide: MOSS-Image, Krea 2, Qwen-Image 2.1, Z-Image and FLUX.3 Klein

Research from 2026-11-24 for our trainer: ai-toolkit `14f8f95`, batch 1, AdamW, constant LR, frozen
and cached text encoder, one caption per image. Both models are new (Krea 2 in June, MOSS-Image in
October 2026). Neither vendor publishes a LoRA recipe, so most numbers below come from single
community runs. Evidence tags: **official** (vendor or trainer source), **measured** (someone
compared checkpoints or settings), **anecdotal** (advice without a shown test). Repository paths
below are in the lab-systems source tree. The presets in
**Training → Settings → Start from a preset** use these numbers (`frontend/src/lib/training-guide.ts`).

## The short version

1. **Plan in exposures per image** (steps ÷ images). Good character runs land at about 40 on both
   models (Pedro Alonso on MOSS, rkrra and modl on Krea 2, all measured). Styles need fewer on MOSS
   (about 15–25). The Review step shows the number.
2. **Captions are the biggest lever.** Prose, not tag lists. Describe what changes between images.
   Leave out what the LoRA must learn: a trait that no caption names goes into the trigger. A phrase
   that is in every caption gets tied to the trigger (Frequency-Aware Dropout, arXiv 2603.27199,
   measured on SD/FLUX/Qwen-Image with modest gains). rkrra uses this on purpose: one fixed traits
   phrase in every caption, typed again at generation. Choose one of the two; the Review step names
   such phrases.
3. **Triggers can be drawn as text.** Both models render text well. MOSS Base drew "OHWX" in the sky
   with no LoRA, and an SFT-trained LoRA printed it on a dog harness (Pedro, measured). On Krea 2,
   `m4xi` showed as lettering in 2 of 3 seeds (modl, measured). FineTuners saw it fall from 10/25 to
   1/25 images between 2000 and 3000 steps (Qwen-Image-Edit, measured). No source settles the best
   form. Rules of thumb: lowercase, never all caps, put it in a sentence with a class word
   ("inaiê, a woman …"), and always test a blank surface (plain t-shirt, empty wall, blank poster).
4. **Save every 250 and choose a checkpoint.** Overfitting is gradual: the training pose comes back,
   backgrounds get memorized, lettering and signatures appear. The best checkpoint is often not the
   last one.
5. **Do not trust 512 px for likeness.** 512-only training visibly hurt Krea 2 likeness (rkrra,
   measured). 1024 px at rank 32 fits our 4090 for Krea 2 (jobs 4174 and 4196, about 2 hours for
   1500 steps with 4 preview prompts).

## Presets

| Model | Purpose | Exposures/img | Steps (clamp) | Rank | LR | Caption dropout | Evidence |
|---|---|---|---|---|---|---|---|
| MOSS | Character | 40 | 750–3000 | 16 | 1e-4 | 0.05 | medium |
| MOSS | Style | 20 | 500–2000 | 16 | 1e-4 | 0 | medium |
| MOSS | Object | 30 | 750–2000 | 16 | 1e-4 | 0.05 | low |
| MOSS | Concept | 30 | 750–2500 | 16 | 1e-4 | 0.05 | low |
| Krea 2 | Character | 40 | 1000–2500 | 32 | 1e-4 | 0.05 | medium |
| Krea 2 | Style | 35 | 1000–3000 | 32 | 1e-4 | 0.05 | low |
| Krea 2 | Object | 30 | 750–2000 | 32 | 1e-4 | 0.05 | low |
| Krea 2 | Concept | 40 | 1000–3000 | 32 | 1e-4 | 0.05 | low |
| Qwen-Image 2.1 | Character | 60 | 1000–3000 | 16 | 1e-4 | 0.05 | low |
| Qwen-Image 2.1 | Style | 40 | 1000–3000 | 16 | 1e-4 | 0.05 | low |
| Qwen-Image 2.1 | Object | 50 | 1000–2500 | 16 | 1e-4 | 0.05 | low |
| Qwen-Image 2.1 | Concept | 50 | 1000–3000 | 16 | 1e-4 | 0.05 | low |
| Z-Image Turbo | Character | 110 | 1500–3000 | 16 | 1e-4 | 0.05 | medium |
| Z-Image Turbo | Style | 50 | 1500–3000 | 32 | 1e-4 | 0.05 | low |
| Z-Image Turbo | Object | 60 | 1000–2500 | 16 | 1e-4 | 0.05 | low |
| Z-Image Turbo | Concept | 60 | 1500–3000 | 16 | 1e-4 | 0.05 | low |
| FLUX.3 Klein | Character | 40 | 1000–3000 | 32 | 1e-4 | 0.05 | low |
| FLUX.3 Klein | Style | 30 | 1000–3000 | 32 | 1e-4 | 0.05 | medium |
| FLUX.3 Klein | Object | 30 | 750–2500 | 32 | 1e-4 | 0.05 | low |
| FLUX.3 Klein | Concept | 30 | 1000–3000 | 32 | 1e-4 | 0.05 | low |

All presets use 1024 px, alpha = rank and save every 250. The table copies `PRESETS` in
`frontend/src/lib/training-guide.ts`; change both together. Why these values:

- **MOSS character, 40/img, rank 16.** Pedro Alonso, MOSS Base on a 4090 with ai-toolkit and our
  int8 setup: 24 images, best 750–1250 steps, overfit between 1250 and 1500. Rank 16 and 32 looked
  the same (measured, [pedroalonso.net](https://www.pedroalonso.net/blog/lora-moss-qwen21-4090/)).
  lilting.ch: 70 anime images, traits at 750–800, best 3600 (measured).
- **MOSS style, 20/img, no dropout.** SepiaBlue: 100 images, best at about 16 exposures per image,
  brighter images and younger faces past about 28 (measured, [note.com](https://note.com/sepiablue/n/nccdbd16937ff)).
  Pedro: style visible at 500 steps for 47 images, gibberish titles and a trigger signature at 2000
  (measured). Caption dropout 0.05/0.1 weakened styles ([anima_lora](https://github.com/sorryhyun/anima_lora/blob/main/docs/moss/README.md), measured).
- **Krea 2 character, 40/img, rank 32.** rkrra: rank 32, 2000 steps for a median of 48 images, 2500
  added nothing, 512-only hurt likeness (measured, [rkrra.com](https://rkrra.com/guides/krea-2-lora-training/)).
  modl: 24 images, about 1000 steps, later checkpoints memorized the background (measured,
  [modl.run](https://modl.run/guides/krea-2/)). Krea's own LoRAs are rank 32 (official, file header).
  rkrra used LR 2e-4; ai-toolkit and most guides use 1e-4, which we keep.
- **Krea 2 style.** Krea's own style LoRAs use a readable style phrase as trigger (official,
  [Krea-2-LoRA-retroanime](https://huggingface.co/krea/Krea-2-LoRA-retroanime)). Step numbers are
  from guides without shown tests (PromptDexter 35–40/img).
- **Objects and concepts** have little evidence on either model. Objects use about 30 exposures per
  image: paralaif released step 1000 for 39 images on MOSS (about 26, overfit at 1500) and Pedro's
  dog run is about 40 (both measured); PromptDexter gives 30–40 for Krea 2 (anecdotal). Concepts
  have no reliable source on either model; the MOSS concept preset keeps rank 16 like the other
  MOSS presets, where general practice suggests 32. Compare checkpoints.
- **Krea 2 style dropout 0.05** follows the Krea report and ai-toolkit default. Only the MOSS style
  preset uses 0, after the anima_lora measurement.
- **Caption dropout 0.05** is the ai-toolkit default and is used by rkrra and chengyansen. With a
  trigger, a dropped step trains on the trigger alone. It works with our cached embeddings (code,
  `toolkit/dataloader_mixins.py:2443-2457`).

### Qwen-Image 2.1, Z-Image Turbo and FLUX.3 Klein

Researched Nov 2026; no tuned lab runs yet. All three agree on 1e-4 and batch 1 (larger batches
"average" a character's identity in two reports).

- **Qwen-Image 2.1.** Little 2.1 data: sepiablue trained a character with rank 16, 2000 steps for 31
  images (about 65/img) on 12 GB; it came out weak, and 2D anime trained poorly (anecdotal,
  [note.com](https://note.com/sepiablue/n/n9372886b9e5d?hl=en)). akhaliq's edit LoRA: rank 64, 2500
  steps, 1500 the softer checkpoint, strength 0.7–0.9 ([HF](https://huggingface.co/akhaliq/Qwen-Image-2.1-Next-Scene-LoRA)).
  The exposures come from the Qwen-Image 2512 guide, not verified on 2.1: character 50–90 per image
  with waxy, "fried" faces past about 100; style 25–60; product 30–70 ([RunComfy](https://www.runcomfy.com/trainer/ai-toolkit/qwen-image-2512-lora-training)).
  Civitai (anecdotal, checkpoints compared): a mannequin concept was best at 60 steps per image and
  overcooked at 100 ([civitai](https://civitai.com/models/2191265)); a phone-photo style collapsed
  faces into one identity past 600 of 1100 steps ([civitai](https://civitai.com/models/3039458)).
  Published 2.1 LoRAs mostly ask for strength 0.5–0.8; higher drifts outfit and pose.
  Previews are 40 steps at CFG 1, the official sampling. LoRAs work with every Qwen checkpoint and
  profile, including Viggle Turbo.
- **Z-Image Turbo** trains on Turbo through Ostris's de-distill adapter, which he calls a hack to slow
  the distillation for short runs ([adapter card](https://huggingface.co/ostris/zimage_turbo_training_adapter)).
  Guides agree on 1e-4 and 2000–3000 steps for 15–30 character images (1500–2200 below 10 images),
  rank 8–16 for characters, 32 for styles ([RunComfy](https://www.runcomfy.com/trainer/ai-toolkit/z-image-turbo-lora-training),
  [HF blog](https://huggingface.co/blog/content-and-code/training-a-lora-for-z-image-turbo)). The
  Civitai character guides go higher, 100–150 steps per image, and one found the final 3000-step
  checkpoint best for 20 images ([civitai](https://civitai.com/articles/23842)). The one compared
  style run was best at about 42 per image with rank 32, and there the v2 adapter failed for anime
  style where v1 worked ([civitai](https://civitai.com/models/2286065)). The main
  failure is "Turbo drift": late checkpoints show artifacts at 8 steps. Our previews run Turbo at 8
  steps with the adapter off, so pick the last clean checkpoint. Inference strength 0.7–1.0. Sources
  disagree on adapter v1 vs v2; we use v2. `alpha` has no effect here.
- **FLUX.3 Klein** trains on the Klein base and generates on the distilled Klein. BFL's LoRA guide
  (style, measured): rank 32, 1e-4, 65 images, style visible at step 300, best at 2000, copies
  training images at 4000; `shift` timesteps had the biggest effect (we use it). Captions: a
  non-word trigger (a real word leaked its meaning), content and layout only, no style words. Run
  the LoRA on distilled at 0.5–1.0, 0.75 by default ([BFL guide](https://docs.bfl.ai/flux_3/flux3_image_klein_lora_guide)).
  Civitai strengths on distilled range from 0.75 to 1.5 (an outpaint LoRA, best at step 1000 of 2000,
  wants 1.5: [civitai](https://civitai.com/models/3003865)), so try 1.0 first.
  BFL trains unquantized bf16; we train int8 convrot8, with no data on the quality effect. Previews
  are base at 50 steps, CFG 3.5, so they look different from distilled renders. `alpha` has no
  effect here.

## Datasets and captions

- **Size.** Characters: 20–60 images, mix close-up, half and full body. rkrra reports 40–80 as the
  working range on Krea 2 and says smaller sets bind incidental details (no A/B shown). Styles:
  30–100 images with many different subjects; a style set that repeats one character teaches the
  character too (SepiaBlue, measured). A small set gets at least the preset's minimum steps, so
  its exposures per image are higher than 40; watch the early checkpoints.
- **Quality.** Remove watermarks, signatures and near-duplicates. MOSS pretraining captioned
  watermarks instead of filtering them (official, tech report), so uncaptioned marks are likely
  learned (inference, not tested).
  Images smaller than the training resolution are trained at their own size, never upscaled (code).
- **Caption pairs.** In Images, write a short description and a detailed version that adds variable
  traits such as pose, light and background. Use the same trigger in both. Mixed alternates complete
  pairs in dataset order, starting with short. All modes use the available text for unpaired images.
  The choice is fixed when you queue, not sampled each step. Check the counts in Review.
- **Caption form.** Both encoders read prose (Qwen3-VL-4B, Qwen3.5-9B). Krea 2 cuts at 512 tokens,
  MOSS at 4096 (code). Write visible text and logos in quotes; unnamed marks turned into lettering in reports (anecdotal on MOSS, measured on FLUX.2 Klein by FineTuners).
- **Trigger placement.** The worker prepends the trigger when a caption does not contain it
  (case-sensitive substring, code). Trigger first is the common pattern. Preview prompts get the
  trigger too (case-insensitive check in `workers/moss-train/previews.py`), so a "no trigger" control prompt is not possible in our previews today.
- **Token dropout and shuffling** do nothing with cached embeddings (silently skipped or frozen,
  code). Frequency-Aware Dropout needs a new caption per step, so it does not fit our pipeline; use
  its lesson in the captions instead.

## Model notes

**MOSS.** Official advice is to train on Base and generate on SFT; Base LoRAs work on SFT "mostly"
(OpenMOSS via Civitai). Training on SFT printed the trigger and changed no-trigger prompts by step
1250, Base did not (Pedro, measured). Our inference guard runs a Base LoRA only with MOSS Base
today. ai-toolkit trains MOSS with a fixed shift of 5, which spends about a third of steps near pure
noise; one trainer author measured better likeness with more low-noise steps (Fizgig, one dataset).
That is an open A/B, not a default change. The LoRA skips block 22 so CFG stays the base model's
(official ai-toolkit default).

**Krea 2.** Official: train on RAW, generate on Turbo. RAW previews look flat; judge on Turbo at
8 steps, CFG 1, strength 1.0. Needing strength 1.5 is "a symptom, not a setting" (rkrra): check the trigger, caption position and rank. Krea's own
style LoRAs are nearly the same at 0.8 and 1.0 (measured, small). Our `linear` timesteps are uniform
and do not match Krea's shifted pretraining schedule; `shift` would, but nobody has an A/B. Our
LoRA does not train `first`, `last.linear` and the time MLPs (ai-toolkit default; Krea's own LoRAs
do).

## Reading checkpoints

The preset evaluation prompts cover a familiar scene, a new scene (generalization) and a blank
surface or poster (lettering). The character set also has a second person (face bleed). Undertrained:
the subject is generic, or only works above strength 1.2. Overtrained: training poses and
backgrounds come back, faces turn into caricatures, signatures or text appear, images get brighter
or grainier. Choose the earliest checkpoint that holds the subject, then test it in Create at
strength 0.8, 1.0 and 1.2.

## Open questions

- Readable name vs coined word vs opaque string as trigger: sources disagree, nothing measured on
  our models.
- Differential output preservation (ai-toolkit DOP) fixes bleed in reports and works with our
  caching, at about one extra forward pass per step. Not exposed yet.
- Krea 2 `shift` timesteps and MOSS low-noise timesteps: one A/B each would settle them.
- Preview fidelity: CFG, up to 3 checkpoint strengths and the tile shape are now settings. Krea
  previews still render on RAW, never Turbo.

## Subject masks

For MOSS SFT and Base, use `PUT /api/training/datasets/{id}/images/{image}/mask?revision={revision}` with an opaque grayscale PNG at the original image dimensions. White counts towards loss. Black does not. Use upright images. Use `GET` to inspect the PNG or `DELETE` with the current revision to remove it. Each change returns the updated dataset. Queued runs keep a copy of their masks. Other trainers reject datasets with masks.
