# SAM 3 worker

Segments an image (`sam3.image`) or tracks objects through a video (`sam3.video`) with SAM 3.1 and the native ComfyUI nodes. Prompts: text, boxes and points (on the input entry). Each job gives a mask, a cutout with alpha and an overlay preview.

## Weights

`Comfy-Org/sam3.1`, file `checkpoints/sam3.1_multiplex_fp16.safetensors` (1745546848 bytes), into `models/checkpoints/`. The weights are under the SAM License; a copy is in the models folder as `SAM-LICENSE.txt` (from the same repository).
