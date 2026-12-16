# Prompting-rule sources

These files are loaded by the gateway's manual remote-LLM prompt enhancer. They are not generation weights or an endorsement of the selected LLM. Guidance is pinned locally; runtime does not download instructions.

## MiniMax H3 and H3 Image

Lab supplies its own short guidance. It does not distribute the upstream skill or prompt expander templates. See the corresponding license files before obtaining models or upstream documentation.

## Krea 2 — official expansion instruction

Upstream: https://github.com/krea-ai/krea-2/blob/db3984fbc6e13b34c0064990fc2d95ac64d00058/docs/prompting.md

The official guide recommends natural-language prompts, exact rendered text in quotes, and its `docs/expansion.txt` as an LLM system instruction. `krea-expansion.txt` is an unmodified copy of that instruction (SHA-256 `2a5c24a3a83e9d415d4679a4e1853ddf056bd0329f3af315b27ed72b6ad9c2f0`). `KREA-2-COMMUNITY-LICENSE.txt` is copied from the same revision. Enhancement-only images help the LLM describe a request; this does not add image-conditioned generation to the local Krea API.

## Qwen Image 2.1 — sourced app advice

Source: https://github.com/QwenLM/Qwen-Image-2.1/tree/6627d87c6433151463ec4b48b8945a24fcf16a35 (reviewed 2026-10-01), especially multi-reference editing, local guides, transparency phrasing, and prompt rewriting. `qwen.txt` is app-authored guidance, not an official skill or the Original/Heretic PE checkpoint instruction. It incorporates this app's Edit/Canvas/reference-role conventions and intentionally avoids ratio/settings changes.

`shared.txt` is app-authored faithfulness/output/privacy-context guidance applied to every target. It requests only the final visible prompt (or an explicitly required server-side draft), exact user text preservation, and no invention of unseen video/audio content. Responses include a SHA-256 of the actual combined instructions for diagnostics; this is not local PE provenance or a generation-history field.

## MOSS Image — adapted official enhancer

Upstream: https://github.com/OpenMOSS/MOSS-Image/tree/52b87fca23acedc399d062d593bec388aee9926a/skills/moss-image-prompt-enhancer

Source files inspected at that revision:

- `SKILL.md`; SHA-256 `72cd39883af0b6c6997038b068af2d858dcd968ca43466ebf93fea21833878a0`.
- `references/layout.md`; SHA-256 `e3d74ded6ab402ef69131fc7609117affff5ee1c6d14a49752d44c865b79525c`.
- `scripts/compile_prompt.py`; SHA-256 `1d75780cf9f22f9ebed1a33d8100158f8d73ebfe59a5d435c1cc8c8e1374a8a3`.

`moss.txt` is modified, app-adapted guidance, not an unmodified upstream skill. It retains caption/layout selection, exact visible text, flat item structure and absolute pixel drafts, but uses this app's existing manual remote-LLM request and editable/Undo flow. It does not execute the upstream agent's shell/filesystem/tool workflow. Ordinary caption drafts are unwrapped; layout drafts are validated and deterministically compiled by the modified Go port in `../moss.go` into compact `abs_centralized` / `yxyx` JSON. Existing layouts are converted back to absolute draft coordinates before enhancement. Canvas dimensions follow this app's stricter 512–2048, multiple-of-16 limits; a mismatched explicit canvas is rejected rather than rescaled. The final prompt limit is 16000 Unicode characters (not a token count).

License: Apache-2.0. `MOSS-IMAGE-LICENSE.txt` is an unmodified copy of upstream `LICENSE` at the same revision; SHA-256 `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`. No runtime instruction downloads or Python subprocesses are used.

## MOSS training assistant — app-authored proposals

`training-captions.txt` and `training-config.txt` are app-authored protocols, not official MOSS or AI Toolkit guidance. They propose natural-language conditioning captions, organizational tags and a bounded training configuration from the user's instructions. Only explicitly selected dataset images are sent for captioning (at most eight per request); configuration uses captions and dimensions as text only. Dataset content is treated as task data, not executable instructions. Strict JSON validation, human review, a separate save and an explicit queue action remain mandatory. Each response includes the SHA-256 of its actual fixed rules. These rules reuse the guarded remote-LLM settings and never execute tools, publish models or download runtime instructions.
