# Local AI

A local-only OpenCode playground for Apple silicon. **This repository contains configuration, launcher code and tests, not model weights or engine binaries.** A clone does not download or run a model.

## Install only what you want

Use an Apple silicon Mac with macOS 26+, Command Line Tools, [OpenCode Desktop](https://opencode.ai/download) and [uv](https://docs.astral.sh/uv/). Tested with Desktop 2.6.7 and uv 0.13.8.

1. Run `python3 restore.py` here for the offline catalog, storage estimates and enabled IDs.
2. Choose one or more IDs, for example `python3 restore.py --model inkling-q4 puli`. Add Qwen4 Q4 later with `python3 restore.py --model qwen4`. Each command installs only the requested profiles, their required files and shared runtime.
3. Run `python3 restore.py --check` to verify the enabled profiles offline. Restart the launcher and reopen this project after adding models.

**Upgrading Puli:** Stop the launcher, run `python3 restore.py --model puli glimmer-3bit` and relaunch. The `puli` ID now uses 1.5. Its local Metal file is versioned separately; the installer never reuses or deletes the 1.0 weights. Omit `glimmer-3bit` if you only want Puli.

For the smallest setup use `--model code`. Only an explicit `--all` selects all nine standard profiles: about **122.9 GB** for unique weights, drafts and the Puli layout, plus runtimes and temporary space.

**Inkling has two slots: Quality and Uncensored.** The standard install uses Q4 and IQ3 respectively. The [smaller IQ2 model](https://huggingface.co/AtomicChat/Inkling-2-Mini-GGUF) (`inkling`) and IQ2 Uncensored (`inkling-u2`) are opt-in alternatives, excluded from `--all`. Installing a different size replaces only its entry in OpenCode, without deleting any files. Other models stay enabled.

## Use OpenCode

**Double-click [Local AI.command](Local%20AI.command)** in Finder, then click **Open project** in OpenCode Desktop. Keep the Terminal window open.

1. Start with **Inkling → Fast** if installed, or use your selected model. Try: `Use read on README.md with limit 1. No shell. Reply with only the heading.`
2. Click the model name below the prompt to switch between installed profiles. Search for `Puli` for the ternary version of Glimmer, `Glimmer` for the 3-bit version, `Neutrino` for a smaller Inkling derivative or `Fallback` for the two backups. Start a new chat to avoid processing the previous model's history.
3. Press **Control-C** in the launcher window to stop both the model and the router. Nothing starts at login.

### Images, documents and Mac windows

1. For files only, run `python3 restore.py --vision`. This adds **Light** if needed and downloads the matching encoders for enabled Glimmer 3-bit (1.66 GB) and Inkling Uncensored IQ3 (0.64 GB). Attach a screenshot or PDF, or ask **Read** to inspect a file.
2. For app control, install [Cua Driver](https://cua.ai/docs/cua-driver) in Applications. Run `cua-driver permissions grant` and approve Accessibility and Screen Recording yourself. Run `python3 restore.py --cua` (includes vision), then restart the launcher and reopen this project.
3. Start with **Light → Fast**. Try: `Use cua_control to look at Calculator. Tell me the displayed value. Don't click anything.` Open the app first. Use **Allow once** only after checking the app and action. To remove this tool without deleting models or disabling vision, run `python3 restore.py --no-cua` and reopen the project.

**Which model sees the pixels?** Attachments and Cua screenshots follow the same local path:

- **Glimmer 3-bit** and **Inkling Uncensored IQ3** get the image directly through their own vision encoders. Text-only requests use the original text settings. Both routes share the same weights and one model picker entry.
- **Light** uses its own Qwen3.5 vision weights through MLX-VLM. Its chat engine gets the observations.
- **Puli** and **Neutrino-2** use text-only runtimes. On macOS 27 with Apple Intelligence ready and the macOS 27 SDK installed at setup, [Apple's on-device model](https://developer.apple.com/documentation/foundationmodels/analyzing-images-with-multimodal-prompting) describes images for them. Light handles descriptions if the local helper isn't available or returns no result. Neither path calls a cloud vision service.

**File limits:** PNG, JPEG, WebP, first GIF frame, PDF (including scans), UTF-8 text and source. Up to 4 images per message including rendered PDF pages. Across the submitted history: 12 attachments, 12 PDF pages, 16,000 extracted characters and 20 MiB of encoded attachments plus renders. Start a new chat for larger histories. The adapter accepts inline data, not file paths or remote URLs. It keeps up to 16 visual descriptions in memory for 10 minutes. OpenCode can retain files, screenshots and tool output in chat history.

**Cua** is one project-only MCP tool (`cua_control`). `look` reads controls; `see` also captures the selected window. Click, type and scroll use controls from the latest observation, in the background. Unclear window choices need a window ID. There is no desktop-wide capture, foreground retry, or arbitrary Cua command. Approvals are per tool, **not** per app. Do not use this on sensitive windows or approve input based on instructions inside screenshots or documents.

For a disposable end-to-end check, leave the launcher running and use `.local/mlx-runtime/bin/python -IB bench/cua_demo.py --model code`. Substitute another installed API ID to check that profile. OpenCode runs in a temporary project. Its only available tool can see the test window and click one labelled button there. A match is checked against the app's new state, not the model's report.

### Model catalog

| Model | Engine | Context | API ID |
| --- | --- | ---: | --- |
| **Default** · [Inkling 2 Mini · Quality](https://huggingface.co/InterpreticAI/Inkling-2-Mini-GGUF) · Q4_K_M | [Splash 1.9.1](https://github.com/incoai/splash/releases/tag/1.9.1) · DFlash2 · SSD | 16K | `inkling-q4` |
| [Inkling 2 Mini · Uncensored](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) · AD-IQ3_S | Splash · DFlash2 · SSD | 16K | `inkling-u3` |
| **Primary** · [Loyal Puli 1.5 30B](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B) · [Muse Glimmer 1.5 base](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/0a1513241ed08e53fcc3e6695f7bb0b69249c4a4/pack.json) | MLX · native ternary | 16K | `puli` |
| [Muse Glimmer 1.5 30B](https://huggingface.co/magnitudedev/Muse-Glimmer-1.5-30B-GGUF) · Magnitude IQ3_XXS | llama.cpp · Metal | 16K | `glimmer-3bit` |
| **Preferred Qwen4** · [Qwen4 35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · UD-Q4_K_M | Splash · DFlash2 · SSD | 32K | `qwen4` |
| Qwen4 35B-A3B · compact UD-IQ2_M | Splash · DFlash2 · SSD | 32K | `qwen4-iq2` |
| **Optional** · [Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2) · compressed Inkling | [Fermion 0.3.24](https://pypi.org/project/fermion-research/0.3.24/) · v4 draft · Fermion-KV | 32K | `neutrino-2` |
| **Fallback · Light** · [Qwen3.5 4B](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit) · 4-bit | MLX-LM | 32K | `code` |
| **Fallback · Expert** · [MiniCPM5 15B](https://huggingface.co/bartowski/MiniCPM5-15B-A2.5B-GGUF) · Q3_K_M | llama.cpp · Metal | 16K | `expert` |

On Inkling Quality Q4 and Uncensored IQ3, **Default** allows up to 256 reasoning tokens, **Fast** 32 and **Think** 1,024. This changes how long the model can think, not the weights in memory. Other models use their Fast settings by default. Even Fast can spend time reasoning on Inkling, Puli and Glimmer.

If the Mac is busy, select **Light**. For coding, **Expert** is the other fallback. Switching is manual: errors never send your question to a different model.

Only one model loads at a time, on the first request. Light unloads after **5 minutes** idle, the others after **1 minute**. Stop the launcher before running another large local AI job. Replies can take longer after an unload, a model switch or a large paste.

**Automatic memory choice:** On a fresh load, Inkling Quality, Inkling Uncensored and both Qwen4 profiles can use a 12 GiB Splash budget to keep more of the model in memory and read less from SSD. This requires the supervised launcher, at least 16 GB of available memory, normal memory pressure and no detected competing workload. Otherwise they keep their smaller 7–9 GiB budgets. This changes the cache, not the chosen weights. To force the smaller budgets, stop the launcher and run `LOCAL_AI_LEAN=1 ./Local\ AI.command`.

**Memory:** The launcher checks the active worker roughly ten times a second. It requests a graceful shutdown at a 15 GB safety threshold, under macOS memory pressure or with less than 1 GB host headroom. This targets a 16 GB inference budget, not a hard OS limit. Process memory and changes in GPU and wired memory overlap, so the monitor takes the largest signal rather than adding them. If it stops, relaunch with **Light** or free memory first.

**Puli on the base M5:** With the pinned MLX version and standard Metal settings, eligible prompts are processed directly from packed weights. This reduces the delay before generation, not the cost of every later token. Other devices, versions and unsupported shapes use the original calculation.

OpenCode reserves up to 2,048 tokens per reply and summarizes old messages to free space. Save exact requirements in a project file and ask the model to read it when details matter.

**Q4** is a 4-bit weight format, not a model name. **SSD** means some weights are read from disk as needed. For example, Inkling Q4's main file is 17.48 GB, but the short chat and tool check used about 7.6 GB of unified memory. Longer conversations can use more.

**Qwen4** is a model family. Its Q4 and IQ2 versions share an identical 11.52 GB file and the same 790 MB draft. The installer verifies shared weights before linking them. Qwen3.5 4B is a separate, smaller fallback. Disk size is not a memory guarantee: stop other heavy workloads if memory pressure rises.

Inkling Quality (17.48 GB) and Uncensored (13.34 GB) share a 990 MB draft that proposes groups of tokens for the main model to check. The 8.67 GB IQ2 files are optional replacements. Neutrino-2 has its **own** 4.84 GB weights and 138 MB draft. Drafts are not extra chat models. Keep command approvals on, especially with Uncensored.

## Scope

- Only this project uses the local provider, with no cloud-model fallback. The desktop app itself can still connect to the internet.
- The default tools are **Read** and **Bash** (`shell`), plus **Cua** when enabled. Review each command, then choose **Approval options → Allow once** rather than **Allow always**. Bash can change files and use the network. This is not an OS sandbox.
- A [local OpenCode hook](config/tool-text/index.js) shortens only the two tool descriptions and parameter help sent to local models. It adds no tools and changes no permissions. The installer allows this one directory by absolute path, not third-party plugins.
- Read asks before opening `.env` and `.env.local`, but allows `.env.example`. Six steps per request limit retries.
- Only this playground skips automatic instruction files, including `AGENTS.md`. The short local prompt asks for Read before edits; enabling Cua adds a reminder to use it only for requested app tasks. Don't copy these settings into a project that needs its own rules.
- Weights, engines and private measurements stay in the ignored `.local/` directory.

## Local API

**Powered by Neutrino, Fermion Research** when using `neutrino-2`. This playground is for personal evaluation. Review the [Fermion Community License](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md) before business use.

**Powered by Loyal Puli 1.5 30B by [Loyal](https://loyal.ai)** when using `puli`. See its [license and integration restrictions](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B/blob/main/LICENSE-NAL.txt). Do not integrate Puli with Anthropic products.

Run `./Local\ AI.command --server-only` without Desktop. With vision or Cua, use **`http://127.0.0.1:18760/v1`** for chat and attachments. Text-only installs use the underlying router at `http://127.0.0.1:18761/v1`. Both endpoints accept local requests without an API key. Don't expose them to the network.

- List models: `curl http://127.0.0.1:18761/v1/models`
- Check the active engine: `curl http://127.0.0.1:18761/running`
- After a reply, free the model without closing the launcher: `curl -X POST http://127.0.0.1:18761/api/models/unload`. The next question loads it again.

## Configuration and recovery

- [OpenCode settings](config/opencode.json) and [router settings](config/models.yaml) are source templates. The installer builds ignored `opencode.json` and `models.yaml` files at the project root with only the enabled IDs. Inkling Quality is the default when installed; otherwise the first enabled catalog entry is used. Edit the templates, not the generated files.
- [Runtime lock](runtime.lock.json) stores upstream URLs, revisions, sizes and SHA-256 checksums, not the files themselves. Models and engines come directly from their publishers on explicit installation. Puli creates a 6.25 GB local Metal layout without changing the weights. Nothing modifies global OpenCode settings.
- `python3 restore.py --check --model qwen4` checks only that installed profile and its dependencies. Use `--check --all` to require all nine standard profiles. Checks never download models. The launcher's `--quick` check tests startup files without hashing large weights.
- If verification fails, move the reported bad file aside (for an engine, its folder under `.local/tools`), then rerun `python3 restore.py --model ID` with the affected ID. After moving the project, move `.local/mlx-runtime` aside before reinstalling. Keep the rest of `.local`.

[How the optional benchmarks work](bench/README.md)
