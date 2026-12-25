# Local benchmark

These local benchmarks are opt-in. The playground launcher also uses `serve.py` and the memory counters, but never launches a benchmark. First [install the profiles](../README.md#install-only-what-you-want) you intend to test.

To check Puli's packed Metal math without loading weights, stop active inference and run
`LOCAL_AI_TEST_METAL=1 .local/mlx-runtime/bin/python -IB -m unittest discover -s puli -k test_packed_matches_dense`.
This opt-in test compares every output bit with a dense MLX multiplication at each tile boundary. It skips unsupported chips or MLX versions.

1. Stop the playground router. Connect power, let the Mac cool and close competing inference jobs. Use Python 3.12+, `macmon` and Apple's Command Line Tools. Both live trials and the launcher compile a small counter reader in a temporary directory.
2. Run `.local/mlx-runtime/bin/python -B -m unittest discover -s bench` to check the metrics, grader fixtures and data-only shell. This does not load a model.
3. Run a diagnostic with the pinned engine flags. Choose an API ID from the [model table](../README.md) and change the name on each run. These are single-model runs, not simultaneous benchmarks.

```sh
.local/mlx-runtime/bin/python bench/trial.py --profile inkling-q4 --name inkling-smoke --mobile
.local/mlx-runtime/bin/python bench/trial.py --profile puli --name puli-smoke --mobile
.local/mlx-runtime/bin/python bench/trial.py --profile neutrino-2 --name neutrino-smoke --mobile
.local/mlx-runtime/bin/python bench/trial.py --profile neutrino-2 --variant fast --name json-six --mode structured --tokens 256 --display
.local/mlx-runtime/bin/python bench/trial.py --profile neutrino-2 --variant fast --name mixed-six --mode panel --tokens 256 --display
.local/mlx-runtime/bin/python bench/trial.py --profile code --name light-edits --mode code --mobile
.local/mlx-runtime/bin/python bench/trial.py --profile expert --name expert-read --mode read --variant think --mobile
```

For **Neutrino-2** (Fermion Research), compare the two six-request runs separately. [Fermion’s 102.1 tokens/s result](https://www.fermionresearch.com/research/neutrino-2/) is for predictable structured output. Its draft model can guess more tokens correctly in a repeated format than in free-form prose. The local JSON prompts are not Fermion’s prompts. Check both the median and the slowest request (`min_decode_tps`); a fast median alone does not establish a sustained floor. The delivery rate also counts time spent processing your prompt.

These run the engine directly on `127.0.0.1:18431` without the router. The Puli profile is **Powered by Loyal Puli 1.5 30B by [Loyal](https://loyal.ai)**. Run `.local/mlx-runtime/bin/python -I -B -m unittest discover -s puli` to test the adapter and prompt cache with the local tokenizer and no model weights. For a custom engine, see `python3 bench/trial.py --help`; use the exact model ID and put the full localhost server command after `--`. Do not put credentials in command arguments.

For profiles with two memory tiers, these tests pin the smaller worker. Add `--roomy` to test the larger one; it requires normal memory pressure, 16 GB of headroom and no competing inference. The trial records the actual engine command, not the automatic launcher.

Use `--variant fast` or `--variant think` with `--profile` to send the corresponding OpenCode settings. Direct tests send the variant's request options but not the desktop prompt or tool list. Without a variant, direct tests use the engine's defaults with greedy sampling. Compare only like settings.

Warm-up and smoke requests use `--turn-tokens` (2,048 by default) so reasoning doesn't consume a short answer's entire allowance. For measured requests `--tokens` includes reasoning. Short speed panels can end before any visible text. To test retrieval near the context limit, use `--variant fast` with the default 128 output tokens. For longer reasoning, increase `--tokens` and reduce `--words` to leave room for the reply.

## What counts

- **smoke:** text generation and a synthetic tool call with a return value.
- **context:** retrieve three random IDs in order, separated only by commas or whitespace. Test a fresh document, exact repeat and a follow-up without the answer in the conversation. Set `--words` for the target window; verify actual prompt tokens and cache hits, not word counts.
- **code:** run independent OpenCode sessions on 20 Python repairs, or a separate set of 10 with `--holdout`. The model must read and write one file. The test shell accepts only a quoted, single-file heredoc; it never runs a generated command. A sandboxed grader checks the resulting source. “Correct” means tests passed after a change. “Clean” also requires the exact Read → Bash workflow, no tool errors and a normal stop. Wall time includes CLI startup and tool turns, not grading. This is not a benchmark of arbitrary shell commands.
- **read:** trace a result through two or three files in each of eight small examples. Score the final OpenCode message, not progress notes before a tool call. The exact answer may have backticks or spaces around list separators, but no extra prose. A clean result also requires reading every file, no shell call, no errors, and a normal stop. The CLI cannot approve Bash in this test. Neither the files nor the generated answers are executed.
- **lookup:** six everyday questions with a short factual answer, half requiring a second file. The user does not specify a tool. The same clean-read requirements apply. Scoring ignores case and simple surrounding punctuation.
- **panel:** six fixed streaming requests after warm-up. Compare adjacent control/candidate/control runs with `python3 bench/compare.py A0 B A1`. Keep token budgets and inputs identical. Approximate post-first-chunk speed is distinct from delivered tokens per wall second (includes prompt processing). The paired intervals capture variation across these six prompts, not independent-run uncertainty. Different weights or tokenizers are not evidence of an engine-only improvement. For native generation speed use each request’s `decode_tps` or the run’s `median_decode_tps`. These include non-visible tokens. We check token counts in Fermion and llama.cpp timings against usage. When using per-request log lines for Splash, Puli or llama.cpp, all counts must match in sequence, including warmup. Inspect per-request `gpu_mhz` and `gpu_busy` before attributing speed changes to code.

- **answers:** six short questions with exact answers. Try `--mode answers --tokens 384 --shared`. Record seconds to the first nonblank answer text (`first_text_s`, excludes internal reasoning as a first response), full time to completion, and the number of exact answers. Do not rank these by decode rate.
- **structured:** six predictable JSON tasks. Each must stop naturally and return all 12 rows with exactly the requested values in order. This measures formatting and generation speed, not general reasoning or a vendor's benchmark. The ledger reports `median_decode_tps` only when the engine provides matching native timings after warmup; it does not fall back to counting streamed chunks. Puli records time from the first raw token to the last in benchmark mode only.

The `code`, `read` and `lookup` fixtures use the CLI bundled inside OpenCode Desktop. They preserve the project's step limit and default to 2,048 output tokens per turn. Only the repair fixture pre-approves the data-only test shell. Think uses sampling except on Puli, where it increases reasoning strength while keeping greedy decoding.

The default requires an idle GPU on AC power. `--display` uses a separate screen-on idle envelope; `--warm-display` additionally requires a constant fair thermal state. Don't pool these cohorts. `--shared` is an AC-only diagnostic for a Mac with other open apps; it checks CPU and GPU activity, allows nominal or fair temperatures, and stops at serious thermal pressure. It cannot qualify a speedup. Discard mixed-temperature runs from speed comparisons. `--mobile` permits preliminary checks at different temperatures or on battery, never a qualifying comparison.

Each trial stops at a 15 GB measured threshold to leave a margin below 16 GB, on pressure, on new swap writes or growth, or when the Mac has less than 1 GB headroom. System swap reads make the run diagnostic only, not a qualifying speed win. Sampling cannot guarantee an absolute allocation limit.

Medians are for complete six-prompt panel or structured runs, never smoke tests or interrupted runs. `process_disk_read_bytes` estimates reads charged to the server and observed workers; it can miss short-lived processes. `internal_nvme_read_bytes` independently measures the internal drive's block reads around the entire trial, including other apps and read-ahead. Neither is a measure of SSD writes or wear. A missing or reset drive counter is reported as unknown.

Trial logs and generated code stay under the ignored `.local/bench/` directory. Do not run the generated code directly. Power is estimated for the **whole Mac**, including other apps. GPU memory and process memory overlap on Apple silicon; never add them.
