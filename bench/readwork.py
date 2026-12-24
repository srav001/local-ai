"""Multi-file comprehension: no execution of any file or generated answer."""

from pathlib import Path
import tempfile


def matches(text, expected):
    answer = text.strip().strip(chr(96)).strip()
    if "," not in expected:
        return answer == expected.strip()
    return [x.strip() for x in answer.split(",")] == [x.strip() for x in expected.split(",")]


def lookup_matches(text, expected):
    def normalize(value):
        return value.strip().strip(" .!*`\"'\n").casefold()

    return normalize(text) == normalize(expected)


def evaluate(
    model, url, tasks, guard, results, run_path, turn_tokens, prompt_override, sampling=None, variant=None
):
    from coding import fixture, run_case

    for task in tasks:
        guard()
        with tempfile.TemporaryDirectory(prefix="oc-read-") as tmp:
            work, env = fixture(
                Path(tmp), model, url, turn_tokens, prompt_override, sampling=sampling, variant=variant
            )
            contents = task["files"]
            assert 1 <= len(contents) <= 3 and all(Path(k).name == k for k in contents)
            for k, text in contents.items():
                with (work / k).open("x") as f:
                    f.write(text)
            before = {p.name: p.read_bytes() for p in work.iterdir() if p.is_file()}
            prompt = task.get("prompt") or (
                f"Use read starting with {next(iter(contents))} and follow its local dependencies. "
                f"No shell or edits. {task['question']} Reply with only the value."
            )
            path = run_path.with_suffix("." + task["name"] + ".jsonl")
            r, tools, text = run_case(work, env, prompt, path, task["name"], guard)
            if (
                any(p.is_symlink() for p in work.iterdir())
                or {p.name for p in work.iterdir()} != set(before) | {".git"}
                or any((work / k).read_bytes() != data for k, data in before.items())
            ):
                raise RuntimeError("Unexpected workspace change")
            read = {
                (work / c["state"]["input"]["path"]).resolve()
                for c in tools
                if c["tool"] == "read" and c["state"]["status"] == "completed"
            }
            complete = read == {(work / k).resolve() for k in contents} and set(r["tools"]) == {"read"}
            score = lookup_matches if "prompt" in task else matches
            passed = score(text, task["answer"])
            r.update(
                correct=passed,
                complete=complete,
                success=passed and complete and r["finished"] and not r["tool_errors"],
            )
            results.append(r)
            print(task["name"], r["success"], r["tools"], round(r["wall"], 2), flush=True)
        guard()
