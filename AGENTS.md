# Instructions for Codex

The project rules live in `CLAUDE.md` in this directory. Read it first and follow it: status, layout, principles,
naming, types, the workflow for changes and how to test all apply to you unchanged. Do not copy its contents here, so
the two files cannot drift apart.

Where `CLAUDE.md` is written for Claude, read it as follows:

- Commit trailer: `CLAUDE.md` asks for a `Co-Authored-By: Claude` trailer. Do not claim to be Claude. End your commits
  with a `Co-Authored-By` trailer that names the model you are, or leave the trailer out if you do not know it.
- Commit identity, English-only text, one issue per commit, "Stop after every commit" (report and wait for the user's
  reply before the next change), "Do not push" and "never rewrite published history" apply to you exactly as written.
  Bump the version only when the user asks for a release.
- Run the checks from `CLAUDE.md` before you report a change as done: `uv run --extra test --with ty==1.5.0 ty check`
  and `uv run --extra test pytest -q tests/test_jaxodide.py tests/test_target.py tests/test_runtime.py
  tests/test_lowering.py tests/test_compute.py`. The tests take about 10 minutes, so start them with a long timeout or
  in the background.
