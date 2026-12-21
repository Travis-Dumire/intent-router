# intent-router

An intent router trained on CLINC150 that grows into a voiced agent with its own
original personality and a set of tools it can call.

## Stages

| Stage | Build |
|---|---|
| 1. Baseline router | Load CLINC150, split, TF-IDF + logistic regression, eval harness |
| 2. Out-of-scope detection | Refuse low-confidence requests; compare to the paper's results |
| 3. Neural network router | Small network by hand, then PyTorch; beat the baseline |
| 4. Persona model | LoRA fine-tune of a small open model in the character's voice |
| 5. Agent | Tools, voice (speech-to-text in, text-to-speech out), running as a long-lived service |

The router picks the agent's tools; the persona model only has to talk in character.
Stage 5 trains the real router on a hand-labeled set of tool requests; CLINC150 is the
practice set and benchmark.

## Environment

- Linux (WSL2). Keep the project in the Linux filesystem, not on a Windows-mounted path like `/mnt/c`.
- Python 3.14, managed by uv. Use `uv add <pkg>`, `uv run <cmd>`, `uv sync`. Never `pip install` into the system Python.
- Dataset: `load_dataset("clinc/clinc_oos", "plus")` from Hugging Face `datasets`. It is cached outside the repo and never committed.
- Served models must be small and quantized to run on modest hardware.

## Structure

```
.github/
├── workflows/ci.yml    CI: ruff and pytest on every PR
└── ISSUE_TEMPLATE/     issue templates
notebooks/              exploration and experiments
src/intent_router/      reusable code: data loading, models, the eval harness
tests/                  pytest tests, one test_<module>.py per module in src/
README.md               project front page, including the results table
```

Try things in a notebook; move code into `src/` once it works and will be reused.

## Coding conventions

Readable over clever. The code should be easy to follow for someone still learning the concepts.

- **KISS:** pick the simplest approach that works. A plain loop beats a clever one-liner that needs a comment to decode.
- **YAGNI:** build only what the current stage needs. No config systems, plugin layers, or abstractions "for later".
- **Guard clauses:** handle invalid or edge cases first and return early, instead of nesting `if`/`else`.
- **Small functions** that do one thing, with names that say what they do. No single-letter names outside short loops and math.
- **Type hints** on function parameters and return values; a short docstring on every function in `src/`.
- **Comments are rare.** Clear names come first. Comment only a non-obvious why,
  in one short line. Never restate what the code does, never comment every branch
  or step inside a function, and never leave commented-out code.
- **Docstrings are one line** unless a function's inputs or behavior genuinely need more.
- **No magic numbers:** name constants (thresholds, seeds, split sizes) at the top of the file.
- **Reproducible runs:** set random seeds wherever randomness is involved.
- **Style:** PEP 8, enforced by ruff (`uv run ruff format .` and `uv run ruff check .`) before each commit.
- **Pythonic idioms** (comprehensions, `with` blocks, unpacking) are welcome when they stay readable. When introducing one for the first time, explain it.

## Project conventions

- Every model is scored by the same eval harness. Report in-scope accuracy and out-of-scope recall at minimum.
- Tune on the validation split only. The test split is touched once per model, for the final number.
- Record each model's results in the README results table. Never invent or estimate a number.
- The persona is an original character. No film scripts or other copyrighted dialogue as training data, and no franchise names in the repo.
- Commits are signed.
- Every function in `src/` that computes a result (metrics, splits, predictions) gets a test with a small, known input.
- CI must pass before merging.

## Source control

The owner runs every Git and GitHub command that changes history (commit, push, merge,
rebase, reset, creating or merging PRs). Never run them; read-only commands are fine.
When work is ready, suggest the branch name, commit message, and PR text, then stop.

Anything Claude writes or suggests for source control (commit messages, PR titles and
descriptions, issues, branch names) carries no trace of Claude: no co-author line, no
"Generated with" footer, and no mention of Claude or AI.

The one GitHub write Claude may do is create issues (`gh issue create`), and only:

- after the owner approves that exact issue (title and body) in the conversation, every time;
- using the format of `.github/ISSUE_TEMPLATE/task.md`.

Nothing else: no editing, commenting on, closing, or labeling issues, and no milestones.

- Branches: `feat/...` or `fix/...`, short and lowercase.
- Commit messages: imperative present tense, first word capitalized, the rest lowercase
  except proper names (TF-IDF, CLINC150), no ending period, about 50 characters max.
  Example: `Add TF-IDF baseline router`. Title only, no body: the linked issue
  records what changed and why.
- PRs: title in the same style. Description is 2–4 bullets covering what changed, why,
  and how it was checked. No filler, no restating the diff.
- Issues: every branch ties to one issue; the owner creates milestones, and issues
  are created by the owner or by Claude under the rules above.
  When planning, suggest issues with a title (commit style), a 1–2 sentence goal,
  2–5 "Done when" checkboxes, and optional notes. PR descriptions end with `Closes #N`.
- No issue numbers in commit messages. PRs link issues with `Closes #N` and are squash-merged.
