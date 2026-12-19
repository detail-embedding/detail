# Contributing to Detail

Thanks for helping. This page covers setting up, running the tests, and opening a pull request.
The rules the code itself follows (schemas, storage, the hard rules) are in
[`CLAUDE.md`](CLAUDE.md), and [`DESIGN_PLAN.md`](DESIGN_PLAN.md) is the specification behind them.

## Set up

Detail uses [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer. Install uv, clone, and make an
environment as the [README](README.md) describes, then install the package with the extras the
tests need:

```
uv pip install -e ".[torch,gui,analysis,dev]"
```

CI tests a different set: CPU-only torch, `.[dev,gui,keypoints_export]` and a few packages from the
other extras (`.github/actions/setup/action.yml` lists them). Add `keypoints_export` to run the
SLEAP, DeepLabCut H5 and NWB export tests; without its packages they skip. A CPU-only torch is
enough; no test needs a GPU. On Linux, Qt also needs a few system libraries (`libegl1 libgl1
libxkbcommon0 libdbus-1-3` on Debian and Ubuntu).

### Library versions

`pyproject.toml` gives the ranges a user's install accepts; `uv.lock` names the exact version of
every library CI installs. CI installs only those versions, so a library's new release cannot turn
`main` red on its own.

- **If you change a dependency in `pyproject.toml`, run `uv lock` and commit `uv.lock` with it.**
  CI refuses a lock that no longer matches `pyproject.toml`.
- **New releases arrive once a week** as a Dependabot pull request that changes only `uv.lock`. If
  it goes red, the new release broke something: fix it on that pull request.

Then install the git hooks, once per clone:

```
pre-commit install
```

This sets up one check: **at each commit**, black and a few quick checks run on the files you
are committing, in about a second.

**Nothing runs at push.** A pre-push hook used to run the whole suite, and it gated the wrong
event — a branch is pushed many times and merged once, so it charged minutes repeatedly for a
single decision. The suite belongs at merge time: run it yourself before merging, and do not
count on CI to stop a merge. It takes a few minutes:

```
pytest -q -n auto --dist loadfile
```

If `pre-commit install` refuses because `core.hooksPath` is set, you have the older hook setup.
Run `git config --unset core.hooksPath`, then install again.

## Run the tests

**The full suite:**

```
pytest -q -n auto --dist loadfile
```

`-n auto` runs the tests in parallel, one worker per CPU core, and `--dist loadfile` keeps each
file's tests on one worker, so expensive shared fixtures are built once. The suite takes minutes, longer on a machine with fewer cores or one that is also doing other work. Without `-n auto` the same tests run one at a time and take several times as long.

**While you work, run only what your change touches:**

```
pytest -q $(python scripts/select_tests.py)
```

`scripts/select_tests.py` picks the test files that match the files you changed, plus every
guard test. When it cannot narrow honestly, it prints nothing, and the command runs the whole
suite. It is for speed while you edit; run the full suite before you open a pull request.

**By tier.** Every test is marked with what it costs. The cost mark comes from the directory it
lives in, with per-file exceptions; the `guard` mark comes from a list of files. Both are in
`tests/tiers.py`:

| marker | what it means | run it with |
| --- | --- | --- |
| `unit` | in-process, no Qt, no real workload | `pytest -q -m unit` |
| `gui` | needs a Qt application | `pytest -q -m gui` |
| `slow` | starts real worker processes, runs a real pipeline, or encodes video | `pytest -q -m slow` |
| `guard` | a check on the code itself, such as a source scan or a registry sweep; also `unit` or `gui`, never `slow` | `pytest -q -m guard` |

**The GUI tests need no display.** They set `QT_QPA_PLATFORM=offscreen` themselves, so they run
over SSH and in CI as they do on a desktop.

**Warnings fail the run.** The suite runs with `filterwarnings = error`. If your change makes a
warning appear, fix its cause rather than silencing it.

## Sign the contributor license agreement

Before your first pull request can be merged, read the
[Detail Contributor License Agreement](CLA.md) and agree to it. You keep the copyright in what
you write. You give the project the right to distribute your work, including under a different
license in future versions.

To agree, add a line to [`.github/cla-signatures.md`](.github/cla-signatures.md) in your first
pull request, in a commit you make yourself: your GitHub username, full name, the date, and the
CLA version. The **CLA** check on the pull request fails until that line is there, and names the
username it looked for. It also fails if the line is added in someone else's commit, or if the
pull request adds a line for another person or changes one already recorded: each person signs
for themselves.

If your employer or school has rights in what you write, make sure it allows you to contribute
on these terms before you sign.

## Open a pull request

1. Branch from `main`, and push the branch before your first commit, so that a later `git push`
   goes to your branch and not to `main`:

   ```
   git checkout main && git pull
   git checkout -b short-descriptive-name
   git push -u origin HEAD
   ```

   A part of a large feature branches from the feature's branch instead:

   ```
   git fetch origin && git checkout -b short-descriptive-name origin/<feature-branch>
   git push -u origin HEAD
   ```

2. Make the change. If it changes anything a user sees or types, update the matching page under
   `docs/` in the same pull request. The table in
   [`ship-a-change`](.claude/skills/ship-a-change/SKILL.md) §5 lists which page goes with which
   change.
3. Run `pytest -q -n auto --dist loadfile` and read the last line (the pass count), not just the
   exit code.
4. Open the pull request and fill in its template (`.github/pull_request_template.md`; GitHub
   fills it in for you). The top says why, what changes for a user, what it costs and how to
   try it; the collapsed block below holds the detail, including which command you ran and its
   result line and, if you fixed a bug, what test now fails without your fix. If it fixes an
   issue, keep `Closes #N` on its own line. A part's pull request goes into its
   feature's branch, `gh pr create --base <feature-branch>`; without `--base` it goes to `main`.

A fix is expected to cover the kind of bug, not only the one instance you hit. The
[`fix-the-class`](.claude/skills/fix-the-class/SKILL.md) procedure describes how, and
[`docs/recorded_classes.md`](docs/recorded_classes.md) lists the kinds already guarded against.

## Issues

- **Issues are for bugs, docs problems and feature requests** (the forms under **Issues**), and
  for work a maintainer is about to start. The maintainers keep their own ideas and later work as
  notes on a project board, not as issues.
- **Before fixing a bug from an issue, reproduce it on `main`**, with a failing test where you
  can. If it does not reproduce, say so on the issue, with the platform you tried, instead of
  changing code. A bug reported from another operating system or a GPU machine may reproduce
  only there, so "not on my machine" leaves the issue open.
- **A pull request names the issue it fixes** with `Closes #N` on its own line. When it merges
  into `main`, GitHub closes the issue.
- **A large feature is one issue with a sub-issue for each part.** Each part is a pull request into
  the feature's branch that names its own sub-issue with `Closes #N`; the feature branch's pull
  request into `main` names the feature's issue. GitHub ignores `Closes` in a pull request into any
  branch but `main`, so `.github/workflows/close-part-issues.yml` closes a part's sub-issue when
  the part merges.
- **Check an issue's *Depends on* section before starting it, and again before merging.** If an
  issue listed there is still open, wait for it.
- **The person doing the work is the issue's assignee.**

## Make a release

A release is a commit on `main` with a number (`v1.1.0`), a section in the
[Release notes](docs/changelog.md) and a label in git (a tag). Only a maintainer makes one.

Nobody waits for a release to get a change: users update with `git pull`, and the app's Version
History lists every merged change by its pull request title. A release is the summary of what
changed since the last number, in a user's words.

**The notes are written here, when the release is made. A pull request does not add a line to
`docs/changelog.md`**: every open branch would be editing the same lines.

1. List what merged since the last release. On `main` each line is one pull request's title:

   ```
   git fetch origin --tags
   git log --first-parent --format='%cs %s' <last label>..origin/main
   ```

   `git tag --list 'v*' --sort=-v:refname` prints the labels, newest first.

2. On a branch, add a `## vN.N.N` section at the top of `docs/changelog.md`, above the last
   release. Write it for someone who uses Detail: what they can now do, what no longer goes
   wrong, and anything they must do when they update. Each bullet opens with a bold sentence
   that says the change. Leave out what a user cannot see (tests, CI, internal docs). The voice
   rules are `docs/docs_design.md` §5.

3. On the same branch, set the number in its three places:

   | file | line |
   | --- | --- |
   | `pyproject.toml` | `version = "N.N.N"` |
   | `detail/__init__.py` | `__version__ = "N.N.N"` |
   | `uv.lock` | the `version` line under `name = "detail"` |

   Change that one line of `uv.lock` and nothing else. `uv lock` does it, but a uv older or newer
   than the one that wrote the file rewrites other lines too; if it does, put them back and edit
   the line by hand. CI refuses a lock whose number trails `pyproject.toml`.

4. Run `pytest -q tests/test_release_notes.py`. It fails until the page's first section is the
   new number, every section is a release with at least one bullet, and the three copies of the
   number agree. This test is what makes the notes part of the release: the number cannot move
   without them.

5. Open the pull request and merge it as usual.

6. Label the commit it merged as, and push the label:

   ```
   git tag -a vN.N.N <merged commit> -m "Detail vN.N.N"
   git push origin vN.N.N
   ```

No rule for choosing the number is written yet; the maintainers decide it for each release. If the
release changes what a writer puts in a stored file, its stored sample set is named after this
label (`DESIGN_PLAN.md` §28, *The stored samples*).

## Public and private work

All work happens on feature branches and reaches `main` of the public repository,
`github.com/detail-embedding/detail`, when it is ready: directly, or as a part of a large
feature's branch.

A branch pushed to the public repository is visible to everyone. A feature that must stay
secret until it is ready keeps its branch in the private repository instead. That is the
private repository's only purpose.

### Step 1: which repository is this?

Run `git remote get-url origin`.

| `origin` is | you are in |
| --- | --- |
| `github.com/detail-embedding/detail` | the **public repository** |
| anything else, and `git remote get-url upstream` is `github.com/detail-embedding/detail` | the **private repository** |
| neither | unknown: stop and ask |

### Rules in both repositories

- A feature branch holds one piece of work: one feature, one fix, or one docs change.
- Start it from `main`, or, for a part of a large feature, from that feature's branch. Merge
  `main` into it regularly; a part merges its feature branch into it instead.
- Unfinished work stays off `main` until it is ready (a large feature's finished parts wait on its
  feature branch). Do not merge it into `main` early and hide it; `surfaces.HIDDEN` is not for
  work in progress.
- Never commit credentials or unpublished data.

### Rules in the public repository

- Use it for everything that can be seen while in progress, including every bug fix.
- A feature branch merges into `main` through a pull request; a part of a large feature merges
  into the feature's branch through a pull request.
- A large feature may be built on a feature branch from `main` whose parts are pull requests into
  it. The feature branch merges to `main` once, when the feature is complete, so `main` only ever
  holds whole features.
- A maintainer may merge their own pull request once every required check passes; a second
  maintainer's approval is welcome but not required. Every other pull request needs a
  maintainer's approval before it merges.
- Never name work from the private repository in a commit message, pull request or issue.

### Rules in the private repository

- Use it only for a feature that must stay secret until it is ready.
- `main` here is an exact copy of the public repository's `main`. Never commit to, merge into,
  or push to it. Update it only by fast-forwarding from `upstream/main`.
- A feature branch here never merges into `main` here. When it is ready, it moves to the public
  repository (below).
- A feature that needs another secret feature starts from that feature's branch. They then move
  to the public repository in that order.
- `integration` is a scratch branch for testing several secret features together: `main` plus
  those feature branches. Rebuild it from `main` when a feature changes. Never commit to it
  directly, start a branch from it, or push it to the public repository.
- Never push to the public repository from here, except as below.

### Moving a finished feature from the private repository to the public repository

Only a maintainer does this. An agent does it only on an explicit instruction.

1. Merge `main` into the feature branch. CI must be green.
2. Give the branch a neutral name. The name becomes public.
3. Read the full diff against `upstream/main`. Anything pushed to the public repository is
   permanent.
4. Push that one branch to the public repository and open a pull request there.
5. CI must be green on the pull request. The maintainer who opened it may then merge it.
6. After it merges: fast-forward `main` in the private repository, delete the feature branch
   there, and rebuild `integration`.

## Report a bug

Use the bug report form under **Issues**. It asks for the output of `detail doctor`, so run that
first. [`docs/bug_reports.md`](docs/bug_reports.md) explains what to capture before it is lost,
starting with the terminal output. Filing from a terminal, where `gh` cannot fill in the form,
use [`.github/bug_report_body.md`](.github/bug_report_body.md) instead.

Questions go to **Discussions**, not Issues. Report a security problem privately, through
**Security ▸ Report a vulnerability**, never in a public issue.
