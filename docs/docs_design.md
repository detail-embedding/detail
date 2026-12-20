# DETAIL — Documentation Design

`docs/docs_design.md` is the authoritative specification for the **documentation system** —
how user-facing docs are structured, written, generated, surfaced across the app's surfaces,
and kept from drifting from the code. It stands alongside `DESIGN_PLAN.md` (schemas and
pipeline behavior) and `docs/gui_design.md` (GUI design) as an agent-facing source of truth:
dense and rationale-heavy, written for the Claude agents and human contributors who *develop*
the docs, not for end users. Read the section that governs a change before making it.

## Sections

1. Purpose, scope & relationship to other docs
2. Documentation tenets
3. Audiences & surfaces
4. Information architecture — the target site, Diátaxis within sections, per-type page templates
5. Authoring conventions & voice
6. Visual media discipline
7. Single source → every surface (API / CLI / GUI)
8. The docs site: tooling & build
9. Anti-drift, testing & maintenance
10. Current state & roadmap

---

## 1. Purpose, scope & relationship to other docs

**What this doc is.** The source of truth for *how DETAIL is documented*. Where
`DESIGN_PLAN.md` says what the system does and `gui_design.md` says how the GUI is built, this
doc says how all of that is explained to the people who install, use, script, and contribute
to the tool — the information architecture, the writing conventions, the code-to-docs
generation mechanisms, and the rules that keep docs true as the tool changes. It is itself
internal (agent-facing), keeps the dense spec voice, and is **not** published to the docs
site.

**In scope** — this doc governs:

- The **user-facing docs**: `README.md` and the docs **site** built from `docs/` (concepts,
  guides, reference, and the destinations §4 prescribes).
- The **code-integrated docs**: API docstrings, CLI `--help`, and GUI help — all
  generated from one source per §7.
- The **public contributor docs** (`CONTRIBUTING.md` at the repo root, the "Contributing"
  destination): how an outside contributor sets up a dev environment, runs the checks, and
  submits a change.
- The **tooling and conventions** for all of the above (§4–§9).

**Out of scope** — this doc does *not* govern the *content* of the internal specs themselves
(`DESIGN_PLAN.md`, `gui_design.md`, `backend_overview.md`). Those are
agent-facing, keep their own voice, and are not user docs. This doc may reference them, and §7
defines a contract they help satisfy, but their prose is theirs.

**Relationship to the other specs (and precedence).**

- **`DESIGN_PLAN.md`** — the authority on *what the system does* (schemas, dtypes, layouts,
  behavior). Docs *describe* what it specifies. On any conflict about system behavior,
  `DESIGN_PLAN` wins and the doc is corrected to match; this doc governs only *how* that
  behavior is documented.
- **`docs/gui_design.md`** — the authority on GUI *design* (screens, flows, widgets). The
  in-GUI help *widget* — where the description panel sits, how it is laid out — is specified
  there; the docs *contract* it renders (every config field carries a label and help on its config
  model; essential guidance is never tooltip-only — §7) is specified here. The two cross-reference; neither
  restates the other.
- **`docs/backend_overview.md`** — internal architecture narrative; a *source* the docs draw
  from, not a thing this doc governs.

**Relationship to `CLAUDE.md`.** `CLAUDE.md`'s "User-Facing Documentation" section today
carries the operational doc rules (the terse, command-first voice; surface parity; "a change
ships its docs in the same change"). Those rules live **here** in full — this doc is the single
home, so they cannot diverge between two files. `CLAUDE.md` keeps only a short pointer to this
doc plus the must-do operational checklist an agent needs every session (update the right doc
when a change touches the CLI / GUI / API / install / pipeline; keep surface parity). When the
`CLAUDE.md` checklist and the detail here disagree, **this doc wins** and `CLAUDE.md` is trimmed
to match. (`CLAUDE.md` has been trimmed to that pointer + checklist — done.)

**The user-facing vs internal inventory.** `mkdocs.yml` is the list; this paragraph says where
to look rather than copying it:

- *User-facing* (governed here): `README.md`, `CONTRIBUTING.md`, and every page in `mkdocs.yml`'s
  `nav`, generated pages included.
- *Internal* (agent-facing, not user docs): `DESIGN_PLAN.md`, `CLAUDE.md`, the skills, and every
  file under `docs/` that `mkdocs.yml`'s `exclude_docs` matches: the specs (`gui_design.md`,
  `export_design.md`, `chart_design.md`, `backend_overview.md`, this file), the agent docs
  (`how_we_work.md`, `recorded_classes.md`, `package_map.md`, `bug_reports.md`), and the
  `*-intro.md` / `modules/_intros/` snippets that generated pages inline.
  `tests/test_docs_nav.py` holds every file under `docs/` to one side or the other.

---

## 2. Documentation tenets

The non-negotiable invariants of the documentation system. A violation is a **bug**, not a
style preference — this is the line between §2 and §5: these tenets are invariants, the §5
authoring conventions are house style you bend case by case. Each tenet is stated once here
and elaborated by a later section.

1. **Reference is generated from code, never hand-maintained.** The API reference comes from
   docstrings, the CLI reference from the `click` app, the parameter reference from each
   module's config model (§7). If a fact can be generated from the source, it is — a hand-written
   reference table drifts the moment the code changes.

2. **One source per parameter.** A config field's label, help, units, valid range, and default
   are defined exactly once — in the module's config metadata — and rendered to every surface.
   No surface (GUI, CLI, reference page) restates them; each reads the one source (§7).

3. **Surface parity for docs.** A user-facing capability is documented on every surface a user
   reaches it through — Python API, CLI, and GUI — the docs mirror of the code surface-parity
   rule. An intentional omission from a surface is recorded with its reason, not left as a
   silent gap.

4. **A change ships its docs.** Any change that alters what a user sees or types — a CLI
   option, a GUI screen, an API signature, an install step, a parameter — updates the relevant
   doc or metadata in the *same* change. Fixing the doc is part of the change, not a follow-up.

5. **One Diátaxis type per page; no empty buckets.** Every page is exactly one of tutorial /
   how-to / reference / explanation (§4), never a blend — mixing the four is the root of most
   bad docs. And no structural placeholder is created with nothing in it; a section appears
   when it has real content.

6. **Docs build in CI.** `mkdocs build --strict` (a broken link or reference fails the build) runs
   in CI (the `docs` workflow) alongside `black --check` and `pytest`; the per-parameter
   documentation test and the other anti-drift tests run in `pytest` (§9). Executable snippets are
   a planned addition. A doc that doesn't build is a failing build.

7. **Ground examples in what exists today.** Every command, screen, and code sample is one that
   works in the current tool. Not-yet-built features are marked *planned*, never documented as
   working — a doc describing a capability the code lacks is a bug.

---

## 3. Audiences & surfaces

The docs serve three reader personas across five surfaces. Every piece of content is written
for a named persona reaching it on a named surface — content that serves no persona, or that a
persona can't reach, is the failure this section guards against.

**Personas.**

- **Operator** — installs DETAIL and runs the pipeline through the GUI or CLI; does not
  script against the API. Reaches for: installation, getting-started, the concepts / mental
  model, the GUI and CLI guides, troubleshooting.
- **Scripting user** — drives the Python API to batch, integrate, or extend a run
  programmatically. Reaches for: the API reference, runnable examples / recipes, concepts.
- **Contributor** — adds a module, tracker, model, or importer, or fixes a bug. Reaches for the
  public **Contributing** guide (`CONTRIBUTING.md`: dev environment, the format + test gate, the
  PR workflow), which then points *into* the internal specs for deep architecture. Boundary: the
  Contributing *guide* is public (at the repo root today, a site destination once one is added,
  §4); the internal specs (`DESIGN_PLAN.md`,
  `gui_design.md`, `backend_overview.md`) stay internal and are linked, not published.

Claude agents are a fourth reader, but they are served by the internal specs + `CLAUDE.md`, not
the user site; making the *site* AI-consumable (an `llms.txt` / clean-markdown surface) is a
roadmap item (§10), not adopted now.

**Surfaces** — where doc content appears:

- **The docs site** — the primary home; serves all three personas through the §4 information
  architecture. Built from `docs/` (§8).
- **`README.md`** — the repo front door: install + a short quick-start that points into the
  site, not a substitute for it.
- **CLI** — `--help` on every command; the in-terminal reference, generated from the `click` app
  and the config models (§7).
- **GUI** — a `?` beside every config field and an **Info** button in the top bar for the page
  on screen (`gui/help_ui.py`, `detail/help.py`). Each opens a popover showing that field's or
  page's section of the shipped docs, with an **Open full docs ↗** link (§7 contract).
- **Docstrings** — the single API-reference source: they feed both the site's generated API
  reference (mkdocstrings) and IDE hovers, so one docstring serves two surfaces.

**Docs surface parity (Tenet 3, made concrete).** A capability reachable through the API, the
CLI, *and* the GUI is documented on each of the three. For parameters this is automatic: the
one config-model source (§7) renders to the CLI `--help`, the GUI `?` (the field's entry on its
module page), and the generated reference together — so parity is a property of the mechanism, not a
thing a writer maintains by hand. A capability intentionally absent from a surface is recorded
with its reason (e.g. `docs/cli.md`'s "Not in the CLI").

**Persona × surface** (primary use):

| Surface           | Operator | Scripting user | Contributor |
| ----------------- | :------: | :------------: | :---------: |
| Docs site         |    ●     |       ●        |      ●      |
| `README.md`       |    ●     |       ●        |      ●      |
| CLI `--help`      |    ●     |       ○        |      ○      |
| GUI `?` / Info    |    ●     |                |             |
| Docstrings / IDE  |          |       ●        |      ●      |

(● primary · ○ occasional)

---

## 4. Information architecture

This section prescribes the **target site navigation** — the concrete top-level destinations
the docs build toward — and the discipline for organizing content within them. Diátaxis
(tutorial / how-to / reference / explanation) governs *within* a section; it is **not** the
top-level menu. Almost no well-run docs site exposes the four Diátaxis words as tabs — they use
a workflow spine with the four types applied inside. We do the same.

**The tabs, and what goes in each.** The header has five tabs, one per question a reader
brings: *does it fit me*, *how do I install it*, *how do I use it*, *why does it work this way*,
*what exactly does this do*. Their names must not sound alike: an earlier nine-tab header
(Guide, How to, Manual, Concepts, Modules, Reference, Known issues and two more) left a reader
guessing between five that all meant "help". This table is the live top level of `mkdocs.yml`,
in order. `tests/test_docs_nav.py` reads it and fails when the nav's top-level names are not
exactly these, so a new or renamed tab is defined here before it ships.

| Section | What goes in it | The test for a page | What does not |
| --- | --- | --- | --- |
| Home | the landing page, in this order: the five pipeline steps as small picture cards (no heading), each card a link to its stage page; centred under them, a larger welcome line, the tick-list of who Detail is for on one line, and two buttons, a solid **Install Detail** and an outlined **See what it does →** (Using Detail); the platform caveat in a small box, then **Getting help** (a plain paragraph: Detail is under active development, a link to update it, and the issues page), **Support Detail** and **News** as sections | is it the one page that routes a new reader, and does it decide "does this fit me?" in one screen? | steps, badges, news, rows of buttons, a list of links the header tabs already give |
| Installation | **Install** (`docs/user-guides/index.md`): one card per computer, a tick-list of what you need, the Mac caveat in a small box, then how to check for an NVIDIA GPU (Windows and Linux tabs) and the hardware and disk-space tables. Then one install page per computer: Windows, macOS, Linux; then **Configure Detail** (`docs/user-guides/configure.md`), which every install page ends on, so it is the next page after Linux. Last, **Launch and update** (`docs/user-guides/launch-and-update.md`): how a returning reader starts Detail again and updates it, in Windows, macOS and Linux tabs; the install pages link to it instead of repeating it. It comes after the install pages so a new reader does not meet it before installing. A page that moves keeps its old address: add a row to `MOVED_PAGES` in `detail/docs_moves.py`, and `scripts/gen_docs_moved_pages.py` writes a forwarding page there | does it get a reader from a new computer to a running, configured Detail, and back to it later? | anything else after setup is done; the guide's path, example or task list (they are under Using Detail) |
| Using Detail | opens on its index (`docs/how-to/index.md`): a bold line for a new reader, with **your first experiment →** as a plain link to stage 1, a bold line for a reader looking for one task, then numbered stage cards (number, where it is in the app, a **GPU** tag, one line, its tasks) that are both the first-experiment path and the index; one small line on the order. Then one **stage page** per card (`docs/how-to/<stage>.md`) | see *The stage pages* below | a screen's full description; CLI commands; the deep *why* |
| Core concepts | why it works this way: the pipeline, the vocabulary, the methods; with the generated catalogs (Input images, Embedding models, Measures) and the Glossary | is it readable away from the tool, with no steps? | steps and button names |
| Reference | what each thing is, to look up: **App screens**, **Using the CLI** and **Tools** (written by a person, laid out the way the tool is); **Module settings** (one generated page per module); the generated **Parameters**, **CLI commands**, **Python API**, **Manifest**, **GUI requirements**; **Stored files** (`docs/stored-files.md`, written by a person): what the number on a file means and what each message about a file means; and **Troubleshooting** (`docs/troubleshooting.md`): problem → answer lookup, one `##` per problem | is it organised by screen, command or setting, not by goal? would a reader search it rather than read it through? | a step-by-step path to a goal |

**Release notes is in no tab.** `docs/changelog.md` says what changed in each labelled
release, newest first, one `##` per release. Every page's footer links to it, beside the version
the docs describe (§8), so it is one click from anywhere; as the last entry of the Reference
tab's list it was a page nobody found. It is the one user page outside the nav
(`not_in_nav` in `mkdocs.yml`).

**The stage pages.** One page per stage card, laid out like an install page: a title, a
larger opening line, then one `##` section per task, in the order the tasks are done. A
section is a task: its steps live there and only there. The pages follow no example
experiment: nobody can download its videos, so its names and numbers only added reading, and
advice that held for any experiment stayed as plain sentences. A new reader follows the cards in
order. **Compare groups** (`docs/how-to/compare-groups.md`), stage 9, also holds reading a run's
measures and finishing it, which a behavior scan and a clustering share.

| Kind | What it is | The test for a page | What does not |
| --- | --- | --- | --- |
| Stage page (`docs/how-to/<stage>.md`) | every task of one stage, one `##` section each | does each `##` name one task a user does, finished in 3 to 7 steps? | a task from another stage; a screen's full description (Reference) |

There is no Known issues page: a limitation is documented where a user meets it, and the Home
page sends readers to the issues page. Its old address forwards there.

**One home per task.** These four rules keep a task from being written twice:

1. **A task's steps live in its section of a stage page, and only there.** Reference and
   Concepts link to the section; neither repeats its steps.
2. **Every task is on the Using Detail index** (`docs/how-to/index.md`), linked by its
   section's anchor from its stage's card, and every stage page is in the nav under
   **Using Detail**. The index has cards only, no task table: the nav, the pages' own
   contents column and search already list every task, and a second list repeats the cards.
3. **Stage pages are app-only.** CLI usage lives in Reference › Using the CLI; a page
   links there instead of repeating it.
4. **They link out for depth**: the *why* to Concepts, every setting to Reference › Module settings,
   a screen's every control to Reference › App screens or to the page's own section for that screen, with its control
   table.

The step-by-step **Workflows** section that came before the user guides was retired because
three of its five pages repeated chapters 1 and 2. The chapters then held every step
themselves, and grew to 2,000 to 6,300 words each with 8 to 23 collapsed boxes, too long to
find one task in. Their steps moved to how-to pages, one task each, and the chapters became the
ordered path through them. That left 44 task pages and 8 chapters linking the same tasks twice;
the task pages became sections of one page per stage, the chapters went (the numbered cards on
the index are the path), and the example's values, briefly kept in boxes in the sections, went
too.

**Planned destinations.** Named here, created when the trigger fires, and added to the table
above in the same change:

```
Migration & version policy  schema_version / layout migrations + support policy   ← first breaking schema change
About                       license, citation, acknowledgements
```

Contributing already exists, as `CONTRIBUTING.md` at the repo root; it is not in the site nav.

**No empty buckets (Tenet 5).** The live `mkdocs.yml` contains only sections that have content.
A planned destination is added the moment its trigger fires — never as an empty placeholder.

**Diátaxis mapping.** Stage pages = how-to, with the tutorial folded in (the numbered cards are
its path); App screens, Using the CLI and Tools = reference a person wrote, organised by
surface; Core concepts = explanation; Module settings and the rest of Reference = generated
reference. Installation is a tutorial per computer. A side-menu group holds one kind of page: the earlier "Guides" section blended a walkthrough with task lookup, and that blend
is what let the same task be written in three places. The **Glossary** is reference-type but
sits under Core concepts, where a user meets the vocabulary while learning; it is user-facing (term
→ definition), distinct from the internal writer word-list (§5).

**Reference structure.** One **Reference** section with sub-pages, not a separate site:

- **Python API** — generated by mkdocstrings from docstrings (§7).
- **CLI commands** — generated by mkdocs-click from `detail.cli:main` (§7).
- **Parameters** *(live)* — `reference/parameters.md`, generated from each module's pydantic config
  model (§7): the reference the CLI and GUI share. The IA guarantee — *a single generated parameter
  reference* — holds; the GUI tooltips and CLI `--help` read the same field metadata, and each
  module's own page (Reference › Module settings) renders the same fields with an anchor per field, which
  is what the GUI's `?` opens.
- **Manifest** — `reference/manifest.md`, the bulk-import format, generated from
  `storage/manifest.py` and the `STREAM_IMPORTERS` registry (`scripts/gen_docs_manifest.py`).
- **GUI requirements** — `reference/gui-requirements.md`, generated from the predicates in
  `detail/gui/requirements.py` (`scripts/gen_docs_requirements.py`).

**Per-type page templates ("anatomy of a page").** Every page declares its type and follows that
type's skeleton:

- **How-to** (a stage page's section) — a heading that names the task; the minimal ordered steps to it; may branch on
  real forks; assumes the reader knows why they want it; does not teach. Its shape is in §5.
- **Reference** — austere and complete; led by the code, not the reader; generated where possible
  (Tenet 1); consistent structure across entries (signature / parameters / returns for the API;
  options for the CLI; label / help / units / range / default for parameters); no narrative.
- **Concept (explanation)** — open with a one or two sentence definition, then the minimal mental
  model and how the pieces relate. Prefer showing (a table, an example, generated output) over
  prose; put the deep *why*, trade-offs, and how-to-choose in linked how-tos or Reference, not here.
  A page that is a catalog of registered options is generated from its registry (§7), not
  hand-written. Readable away from the tool.

---

## 5. Authoring conventions & voice

House style — bendable case by case, unlike the §2 tenets. **Baseline:** for any mechanic not
specified here, follow the [Google developer documentation style guide](https://developers.google.com/style).
This section records only our voice, our deviations, and our word-list — not a full grammar
manual.

**Voice & tone.** Simple, concise, clear. Minimize word count; maximize clarity; no jargon —
prefer the ordinary word (see word-list). Address the reader as "you"; imperative for steps.
Register matches the page type: tutorials plain, how-tos imperative, reference austere, concepts
explanatory. **Personality or playful wording is added by human edit only — never an agent
default.**

**Terseness. Show, don't tell.** Open a page with a one or two sentence definition, then show the
content: a table, an example, or generated output. Add only the mental model a reader cannot get
from the thing itself. Cut any section whose job is to explain *why it matters* or *how to choose*;
if a reader needs that, link a how-to or the Reference. A section that exists only to explain is
what makes a page too wordy, so delete it. The Input images page is the model: two sentences, then a
generated table.

**Overview lead.** An overview or headline names what the user provides and what is supported (the
input, the options), not only what the tool does, in short declarative sentences. Example: "...based
on user-provided ground-truth labels. Point and state annotations are supported." Prefer a few short
sentences over one long clause-stacked sentence.

**The stage page shape.** Every page under `docs/how-to/` (except its index) is built the same
way, and every `##` section on it is one task, so a reader who has seen one can scan any other.
`tests/test_docs_how_to.py` checks the parts marked *checked*, per section.

```
# Configure a recording                      the stage
One or two sentences.                         the larger opening line
## Calibrate distance                         a heading that names the task (each ## is one)
**Use this when** you want speeds in mm.      one line: when to use it         (checked)
**Where:** a recording › Edit scene geometry… the menu path, in the app's words (checked)
1. Click **Edit scene geometry…**.            3 to 7 steps, 10 to 20 words each (checked: 3 to 7)
2. ...
![...](the one place the user chooses)        0 to 2 pictures before the Check (checked)
| # | Control | What it does |                 the new controls in that picture, one row each
**Check:** what the user sees when it worked. (checked)
### Choosing the two points                   the why, under a plain heading
### The Scene geometry editor                 a screen: its picture, then its control table
### If distance calibration doesn't work      the fixes; unique on the page, so links hold
## Copy a setup to other recordings           the next task
```

- **Nothing is collapsed.** No `???` box on a stage page (checked): what a reader needs is in
  view, under a heading that names it in the app's words ("If the camera moves", "The Scene
  geometry editor"), never "About this step" or "What everything on this screen does". A
  `!!! note` is for a real fork ("Different cameras? Don't copy.").
- **A screen's controls are a table**, right under its numbered picture: `| # | Control | What
  it does |`, one row per marker, the control in bold as the app spells it. It scans faster
  than a list, and `tests/test_user_guide_legends.py` counts its rows against the picture.
- **Target 300 to 600 words a section.** A section that shows a whole screen (the editor's 26
  controls) runs longer, in its table; prose past 600 usually means it holds two tasks: split it.
- **Steps are one action each**, in the app's words, with button and field names in bold as
  the app spells them, `…` included.
- **A picture in the steps only where the user must choose something** (where to click on the
  frame, which boxes to tick). A screen that only needs naming is named, not shown. A whole
  screen's picture and table go in a section after the Check.
- **No "Next" line that repeats the footer.** The footer already links the next page in the
  nav. Write one only where the next step differs: a fork ("Recorded data? Add a stream.
  Otherwise, Detect and track.") or a jump to another stage.
- **No example experiment.** The steps are for any experiment, and so is every sentence: no
  example's names, numbers or run ids, and no `!!! example` box (checked). Advice that holds for
  any experiment is a plain sentence where it applies.

**Don't hand-write what code owns.** When a page documents a set the code defines (a registry of
options, a config's parameters), do not restate details that drift:

- **No count of a generated set.** Never write "the five methods" or "the other four"; the set
  changes and the prose goes stale. Write "the methods", "the others", or let the generated table
  carry the count.
- **No hard-coded defaults, bounds, or types.** A config model owns these (§7). Pull the default
  into the generated page from `describe_config`, or link the Parameters reference. A literal `0.5`
  typed in prose is a latent bug.
- **State the scope of a shared control.** When an option applies to only some entries on the page,
  say which ("the windowed matchers only", "`soft_knn` only"), not only what it does. A reader asks otherwise.

**Grammar & mechanics** (deviations/emphases over the baseline):

- Sentence-case headings.
- Present tense. Active voice and second person for steps and instructions; an overview or concept
  describes the system in the third person, where passive is fine when the actor is the system or
  unimportant ("Point and span annotations are supported").
- Procedures are numbered steps, one action per step.
- No em dashes (`—`). Use a comma, a colon, parentheses, or two sentences instead.
- Admonitions: `note` = aside, `tip` = optional shortcut, `warning` = data loss or a
  hard-to-reverse action. Don't stack them; don't use them for normal prose.

**Terminology / word-list.** The single source for *writing* choices — distinct from the
user-facing Glossary (§4), which defines domain terms for readers. Add a row when a term is
settled; `tests/test_docs_voice.py` parses this table and fails on a banned term in a
user-facing page, so a new row arms the check. §9 names the rows it does not enforce yet,
and why.

| Use | Not | Why |
| --- | --- | --- |
| this is easy to get wrong | footgun | plain language |
| the cause | smoking gun | plain language |
| the problem / the issue | "smell" | plain language |
| video part | (calling it a recording) | a recording has many parts |
| recording · run · job | (used interchangeably) | distinct concepts — keep separate |
| product name via `site_name` (§8) | scattering the literal name in prose | provisional placeholder — a rename must be one change |
| Detail | DETAIL (all caps) | it is a name, not an acronym; checked case-sensitively by `tests/test_product_name.py` |
| substantial / detailed / significant | meaty | plain, precise wording |
| built-in / native / fully supported | first-class | jargon |
| comma, colon, parentheses, or two sentences | `—` (em dash) | reads as agent-written; restructure the sentence |
| evaluation | eval | spell out the abbreviation in prose |
| state annotation / point annotation | "span annotation" (a doc-only synonym) | use the code's established term (`state` / `point` mode), glossed in plain English; a parallel doc term diverges from the codebase and invites a rename |
| the embedding run / the model + input configuration | recipe | internal jargon; name the concrete thing |

**Links & cross-references.**

- **Name it, link it.** When you point the reader to a file — the `README`, a spec — link it, and
  make the **link text the file name in `code` formatting**: `` [`README`](url) ``, not
  `[the experiment README](url)`. Only the file name is the link; surrounding words stay prose. A
  named file with no link is an error. Files outside the site link via their **absolute GitHub
  URL** (the site can't resolve `../` paths). Navigation to a site *page* instead uses the page
  title as the link text (`[Concepts](concepts.md)`), not the file name. (Literal paths the reader
  types, like a config file, are not pointers and need no link.)
- Relative links within the site; no bare URLs in prose.
- Link *to* the reference or concept instead of restating it (one source, not two).
- Descriptive link text naming the destination; never "click here" or "this".
- The *why* goes to Concepts, the *how* to a how-to, the *facts* to Reference.

**Code samples & command formatting.**

- The command is the instruction: a short lead-in line, then its own fenced block. Don't narrate
  what an obvious command does.
- Give a check, not a lecture — for a conditional step, hand the reader a command that reveals
  whether they need it (`python -c "…"`), not an explanation of the mechanism.
- Cut the why — no rationale paragraphs or reassurance; a load-bearing *why* goes in a one-line
  `#` comment inside the block, or is dropped.
- One action per block.
- Shell commands on a **single line** — no backslash line-continuations (easy to copy).
- Real text, never a screenshot of text or output.
- Examples run, and are tested where feasible (§9).
- One capability across surfaces: content tabs (GUI / CLI / API), not three prose blocks.

**Accessibility & inclusive language.**

- Images: intent-focused alt text (≤ ~155 chars, no "image of"); decorative images `alt=""`
  (§6 covers media in full).
- Descriptive link text (above) is also an accessibility rule.
- Video: captions plus a transcript.
- Bias-free language per the baseline.

---

## 6. Visual media discipline

Text-first. An image appears only when prose can't carry the point; never an image of text, code,
or terminal output — use real text (images of text aren't searchable, accessible, or
translatable).

**GUI images are auto-rendered, not hand-captured.** Each documented screen is rendered to a PNG
by `QWidget.grab()` from the offscreen GUI test harness, with fixed sample-data fixtures. The
committed PNG is both the published image and the "golden" reference. Live or interactive
embedding of the Qt GUI in the browser is out of scope (native Qt; WASM / streamed recordings are
impractical with the scientific dependencies).

**Show what the user chooses, not where they are.** A how-to page names where a task is in its
**Where:** line and its steps, in the app's words, and shows a picture only where the user must
choose something (§5: 0 to 2 before the Check). When a picture shows a click, the
control is marked by a drawn **highlight box**: drawn by the harness from the widget's geometry
(`_save_window` boxes a button by its label, `_save_tree_window` a sidebar tree node), never
hand-painted onto the image, in a high-contrast accent (vermillion) kept distinct from the
in-UI status colours (§ GUI style). A dialog is cropped tight (`_save`). All images come from
`scripts/gen_docs_screens.py`. *(This replaced "every step that navigates carries two images,
the full window and then the dialog": with every task's steps in one chapter, that rule gave a
chapter up to 15 pictures.)*

**Fixtures, not the user's machine.** Every screen renders from a throwaway experiment built in a temp
dir from the committed sample-data fixtures, never the reader's real workspace — point
`locations.experiments_root` at the temp dir so the sidebar lists only that experiment. A committed
screenshot must never bake in a local path or username: set display-only fields (a file picker's
path, a queued video) to a neutral value (e.g. `/data/…`). Check this on any new screen.

**Change trigger → agent review-list.** CI re-renders each screen and compares it to the golden
(tolerant diff; goldens generated in CI / Linux for determinism — §9). On any change it flags the
screen and emits a review-list keyed to the docs page(s) that embed it, so an agent (or human)
checks whether the surrounding prose is now stale. The test mechanism is specified in §9.
**Status:** the first documented screens landed the **renderer** —
`scripts/gen_docs_screens.py` grabs each screen headless and writes a
**committed** PNG the docs embed — but chose the simpler committed-PNG path (Option 1) over the
golden-compare trigger, which is deferred (§9, §10). A GUI change is caught by rerunning the
generator, not yet by a failing test. For an undocumented screen, still prefer text.

**Stills.** Crop tight; strip irrelevant UI (a simplified shot changes less often). Annotate with
numbered callouts keyed to the body text — never sentences baked into the image; annotation marks
meet 3:1 contrast.

**User guides and how-to pages (`docs/user-guides/`, `docs/how-to/`): every new screen
numbered, every number described.** These pages are for non-specialists and are read on phones
and as PDFs, so each screen or dialog shown for the first time carries numbered markers on every
control (`_number_screen` in `gen_docs_screens.py`, whose coverage check refuses a screen with an
unnumbered visible control) and is followed by its legend, **one entry per marker**: on a how-to page a `| # | Control | What
it does |` table right under the picture, in a section named for the screen. A line describing two
markers renders as one item and shifts every line after it: the generator records each image's
marker count in `docs/assets/user-guides/callouts.json`, and `tests/test_user_guide_legends.py`
fails when a legend's numbers are not 1 to N. The pages also name the exact terminal for every
command (PowerShell, Terminal), and say when the demo's inputs (example marks, clips, cut-offs, labels) were the
author's own rather than careful scoring.

**Motion.** A GIF only for a brief silent loop; a captioned video with a transcript for a narrated
procedure. Auto-playing motion over five seconds needs a pause control.

**Alt text & location.** Intent-focused alt text per §5; decorative images `alt=""`. Media lives
under `docs/assets/`, named for what it shows.

---

## 7. Single source → every surface

A parameter's documentation is written once and reaches every surface (Tenets 1–3).

**The config model — the per-parameter contract.** Every config option is a field on its
module's **pydantic v2 config model** in `detail/configs/` (see the `CLAUDE.md` Hard Rule and
`DESIGN_PLAN.md` §6.5): one `Field()` carries the type, bounds, default, the `description` (the
help), and, via `json_schema_extra`, the label, unit and presentation hints, feeding validation,
the Qt form, the `click` `--help`, and this reference from a single declaration. Every registered
module has one, and so do the runners and methods with no module registry (the list is
`configs/describe.py::iter_config_models`). There is no separate per-parameter type.

**`describe_config(model_cls)`** (`configs/describe.py`) reads a config model's JSON schema (the
same metadata `gui/_pydantic_form.py::field_meta` reads) and returns one dict per field: `name`,
`label`, `help`, `type`, `required`, `optional`, `default`, `minimum` / `maximum` (and their
exclusive forms), `unit`, `choices` (a `Literal`'s allowed values), `scope` (a setting or a
selection), and the GUI presentation hints `ui`, `ui_max`, `ui_step`, `advanced`. The surfaces
read it, or the field metadata it reads:

- **CLI** — `--help` option text reads the model (`Model.model_fields[…].description`); help is
  never hand-typed into `@click.option`. There is no `describe <module>` command.
- **Reference** — the generated Parameters page and one page per module (§4): label / help / unit /
  range / default per field, the reference the CLI and GUI share.
- **GUI** — tooltips and widget ranges read the model's field metadata (`field_meta`); the `?`
  beside each field opens that field's entry on its module page (`detail/help.py::field_topic`).
- **API** — method / class docstrings stay the source for API docs (mkdocstrings); the config
  model is the source for *parameter* docs. The reference page combines both.

**Registered catalogs generate their own page.** The same single-source discipline applies to any
registry of options a user picks from, not only per-parameter docs. When a page lists registered
things (input-image constructors, embedding models, transforms, measures),
generate it from the code: a `describe_*()` in the package returns each entry's metadata, and a
`mkdocs-gen-files` script renders the page. What keeps it from drifting:

- **All the page's per-entry text lives in `describe_*()`**, both the one-line summary and any
  longer "how it works" description. Hand-write only the page headline and short connective
  sentences; a per-entry paragraph typed as markdown is the thing that goes stale.
- **Values a config owns come from `describe_config`**, never retyped. A default, unit, or range
  shown next to an option is read from the field metadata (above), so changing the config changes
  the page.
- **Example images and figures render at build from a committed fixture through the real code
  path** (the real renderer), so they move with the code. A few honest
  imperfections in real output are fine, and preferred over a hand-idealized picture.
- **A drift test pins the page's entry set to the implementation** (e.g. the config `Literal` == the
  implemented registry == the described set), and `describe_*()` raises on an entry it cannot
  describe, so a new option cannot ship undocumented.

Live templates: `detail/transforms/constructor_docs.py` + `scripts/gen_docs_input_images.py`
(Input images), `scripts/gen_docs_embedding_models.py` (Embedding models, from `api.models`),
`scripts/gen_docs_measures.py` (Measures, from `MeasureSpec`), and `scripts/gen_docs_modules.py`
(one page per module). `tests/test_docs_generated_pages.py` fails a `*_docs.py` module that no
generator renders.

**Contract (surface reach).** Each surface exposes a discoverable path to the one parameter
reference: the GUI via the `?` beside each field, the CLI via `--help`, the API via the docstring.
No essential parameter guidance is hover-only. An on-focus help line is a deferred enhancement
(§10); its widget design, when built, is `gui_design.md`'s.

**Drift guard.** A data-driven test over every config model (`iter_config_models`: the
processing and analysis modules plus the unregistered runners and methods) asserts every config
field carries a non-empty `label` and `help` (`tests/configs/test_describe.py`). A new module with
an undocumented parameter fails CI (§9). Nothing requires a numeric field to declare a range.

**Status.** Built: a config model for every module, `describe_config`, the generated Parameters
page and module pages (`scripts/gen_docs_parameters.py`, `scripts/gen_docs_modules.py`), and the
GUI's `?` help (`gui/help_ui.py`). Not built: a `describe` CLI command, and an on-focus GUI help
line.

---

## 8. The docs site: tooling & build

**Stack.** MkDocs + Material for MkDocs. Plugins: `mkdocstrings` (Python handler, Google docstring
style — its default; API reference from docstrings), built-in `search`, Material's `offline`
(env-gated by `DETAIL_DOCS_OFFLINE`, so search works over `file://` in the local build the app and
`detail docs` open — `detail/docs_access.py`), and `gen-files` (runs the `scripts/gen_docs_*.py`
generators, §7). A hook, `scripts/docs_surface_hook.py`, drops prose for a capability this build
hides (§25). A second hook, `scripts/docs_analytics_hook.py`, counts page views with GoatCounter
(`extra.goatcounter`; no cookies, so no consent banner; the footer carries no note about it), on
the published site only: it loads when `DETAIL_DOCS_ANALYTICS=true`, which only the `docs.yml`
build sets, and never in the offline build, so the app's own help is never counted. (`mike` for
versioned deploys is planned — §10 — and lives in the `[docs]` extra but is not yet wired into
`mkdocs.yml`.)

Markdown extensions: `admonition` + `pymdownx.details` (§5 admonitions), `attr_list` (the per-field
`{#field}` anchors on module pages), `pymdownx.superfences` + `pymdownx.tabbed` (the GUI/CLI/API
content tabs, §5), `toc` with `permalink` and a GitHub-compatible `slugify`, and `mkdocs-click`
(CLI reference from `detail.cli:main`).

**The version.** Every page's footer reads `Detail v1.0.0 · Release notes`. A third hook,
`scripts/docs_version_hook.py`, writes it: the number from `pyproject.toml` beside `mkdocs.yml`,
the link relative to the page, so it works in the offline build, where the footer names the copy
of Detail the reader is running. The header shows a version too, beside the repository link, once
a GitHub Release exists: the theme fetches the newest Release in the reader's browser, so it is
missing offline and names the newest release, not this build. Nothing of ours writes it.

**Colour scheme.** Light or dark follows the reader's computer (`prefers-color-scheme`), and a
toggle in the header overrides it (`theme.palette` in `mkdocs.yml`). A colour hard-coded in
`docs/assets/stylesheets/user-guides.css` has a dark-theme version beside it.

**Navigation.** The top-level sections (§4) are tabs along the header (`navigation.tabs`), so the
side menu shows only the current section. Showing every section at once ran the menu past the
footer on a short page, where it was cut off. `navigation.indexes` lets a section or a group open
on its own page: Using Detail opens on `how-to/index.md`, its card index (Material's `grid
cards`, through `md_in_html` and `attr_list`), and each stage's group on `how-to/<stage>/index.md`.
Material attaches a page to a group only when the page is the group's first child and is named
`index.md`, which is why each stage is a folder.

**Files.**

- `mkdocs.yml` at the repo root — theme, `nav` (§4), plugins, extensions, `exclude_docs` (keeps the
  internal specs unpublished — §1), and strict link/anchor `validation` (§9).
- A `docs` optional-dependency group in `pyproject.toml` (`mkdocs`, `mkdocs-material`,
  `mkdocstrings[python]`, `mkdocs-click`, `mkdocs-gen-files`, `matplotlib` for the build-time
  figures, `mike`); install with `pip install -e .[docs]`.
- `docs/assets/stylesheets/` and `docs/assets/javascripts/`: the site's own CSS and JS, listed in
  `mkdocs.yml`'s `extra_css` / `extra_javascript`. Click-to-enlarge for screenshots is
  `image-zoom.js` rather than a plugin, because the build toolchain is a base dependency (the app
  builds the offline docs) and a new plugin breaks that build for anyone who updates without
  reinstalling. Prefer a small file here over a new plugin for the same reason.
- `site/` is build output — gitignored.

**Commands.**

- `mkdocs serve` — live local preview at `localhost:8000`; the current preview path.
- `mkdocs build --strict` — a broken link or reference fails the build; run in CI (§9, Tenet 6).

**Versioning.** `mike` deploys each version into `gh-pages` with `latest` / `stable` aliases; the
support policy (which versions we keep) is §4's Migration & version policy, once a release exists.

**Product name.** Single-sourced as `site_name` in `mkdocs.yml`; prose minimizes the literal name
(§5 word-list) so a rename is one change, not a find-replace.

**Theme risk.** Material entered maintenance mode (Nov 2025 — security fixes, no new features); the
successor **Zensical** (same team, MIT) is a near-drop-in but pre-1.0 with only preliminary
mkdocstrings support. Adopt Material now; revisit Zensical when it stabilizes.

**Hosting.** GitHub Pages at `https://detail-embedding.github.io/detail/` (`site_url` in
`mkdocs.yml`). `.github/workflows/docs.yml` builds with `--strict` on every PR and push; on a push
to `main` its `deploy` job publishes the build with `actions/deploy-pages` — no `gh-pages` branch,
so no ruleset touches it. The site therefore shows `main`, which is what the README's install
(`git clone`) gives a user. The repository's Pages source must be set to **GitHub Actions**; until
it is, the deploy job fails and nothing else does. Keep Pages off, or private, while the repository
is private, or the docs publish before the code.

The app's own docs are separate and stay: the Docs page and `detail docs` build the site on the
user's machine (`detail/docs_access.py`, the `offline` plugin), so help works with no network and
matches the installed version. That is why the docs toolchain is in the base install, not only the
`[docs]` extra. `$DETAIL_DOCS_URL` points the app at a hosted site instead.

**Move to `mike` (§10) when** the install instructions name a release rather than `main`, or more
than one release is supported at once. It deploys into a `gh-pages` branch, which then needs an
exception in the rulesets so the workflow can write to it.

---

## 9. Anti-drift, testing & maintenance

Docs stay true two ways: automated checks that fail the build, and a light human cadence.

**Automated gate** (in CI beside `black --check` and `pytest`). Each entry says whether it is live
or planned:

- **`mkdocs build --strict`** *(live)* — a broken internal link or reference fails the build
  (Tenet 6).
- **Nav / `exclude_docs` parity** *(live)* — `tests/test_docs_nav.py` asserts every markdown file
  on disk under `docs/` is either in `mkdocs.yml`'s `nav` or matched by `exclude_docs` (§1). A
  file in neither state is **published anyway** — mkdocs ships whatever it is not told to exclude,
  and reports the nav omission only at INFO — so an internal, agent-facing note lands on the user
  site silently, and the strict build goes red much later, on the first link it grows to a path
  outside `docs/`. There is no third state for a new page: user page in the nav, or internal doc
  in `exclude_docs`. Release notes alone is under `not_in_nav`, and the test lets a page be there
  only if every page's footer links to it.
- **Version in the footer** *(live)* — `tests/test_docs_version.py`, and against the real build
  `tests/test_docs_map.py`: every built page's footer names Detail's version and links to Release
  notes, with a link that resolves from where the page sits.
- **Generated reference** — the API (mkdocstrings) and CLI (mkdocs-click) reference generate today
  (part of the strict build); the **parameter reference** (`reference/parameters.md`, §7) generates
  from the config models via `describe_config` (`scripts/gen_docs_parameters.py`, the `gen-files`
  plugin). Generated docs can't drift from the code (Tenet 1).
- **Per-parameter doc test** *(live — §7)* — `tests/configs/test_describe.py`, data-driven over
  every config model, asserts every config field carries `label` + `help`; a new module with an
  undocumented parameter fails.
- **Modules nav** *(live)* — `tests/test_docs_modules_nav.py`: the Module settings nav lists exactly the
  module pages the build generates, so a hidden module gets no page and a generated page is never
  left out of the nav.
- **Generated pages reachable** *(live)* — `tests/test_docs_generated_pages.py`: every `*_docs.py`
  description module has a generator, and its page is in the nav.
- **Doc ↔ tool map** *(live)* — `tests/test_docs_map.py` and `tests/test_help.py`: the help
  registry (`detail/help.py`) covers every field, module, page and wired `?`, and each target
  resolves to a real anchor, checked against the source and against the built site's HTML.
- **Release notes** *(live)* — `tests/test_release_notes.py`: the first section of
  `docs/changelog.md` is Detail's version number, every section is a release with at least one
  bullet, newest first, and the number's three copies agree. The notes are written when a release
  is made (`CONTRIBUTING.md`, *Make a release*), so the check is on the number: it cannot move
  without its section.
- **CLI examples** *(live)* — `tests/test_docs_cli_examples.py`: every `detail …` example in the
  CLI guide is a command the CLI would accept.
- **Executed snippets** *(planned)* — `>>>` examples in docstrings and Markdown run under `pytest`
  (`--doctest-modules` / `--doctest-glob`, or Sybil for fenced blocks); a stale example fails
  (Tenet 7).
- **Voice check** *(live)* — `tests/test_docs_voice.py`. The §5 word-list's banned column is
  parsed out of the table itself and grepped in the user-facing docs (the nav, plus the
  `*-intro.md` files whose prose is inlined into generated pages); a banned term fails. Five
  rows are not enforced and say why in `_NOT_ENFORCED`: `eval`, which as a bare scan also
  matches "evaluate", "evaluation" and "retrieval"; the literal product name, which waits on
  the rename the row asks for;
  the two parenthetical glosses ("calling it a recording", "used interchangeably"), which no scan
  can match; and the em dash, which has a ratchet instead. **Em dashes only decrease**: `_EM_DASH_CEILING`
  is the whole inventory, a page absent from it is checked at zero, and an entry left above the
  real count fails as an allowlist that excuses nothing.
- **GUI render trigger** *(renderer live; golden-compare planned — §6)*: the renderer is
  `scripts/gen_docs_screens.py` (committed PNGs, today the user guides' screens); the registry + tolerant golden-compare + review-list below are the remaining planned half.
    - A **registry** maps each documented screen → its render recipe (built with fixed sample-data
      fixtures) and the docs page(s) that embed it.
    - CI re-renders each screen via `QWidget.grab()` and compares to its committed golden with a
      **tolerant** pixel diff (`pytest-regressions`' `image_regression`, or a small Pillow diff).
      Goldens are generated in **CI / Linux** so they are deterministic and match the published
      images.
    - On any change it flags the screen and emits a **review-list** (`{screen_id, docs_pages,
      old.png, new.png}`) — the worklist for an agent (or human) to check whether the surrounding
      prose is now stale, and to regenerate the golden.

**Human maintenance.**

- Docs are reviewed in the PR like code; **a change ships its docs** (Tenet 4) is checked at
  review — a change touching the CLI / GUI / API / install / pipeline that leaves the docs
  untouched is sent back.
- Settled doc conventions and reversals are recorded in the **Decision log** (end of this doc) so
  they are not re-litigated.

---

## 10. Current state & roadmap

**Current state.** The **site scaffold is built** (roadmap 1): `mkdocs.yml` (Material, the `now`
nav, mkdocstrings + mkdocs-click), the Home / Getting-started / Concepts + Glossary pages, the
generated API + CLI reference, `mkdocs build --strict` in CI, and `mkdocs serve` preview. The
`CLAUDE.md` rule migration is done (roadmap 2). Hosted on GitHub Pages from `main` (§8). Single-source
parameter docs are built (roadmap 3; pydantic config models, §7), with every module migrated, and
the GUI's `?` help reads them.

**Roadmap** — roughly in order:

1. **Site scaffold** *(done)* — MkDocs + Material over `docs/`, the `now` nav (§4), mkdocstrings API
   + mkdocs-click CLI reference, the seeded Glossary, `mkdocs build --strict` in CI, `mkdocs serve`
   preview.
2. **Migrate the doc rules out of `CLAUDE.md`** *(done)* — `CLAUDE.md` is now a pointer + the
   operational checklist; this doc is the full home (§1).
3. **Single-source parameter docs** *(done)* — pydantic config models in
   `detail/configs/` (§7): each `Field()`'s metadata + `describe_config` + per-surface renderers
   + the drift test. Built: the generator, the generated `reference/parameters.md` and module
   pages, the doc test, every module migrated, and the GUI's `?` help. Fixes the
   opaque-parameter pain.
4. **Getting-started tutorial + sample dataset** — the guided first path (§4).
5. **GUI image pipeline** *(renderer done; trigger planned)* — `scripts/gen_docs_screens.py` grabs
   each screen to a committed PNG (Option 1); the tolerant golden-compare trigger + review-list remain (§6, §9).
6. **Planned destinations** — Examples, Migration & version policy,
   About — each created when its trigger fires (§4). Contributing exists as `CONTRIBUTING.md` at
   the repo root; it is not yet a site page.
7. **Hosting** *(done — GitHub Pages from `main`, §8)*; **`mike` versioning** once a release is
   what users install.
8. **Executed-snippet checks** (§9). The word check landed as `tests/test_docs_voice.py`; what
   is left is running fenced examples, and the `eval` and product-name word-list rows that check
   does not enforce.
9. **AI-consumability** — an `llms.txt` / clean-markdown surface (§3), evaluated later.
10. **On-focus GUI help** (a line that follows the focused field) beyond the `?` popover, if the
    opaque-parameter pain persists (§7).

---

## Decision log

Settled documentation decisions (most recent first). Reverse or amend here; don't re-litigate in
prose.

| Decision | Rationale |
| --- | --- |
| Release notes leaves the Reference tab; every page's footer shows `Detail v1.0.0 · Release notes`, and the header shows the newest GitHub Release beside the repository link. Amends the Reference row (§4) and the nav rule (§9): one user page is outside the nav | as the last entry of the Reference list it had one way in and no page linked to it, and the docs said nowhere which Detail they described |
| No Known issues page: its two workarounds move to the commands they belong to in *Using the CLI*, its address forwards to the GitHub issues page, and Home's **Getting help** says, in a plain paragraph rather than a box, that Detail is under active development, with links to update it and to the issues page. Amends the Home and Reference rows (§4) | the maintainer asked for it gone from Home and the site |
| Launch and update moves after Configure Detail in the Installation tab, and every moved page keeps its old address through a forwarding page the build writes from `detail/docs_moves.py` (our own, not the `mkdocs-redirects` plugin: the app builds its own help, and a new build plugin is missing for anyone who updates without reinstalling, which stops the build). Amends the Installation row (§4) | a new reader met *Launch and update* before installing, and the 8 guide chapters' published addresses would otherwise stop loading; a maintainer chose both |
| Home: the step cards are links to their stage pages, and the welcome line, the one-line fit list and two buttons (a solid **Install Detail**, an outlined **See what it does →**) sit centred under the cards. Amends the Home row (§4) | the one outlined Install button sat at the left under the list, so it read as an afterthought, and nothing else on the page could be clicked; the maintainer chose this from three mockups (button above the cards; list and button in one box; this one), keeping the pictures first |
| One page per stage (`docs/how-to/<stage>.md`), one `##` section per task; the 8 guide chapters and the *Your first experiment* overview go: the example experiment goes with them (no `!!! example` boxes: its videos cannot be downloaded, so its values only added reading; advice true of any experiment stays as plain sentences), and the Using Detail index becomes numbered stage cards that are both the path and the index, with no task table. Amends the how-to row below (§4, §5) | the 44 task pages and the 8 chapters linked the same tasks twice, the index repeated the cards in a 61-row table, and a stage's own page was a table of links; the maintainer asked for a stage to read like an install page, one page with sections |
| A task's steps live on one how-to page (`docs/how-to/`); a guide chapter is a short ordered path of links to them with the example's values; the nav gets five header tabs (Home, Installation, Using Detail, Core concepts, Reference; Known issues moves into Reference) and section and stage index pages (`navigation.tabs`, `navigation.indexes`). A how-to page collapses nothing: each screen's controls are a table under a heading in the app's words, and a *Next* line appears only where it differs from the footer. Amends the "One home per task" row below (§4, §5) | the chapters had grown to 2,000 to 6,300 words with 8 to 23 collapsed boxes each, so a reader looking for one task read a chapter to find it; the home page was 155 words of links with no picture and no Install button; the side menu held 40+ entries. Peer sites (SLEAP, QuPath, Django, Home Assistant, DeepLabCut) put one task on one page, with a short path through them for a first run |
| Host on GitHub Pages, deployed from `main` by `actions/deploy-pages`; versioned `mike` deploys wait until users install releases | users install by cloning `main`, so docs from `main` match; the app's offline docs already match an older install; no `gh-pages` branch means no ruleset exception (§8) |
| User guides: numbered markers on every control of each new screen, a one-line-per-marker legend, guarded by `test_user_guide_legends.py` | the reader is a non-specialist who needs every button explained; a combined legend line silently misnumbered 27 markers against 24 descriptions (§6) |
| *(amended by the how-to row above)* One home per task: a task is a step in a user guide chapter; the Workflows section is retired and "Guides" is renamed "Manual" (§4) | Workflows, Guides and the user guides each explained the same tasks; three of five Workflows pages repeated chapters 1 and 2 and one named a page the app no longer had. The section table in §4 is the rule, guarded by `test_docs_nav.py` |
| GUI help = a `?` beside each config field and an Info button per page, each opening a popover with that section of the shipped docs and an **Open full docs ↗** link (`gui/help_ui.py`). Amends the per-module Help-link row below | the docs stay the one home for the prose (the popover reads the shipped markdown, never its own copy), and the answer is one click from the field it is about (§3, §7) |
| *(replaced by the row above)* Workflows section: step-by-step task tutorials with auto-rendered GUI screenshots + a committed sample dataset | operators need a guided path for common tasks |
| GUI screenshots are auto-rendered committed PNGs (Option 1: a `gen_docs_screens.py` generator you rerun) — not hand screenshots, and not the golden-compare pixel-diff (deferred) | a generator keeps images honest without hand-capture and keeps the docs build Qt-free; the golden-compare's cross-platform (Mac↔Linux) determinism cost isn't worth it yet — cheap to add later (§6, §9) |
| *(replaced by the row above)* Preview via local `mkdocs serve` only; production hosting deferred | repo is private on the free plan; no host is needed to build or preview (§8) |
| Glossary (user-facing, term → definition) seeded now under Concepts | direct fix for opaque vocabulary; distinct from the internal writer word-list (§4) |
| Product name is a placeholder — single-source via `site_name`, minimize literal use | the name will change; a rename must be one edit (§5, §8) |
| Mechanics baseline = the Google developer documentation style guide | avoid authoring a full grammar manual; record only deviations (§5) |
| No playful/personality wording as an agent default — human edit only; language simple, minimal, jargon-free | keep agent-written docs plain and clear (§5) |
| GUI parameter help = a per-module link to the reference page; no inline panel for now *(superseded by the `?` popover row above)* | keep the form clean; the reference is the one home; inline help deferred (§7) |
| In-GUI help is a §7 surface contract, not a standalone tenet | a surface detail, not an invariant (§2, §7) |
| Site generator = MkDocs + Material for MkDocs | Markdown-first, matches the existing docs + Google-docstring autodoc; closest peer (SLEAP) uses it (§8) |
| IA = a workflow-spine nav with Diátaxis applied *within* sections, not as top-level tabs | matches every well-run peer site; literal Diátaxis tabs are rare (§4) |
| Contributor docs are in scope for the public site | contributor is a first-class audience; the Contributing guide points into the internal specs (§1, §3) |
| This doc is the full home for the doc rules; `CLAUDE.md` keeps a pointer + checklist | one home so the rules can't diverge across two files (§1) |
| Single-source parameter-docs mechanism is **pydantic v2 config models** (`detail/configs/`) | the 2026 SOTA survey favored pydantic (napari's pattern) over a plain dataclass or a `params()` list; first adopted on `downsampling` (a stage since removed); every module now has one (§7) |
