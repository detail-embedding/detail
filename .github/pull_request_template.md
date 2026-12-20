## Depends on

- **Start after:** #N, or nothing
- **Merge after:** #N, or nothing
- **Into:** `main` with **Squash and merge**, or a part: `<feature-branch>` with **Create a merge commit**

Closes #N

## Why

<!-- The problem, in a user's terms, with one concrete example. For a part of a larger feature:
"part N of M of #X (<the feature in plain words>)", and what comes before and after it.
Use no name a reader has to look up; if one is unavoidable, say what it is the first time. -->

## What changes

<!-- What a user sees, before and after: screens, buttons, commands, messages, docs pages.
Then, for developers: what a future change now must, or no longer must, do. -->

| | Before | After |
|---|---|---|
| | | |

## Cost

<!-- Every line, even when the answer is "none". -->

- **Size:** +A −B: about X lines of logic, Y of wiring, Z of tests and docs. Why it is not smaller.
- **Speed:** the measured effect on anything a user waits for (opening an experiment or a recording, a preview, a run), or "no read or open path changes", or "not measured". Never an estimate written as a measurement.
- **Upkeep:** anything that must now be kept current by hand, or "none".
- **Gives up:** one concrete case per risk, or "nothing".

## Try it

<!-- When a user can see the change: the steps in the app (the launch command and what to click)
or one-line commands, with the output to expect. Otherwise delete this section. -->

<details><summary>Details for agents and maintainers</summary>

<!-- Required, every item: write "none" rather than leave one out. docs/how_we_work.md R17 says why. -->

- **Differences from the issue**, and why.
- **The class** this fixes (not the site), and the obvious fix rejected, with the reason.
- **Where the fix stops:** every swept site, marked fixed / deliberately not / hidden, with the reason.
- **Guards:** test | fails when | seen to fail (how many failed against the reverted tree).
- **Tests changed**, and why.
- **Terms** used above, one line each.
- **Noticed, not fixed.**
- **Got wrong on the way.**
- **Changed since opened:** dated, newest first.
- **Checks:** the exact command, its "N passed" line, and the commit it ran on.

</details>
