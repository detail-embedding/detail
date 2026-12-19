# Stored files

Every kind of file Detail writes, where it lives, and how Detail knows whether it can read it. This page is built from the table of formats in the code, so it lists what this version of Detail reads and writes.

## The number on a file

Most files Detail writes carry a number, `schema_version`, as their first line. It says which form of the file this is.

- **Detail reads every number up to the one it knows**, and never rewrites a file to a newer form just because it opened it. An experiment made with an older release opens in a newer one unchanged.
- **The number goes up only when an older Detail would misread the file.** A newer release that only adds something an older one can safely ignore keeps the number.
- **A file with a higher number than this Detail knows is refused**: a newer Detail wrote it.
- **A setting this Detail does not know is ignored and kept.** A newer release may add one; an older copy reads the file without it and writes it back unchanged.
- Tables (`.csv`), logs and array files take the number of the record beside them. Your own tables have none.

## The messages you can see

| Message | What it means | What to do |
| --- | --- | --- |
| *This experiment was made by a newer Detail. Update Detail to open it.* (also said of a run, a recording, a model and other items) | The file carries a number that this version does not know. Another computer has used it with a newer Detail. | [Update Detail](../user-guides/launch-and-update.md#update-detail) on this computer. The file is not changed. See [Troubleshooting](../troubleshooting.md#newer-detail). |
| *Made by a pre-release Detail; not supported.* | The file has a form that only test versions before v1.0.0 wrote. | Make the item again with this version. |
| *`<file>` cannot be read: ...* | The file is damaged or is not what Detail wrote: for example cut short, or edited by hand into something that does not parse. | The message names the line. Restore the file from a backup, or delete the item and make it again. |

Only `config.yaml` can stop an experiment from opening. Any other file that cannot be read costs only its own recording, run or model, which Detail lists with the reason ([App screens](../gui.md#unreadable-items)).

To read every file of an experiment and list any that cannot be read, use **Check this experiment's files** on the experiment overview ([App screens](../gui.md#file-check)), or `detail experiment check <dir>` ([Using the CLI](../cli.md)). Neither changes anything.
