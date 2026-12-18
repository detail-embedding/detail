# Troubleshooting

Problems people have met, and what to do about each.

## Detail says an experiment or a run was made by a newer Detail {#newer-detail}

If Detail stops at start, or refuses to open an experiment, with a message that says `config.yaml schema_version is 2, expected 1`, or that the experiment or a run "was made by a newer Detail", another computer has opened this experiment with a newer Detail. Update Detail on this computer (see [Launch and update](user-guides/launch-and-update.md#update-detail)). Everyone who opens experiments in the same data folder should use the same version. Your data is safe: Detail never changes a file it refuses.

To see which files this computer's Detail cannot read, open the experiment overview and choose **Check this experiment's files**, or run:

```
detail experiment check <experiment folder>
```

It reads every file, changes nothing, and works on an experiment that will not open. [Stored files](reference/stored-files.md) explains the numbers and messages.

## One recording, run or model is listed as "cannot be read" {#cannot-be-read}

One file of that item is damaged, or a newer Detail made it. The rest of the experiment still opens. Hover over the item, or open it, for the reason ([App screens](gui.md#unreadable-items)).

- *Made by a newer Detail*: update Detail on this computer.
- *Cannot be read*, with a line number: the file is damaged. Restore it from a backup, or delete the item and make it again.
