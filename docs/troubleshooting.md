# Troubleshooting

Problems people have met, and what to do about each.

## Detail says an experiment or a run was made by a newer Detail {#newer-detail}

If Detail stops at start, or refuses to open an experiment, with a message that says `config.yaml schema_version is 2, expected 1`, or that the experiment or a run "was made by a newer Detail", another computer has opened this experiment with a newer Detail. Update Detail on this computer (see [Launch and update](user-guides/launch-and-update.md#update-detail)). Everyone who opens experiments in the same data folder should use the same version. Your data is safe: Detail never changes a file it refuses.

To see which files this computer's Detail cannot read, run this in a terminal:

```
detail experiment check <experiment folder>
```

It reads every record, table and array, changes nothing, and works on an experiment that will not open. [Stored files](stored-files.md) explains the numbers and messages.

## One recording, run or model is listed as "cannot be read" {#cannot-be-read}

One file of that item is damaged, or a newer Detail made it. The rest of the experiment still opens. Hover over the item, or open it, for the reason ([App screens](gui.md#unreadable-items)).

- *Made by a newer Detail*: update Detail on this computer.
- *Cannot be read*, with a line number: the file is damaged. Restore it from a backup, or delete the item and make it again.

## This experiment is in use on another computer {#in-use}

An experiment is open on one computer at a time, so that two computers never write to it at once. The message names the computer that has it and since when.

- Close Detail on that computer. The experiment is free a few minutes after the last Detail window, command or run there ends.
- If that computer crashed or was turned off, the message says the experiment was *left open* there. Take it over: answer **Open here** in the app, or run `detail experiment take-over --experiment <experiment folder>`.
- If Detail is still running there and nobody can close it (a laptop left open somewhere, say), **Take over anyway** in the app, or `detail experiment take-over --force --experiment <experiment folder>`, takes it from that computer. Its runs stop, and Detail waits about 40 seconds before it writes anything.

**Everyone who shares a drive updates together.** A copy of Detail installed before this protection does not know about it: it neither refuses nor is refused, so two computers could write to the same experiment at once. Update Detail on every computer that opens experiments on the drive.

## Detail cannot tell which computer this is {#which-computer}

Detail tells computers apart by an id the operating system keeps (`/etc/machine-id` on Linux, the hardware id on a Mac, the machine GUID on Windows). Without one it will not open an experiment, because it could not tell whether another computer has it.

This happens mostly in a container or a stripped-down Linux system with no `/etc/machine-id`. Either create one (`systemd-machine-id-setup`, or mount the host's `/etc/machine-id` into the container), or give each computer its own id in the environment: `DETAIL_COMPUTER_ID=<12 hex characters, different on each computer>`.

**Two computers with the same id.** Computers set up from one disk image, and copies of one virtual machine, can have the same id. Detail then takes them for one computer, and neither is refused an experiment the other has open. To check, open an experiment on one and then on the other: the second must say the experiment is in use. If it opens instead, set `DETAIL_COMPUTER_ID` to a different value on one of them.
