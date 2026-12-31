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

## Could not delete: a file is open in another window or program {#delete-refused}

`Could not delete run run_003: a file in it is open in another window or program (worker.log). Nothing was deleted. Close it and try again.` Windows does not let a program delete a file that another one has open. Detail deletes all of an item or none of it, so the run is still complete.

- Close the file named in parentheses: a log in an editor, a table in Excel, or the item's folder in a terminal. Then delete again.
- If you find nothing open, wait a minute and try again: a backup, a sync program or a virus scanner may have been reading the file.
- *a file in it is open in another window or program, or your account may not change its folder*: Detail found no open file in the time it looks. If nothing has the folder open, look at the folder's permissions.
- *your account may not change `<folder>`, which belongs to `<name>`*: the item is someone else's in a shared folder. Ask them or an administrator to delete it, or to give you write access.
- *the drive it is on did not let Detail lock a file*: some network drives do not support locks. Delete the item from a computer that has the folder on its own disk.
- *Deleted what run run_003 had made, but not run run_003 itself*: its outputs are gone and the run is still listed. Delete it again.
- *the disk is full, and a delete has to write a little first*: deleting a run or a recording also updates the files that name it. Free a little space, or delete a dataset or a model first: those need none.
- *Part of it could not be put back*: the message says which folder is where. Close what is using it, then delete the item again, or move the folder back by hand.

A folder whose name starts with `.removed-` or `.removing-` inside an experiment is left from a delete. Detail does not list, export or check it, and clears it at a later delete. One that stays holds a file your account may not delete, and still takes up space: `.removed-` folders can be deleted by hand at any time.

## This experiment is in use on another computer {#in-use}

An experiment is open on one computer at a time, so that two computers never write to it at once. The message names the computer that has it and since when.

- Close Detail on that computer. The experiment is free a few minutes after the last Detail window, command or run there ends.
- If that computer crashed or was turned off, the message says the experiment was *left open* there. Take it over: answer **Open here** in the app, or run `detail experiment take-over --experiment <experiment folder>`.
- If Detail is still running there and nobody can close it (a laptop left open somewhere, say), **Take over anyway** in the app, or `detail experiment take-over --force --experiment <experiment folder>`, takes it from that computer. Its runs stop, and Detail waits about 40 seconds before it writes anything.

**Everyone who shares a drive updates together.** A copy of Detail installed before this protection does not know about it: it neither refuses nor is refused, so two computers could write to the same experiment at once. Update Detail on every computer that opens experiments on the drive.

## Detail cannot tell which computer this is {#which-computer}

Detail tells computers apart by an id the operating system keeps (`/etc/machine-id` on Linux, the hardware id on a Mac, the machine GUID on Windows). Without one it will not open an experiment, because it could not tell whether another computer has it.

This happens mostly in a container or a stripped-down Linux system with no `/etc/machine-id`. Either create one (`systemd-machine-id-setup`, or mount the host's `/etc/machine-id` into the container), or give each computer its own id in the environment: `DETAIL_COMPUTER_ID=<12 hex characters, different on each computer>`.

**Two computers with the same id.** Computers set up from one disk image, and copies of one virtual machine, can have the same id. Detail then takes them for one computer, and neither is refused an experiment the other has open. To check, open an experiment on one and then on the other: the second must say the experiment is in use. If it opens instead, set `DETAIL_COMPUTER_ID` to a different value on one of them. Two such computers that share a home folder also share one [folder of code copies](#code-copies), and each removes copies the other's runs still use: those runs then fail with [*This run's copy of Detail's code is missing*](#copy-missing). The same setting ends that.

## Detail was updated and will not start a run {#updated}

Starting a run, or adding recordings with video, is refused with `Detail was updated. Restart Detail to start new runs.` The app also shows the sentence under the buttons at the top of its main window. Detail's code on disk changed after this app, command or Python session started (a `git pull`, a reinstall), and a run started now would mix the old code with the new.

- Click **Restart Detail** beside the sentence, or close Detail and open it again. Run a command again. Start a Python script or notebook again.
- Runs that are going are not affected: each keeps the code it started with ([Launch and update](user-guides/launch-and-update.md#runs-that-are-going-during-an-update)).
- Results, previews and the tools that run inside the app still work before the restart.
- **Nothing was updated?** Until an app or script has started its first run, Detail goes by each code file's size and time, so a file rewritten with the same content (switching git branch and back, say) counts as an update. Restart Detail.

## The libraries changed while this run was going {#libraries-changed}

A recording fails with `The libraries changed while this run was going. Start the rest again.`, then `Changed:` and each difference, such as `torch 2.7.1 → 2.8.0`. When you start a run, Detail records the version of Python and of every library it uses. Before each recording, the run compares what is installed with that record. A library was installed, removed or changed since the run started (most often a reinstall after an update), so the recording was not started. Recordings that had finished are kept.

- Wait for the install to finish. Then click **Retry N incomplete recordings** on the run's page, or run `detail process retry <run_NNN> --experiment <experiment folder>`. For a distill, open it from **Models** › **Distill runs** and click **Resume distill**, or run `detail distill resume <distill_NNN> --experiment <experiment folder>`: finished labeling is kept. A run of one job (an analysis, an export, a dataset, a training run) is started again the way you started it. The new start records the libraries as they are now.
- **A change the run does not use stops it too.** Installing one of Detail's optional extras while a run is going adds libraries, and the run's next recording stops with a line such as `timm not installed → 1.0.3`. Retry in the same way.
- **A library installed from a clone is not checked for changes.** The check compares version numbers. A library installed from a folder of source code can change while its version number stays the same, and that is not seen. SAM 3 is installed this way: update it only when no run is going.

`The record of the libraries this run started with is missing, so they cannot be checked. Start the rest again.` means the run's `libraries.yaml`, which sits in the run's folder, was deleted or cannot be read. Detail does not go on without the check. Retry or start again as above: every new start writes the file again.

`The libraries installed here could not be read, so they cannot be checked. Start the rest again.` means Detail could not list the libraries on this computer for the run, because the list kept with the run's copy of Detail's code is damaged. The job's log (`worker.log` in its folder) has the reason on the next line. Retry as above. If the retry fails the same way, close Detail, let other runs finish, and delete the copies folder ([The folder of code copies](#code-copies)); the next run makes a new copy.

## This run's copy of Detail's code is missing {#copy-missing}

A run or one of its recordings fails with `This run's copy of Detail's code is missing (9f2c41d07a6be315), so it was not started. Start the run again.` The 16 characters in parentheses name the copy. Every run works from its own copy of Detail's code, kept in the [folder of code copies](#code-copies). The copy was deleted while the run still needed it. Detail never falls back to other code, so the recording was not started.

- Retry the run's incomplete recordings, or start the run again. A new start makes a new copy.
- If it happens again, look for what deletes the folder: a clean-up tool, or [another computer with the same id](#which-computer) that shares your home folder.

Two related messages:

- `This run's copy of Detail's code is there (9f2c41d07a6be315), but this Python imported Detail from another folder: it does not follow PYTHONPATH. Starting the run again will not help; the Python environment has to be put right first.` The copy is in place, but this Python ignores the `PYTHONPATH` setting, which is how a run's processes find their copy. The run's `worker.log` or `coordinator.log` names the folder Detail was loaded from. Install Detail into an ordinary virtual environment, as the install pages do, and start the run again.
- `This process was not started from a run's copy of Detail's code.` A part of a run was started by hand, or by a run that began under a Detail from before runs kept their code. Start the run again from the app or with a `detail` command.

## Could not copy Detail's code {#copy-failed}

Starting a run is refused with `Could not copy Detail's code for this run into <folder>: <reason>`. Detail could not write the run's copy of its code into the [folder of code copies](#code-copies). No run was started and nothing in the experiment changed. The reason is the operating system's own:

- **No space left.** Free some space on the drive that holds the folder. A copy takes about 10 MB, and grows towards 20 MB while runs use it.
- **Permission denied.** Your user must be able to write to the folder.
- **A path that is too long, on Windows.** Windows refuses long file paths unless long paths are turned on, and may word it as *The filename or extension is too long* or *The system cannot find the path specified*. A long user name can push the copy's files past the limit. Set `DETAIL_CODE_COPIES_DIR` to a short folder on this computer's own drive, one that no other computer uses. Run this in PowerShell, then close PowerShell and Detail and open them again:

    ```
    setx DETAIL_CODE_COPIES_DIR C:\detail-code
    ```

## The copy of Detail's code is damaged, and runs are still using it {#copy-damaged}

Starting a run is refused with `The copy of Detail's code in <folder> is damaged, and runs are still using it. Stop them or let them finish, then start this again.` A file of the copy was changed or deleted, and a run that is going still works from it. Detail does not start another run on a damaged copy, and does not replace a copy under a run that is going.

Let the runs that are going finish, or cancel them, then start yours again. Detail then removes the damaged copy and makes a new one. You do not need to delete anything. A damaged copy that no run uses is replaced without a message.

## The folder of code copies {#code-copies}

When you start a run, Detail copies its own code, and the whole run works from that copy. That is why updating Detail does not change a run that is going. The copies are in `~/.config/detail/code/<computer id>/` (on Windows `%USERPROFILE%\.config\detail\code\<computer id>\`), or in the folder `DETAIL_CODE_COPIES_DIR` names when it is set. Runs started from the same code share one copy.

- **Detail removes each copy when its work is done.** It does so the next time you start a run or open the app, once no run uses the copy. This computer's folder never needs cleaning by hand.
- **Do not delete the folder while runs are going.** Their next recording fails with [*This run's copy of Detail's code is missing*](#copy-missing). With Detail closed and no run going, deleting it is safe: the next run makes its copy again.
- **`detail doctor` counts them.** Its **Code copies** row says how many copies this computer keeps, their size, and how many are in use ([Using the CLI](cli.md#doctor)).

**Folders under another computer's id.** A home folder shared by several computers holds one folder per computer. A computer whose operating system was installed again gets a new id, and its old folder stays behind. A computer removes only its own copies, because it cannot tell whether another computer's runs are still going. `detail doctor` counts the others: `1 kept (12 MB), 0 in use; 2 of other computers (31 MB), which this computer never removes`. Delete such a folder by hand once that computer runs nothing.

**Two computers with the same id** that share a home folder remove each other's copies. See [Detail cannot tell which computer this is](#which-computer).

## The first run after an update takes longer to start {#first-run-after-update}

The first run you start on new code copies that code. Later runs on the same code reuse the copy and start as fast as before.

- On Windows the copy takes several seconds (3.6 to 6.2 seconds on the two Windows 11 computers it was measured on), because the virus scanner checks every new file.
- On the Linux computer it was measured on, it took about a quarter of a second.

The app shows that it is busy meanwhile, and a processing run says `Copying Detail's code`. Nothing is wrong, and there is nothing to set.
