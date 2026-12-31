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

## A run waits for a GPU that another program is using {#gpu-in-use-by-another-program}

In **Active processes** a run's status reads `waiting for GPU 0, in use by another program`, with that GPU's number. Detail starts a run only on a free GPU, so that the run and the other program do not run out of memory together. A GPU counts as in use when more than a tenth of its memory is used by something that is not one of Detail's own runs or tools and not your screen. The run starts by itself once the GPU is free.

- **Find the other program.** `nvidia-smi`, in a terminal, lists the programs on each GPU. Close the one you do not need.
- **Start the run anyway.** Select the run in **Active processes** and click **Start anyway**. Detail says how much of the GPU's memory is in use and asks first ([App screens](gui.md#start-anyway)). The answer holds for that run only.
- **Leave the choice of GPU to Detail.** A run left on **Any free GPU** takes whichever GPU is free. A run for which you ticked one GPU waits for that one.

**On Windows the status can end `… or by Detail's own tools`.** There the driver does not say how much memory each program uses, so Detail cannot tell its own tools (a prompt test, a preview, Quick segment) or your screen from another program. While Detail is open, a model one of its tools has loaded counts as in use. **Start anyway** is the way past it. So that your screen alone does not keep a small GPU in use, less than 2 GB in use never counts there; another program that uses less than that is not noticed.

## A GPU with MIG turned on {#mig}

Detail does not support an NVIDIA GPU that has MIG (Multi-Instance GPU) turned on, and cannot tell that it is on. It lists such a GPU like any other, under **GPUs** when you start a run and on the **GPU / CUDA** screen, and a run given that GPU does not find it. Turn MIG off on the GPUs Detail uses, or tick only GPUs without it under **GPUs**.

A run started with `CUDA_VISIBLE_DEVICES` set to a MIG device is refused: `CUDA_VISIBLE_DEVICES (…) names a MIG device, which Detail's queue cannot hand out. Start Detail without that variable, or choose the CPU.`

## Detail cannot read this computer's GPUs {#gpus-cannot-be-read}

A run's status reads `waiting: Detail cannot read this computer's GPUs (…)`. Detail asks the NVIDIA driver which GPUs there are and which are free before it starts a run on one. While the driver does not answer, runs that need a GPU wait; runs that need none go on. The reason is in the brackets, and the **GPU / CUDA** screen under **Configuration** gives the same one:

- `no NVIDIA driver library (NVML) was found`: the NVIDIA driver is not installed, or this is a container started without NVIDIA's `utility` capability. PyTorch can still see the GPU there, but Detail's queue cannot. Install the driver, or start the container with that capability.
- `reading the GPUs is taking too long`: the driver is not answering. The run starts once it does. Check that `nvidia-smi` answers in a terminal.
- Anything else is the driver's own error. Check `nvidia-smi` in a terminal, and restart the computer if it fails there too.

## A run was cut off by a restart {#cut-off-by-a-restart}

A line under the top buttons says `1 run was cut off by a restart. Resume it to run it again.`, or `3 runs were cut off by a restart. Resume them to run them again.` The computer restarted, or Detail's background processes were stopped, while those runs were going. Runs that were only waiting are not cut off: they carry on by themselves the next time you open Detail or run a `detail` command.

- **To run them again**, click **Show Active processes →** on the line, then **Resume cut-off runs**. To run one of them, select it and click **Resume**. The runs go to the front of the queue.
- **To drop one**, select it and click **Cancel run**.

What runs again depends on the kind of run:

- A detection, tracking, keypoint or embedding run does again each recording that was cut off, from its start. Recordings that had finished are kept.
- A training carries on from its last checkpoint. A distill keeps its labeled frames when the labeling had finished, and resumes its training.
- An analysis, an export or a dataset runs again as a new run with the same settings. The run that was cut off is marked failed, with `cut off by a restart; run again as` and the new run's id.

## The queue on this computer did not answer {#queue-did-not-answer}

A box titled **Queue** says `The queue on this computer did not answer. See … for why.`, with the path of a log file. Every change you make to the queue (a pause, a move, a remove, a cancel) is a request to a small background process that Detail starts by itself, and that process did not answer in time.

- **The request is not lost.** It is applied when the queue next answers. Look at **Active processes** before you click again.
- **Read the log.** The message gives its path: `scheduler.log` in `~/.config/detail/queue/<computer id>/` (on Windows `%USERPROFILE%\.config\detail\queue\<computer id>\`). Its last lines say what the process was doing.
- **Close Detail and open it again.** If the process had stopped, opening Detail starts it again while runs wait.

**Starting a run** has a message of its own: `detection was added, but the queue on this computer has not answered yet. It starts once the queue answers: do not add it again. See … for why.`, with the run's own name. The run was added: it is in the experiment's list as `pending`, and it starts once the queue answers. Do not start it a second time, or it will run twice.

## The queue file could not be read {#queue-file-unreadable}

The line above the **Runs** table in **Active processes** says `The queue file could not be read (…).`, in red, and its buttons are grayed. The file that lists what runs and what waits could not be read: it is damaged, or the system refused the read this time (on Windows a virus scanner can hold a file for a moment). Runs that are going are not affected, and the list is read again every 2 seconds.

If the line stays, start any run. When Detail next starts the queue's background process, it sets the unreadable file aside and puts the queue back as it was up to a minute earlier (the next entry).

## The queue's file was put back {#queue-put-back}

A line under the top buttons, and under the queue's line in **Active processes**, says `The queue's file could not be read and was put back as it was at … A run added after that is not in the queue: add it again.`, with a time. Detail found the queue's file damaged and went back to its own copy from up to a minute earlier.

- Everything that was in the queue at that time is in it again.
- **A run you added after that time is missing from the queue.** It is in its experiment's list as `pending`, and Detail marks it failed, with `not in the queue`, the next time the experiment is opened. Start it again.

When no earlier copy was found, the line reads `The queue's file could not be read, and no earlier copy of it was found. Runs that were waiting are not in the queue: add them again.` Start the waiting runs again in the same way.

The line goes away by itself once the queue has finished its work.

## A run waits for a newer Detail {#waiting-for-a-newer-detail}

A run's status reads `waiting for a newer Detail: this work was added by …, and the queue is run by an older one`. You updated Detail while runs were going. The queue's background process is still the one the older Detail started, and it does not start work that a newer Detail added. There is nothing to do: when the runs that were going before the update are done, that process stops, a new one starts from the updated Detail, and the run starts.

Until then, starting some runs can be refused with `The queue on this computer is run by an older Detail that is still finishing its work. Add this again when that work is done.` Start them again once the earlier runs have finished.

## A tool ran out of GPU memory {#tool-out-of-gpu-memory}

A window titled **Out of GPU memory** says `GPU 1 ran out of memory. It is also being used by detection run_014 in study. Pause the queue, or choose another GPU. The GPU is free once the running work finishes.`, with the GPU's number as `nvidia-smi` shows it and the run's own name. A prompt test, a keypoint test and Quick segment run at once, beside the runs in the queue, and the tool's model did not fit on a GPU that one of those runs is using. From a terminal, the same sentence is the command's `Error:` line, followed by `Run "detail queue pause" to pause the queue.`

- **Choose another GPU.** Click **Choose another GPU**: the computer's other GPUs are listed, with a free one ticked. **OK** runs the tool again there. From a terminal, run the command again with `--device` and another GPU's number (`--label-device` for `detail keypoints test`).
- **Pause the queue.** Click **Pause queue**, or run `detail queue pause`. A pause stops nothing midway: the GPU is free once what is running on it has finished. Run the tool again then, and resume the queue in **Active processes**, or with `detail queue resume`, when you are done.

**The sentence names no run** when the memory is another program's: `GPU 1 ran out of memory. Pause the queue, or choose another GPU.` **Pause queue** is grayed then, because pausing would free nothing. `nvidia-smi`, in a terminal, lists the programs on each GPU.

On a computer with one GPU, **Choose another GPU** is grayed. The message is for NVIDIA GPUs: on a Mac the tool shows the model's own error.
