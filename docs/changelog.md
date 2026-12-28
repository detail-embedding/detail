# Release notes

What changed in each labelled release of Detail, newest first. To get a newer release, see [Launch and update](user-guides/launch-and-update.md).

## v1.2.1

- **A recording says when its video or a stream did not go in.** Adding a video part or a stream to a recording you already made, with `detail recording add-video` or `add-stream`, from the recording's page, or with `add_video_part` or `add_stream` in Python, could stop with an error and leave the recording looking complete: its status said **ready** and it had no video. A script that then skipped recordings it had already made skipped that one. Now the recording's status is `importing` while the video or stream is added, and `failed` if that stops with an error, or `cancelled` if you stop it or the command is closed. It returns to `ready` when a video or a stream next goes in. The Recordings table shows it, `detail experiment status` and `detail recording status` print it, and in Python it is `Recording.import_status`. A recording that was ready also reads `failed` after a part or a stream you add to it later is refused, until one goes in; it keeps what it had.
- **These adds are listed under Imports.** A video part or a stream added to one recording, in the app or from a terminal, is listed under **Imports** on **Active processes** while it goes and when it is done, like an import from **Add recordings**.
- **A video that fails to copy leaves no partial file.** If the disk filled up while a video was copied in, the part of the file already copied stayed in the experiment. It is now removed.
- **Two changes to one recording at the same moment are both kept.** A calibration, a region, a name or a stream saved while a run finished, or while a video was being added, could be lost with no error. Two videos added to one recording at once now take turns; the second says it is waiting.
- **On Windows, a page no longer fails when it reads a table that is being rewritten.** Opening a result, a comparison, a stream or a recording's timestamps at the moment Detail replaced the file could fail with "Permission denied". Detail now waits a moment and reads it.

Recordings made before this version are not marked. One with a name and no video may be a recording whose video never went in: add the video again.

## v1.2.0

- **An experiment is open on one computer at a time.** Several people can share one data folder, and before this, two computers could open the same experiment and write to it at once, so one computer's changes could silently replace the other's. Now the second computer is told who has it and since when, in the app, the CLI and Python: *This experiment is in use on lab-ws-3 since 14:02. Close Detail there first.* The experiment is free a few minutes after the last Detail window, command or run on that computer ends.
- **Take over an experiment left open on another computer.** If that computer crashed or was turned off, answer **Open here** in the app, or run `detail experiment take-over --experiment <experiment folder>`. If Detail is still running there and nobody can close it, **Take over anyway** in the app, or `--force`, takes it: the warning first lists the runs that will stop there.
- **Commands that only read work while another computer has the experiment.** `experiment status`, `experiment check` and the `list` and `status` commands, among others; the [CLI reference](cli.md#one-computer-at-a-time) lists them all.
- **In Python, `Experiment.open` takes `take_over=` and `read_only=`.** `read_only=True` opens an experiment another computer has, to read it.

**If several computers open experiments in one data folder, update Detail on all of them together.** A copy older than v1.2.0 does not know about this protection: it neither refuses nor is refused, so two computers could still write to the same experiment. A computer without an id from its operating system, mostly a container, needs one before it opens an experiment ([Troubleshooting](troubleshooting.md#which-computer)).

## v1.1.1

- **A run with a file Detail cannot read says so once, and names the file.** Opening a clustering run whose labels file could not be read showed the same error three times, without the file's name. It now shows one message, with the file. A clustering run whose clips this version cannot read no longer shows an error when it opens: Audit says *This run's clips are not built*, and Interpret offers **Build the node cache**. When that build ends, Audit shows the clips; before, it did so only after you left the run and opened it again. Browse also follows a clip you remove on Audit. On Home, an experiment that only a test version made says *Made by a pre-release Detail; not supported.* on its card, and its window says to make it again, not to fix the file.
- **A background job on a Windows drive opened from WSL keeps working.** A job on `/mnt/c` or `/mnt/d` could fail after about a minute with `FileNotFoundError` while something read its progress, and its `job.json` was gone afterwards. Detail now waits a moment and tries again.
- **A run that fails or is stopped partway stops the work it started.** When a distill or processing run failed or was interrupted, a worker it had started could keep running, and keep the GPU busy, with nothing watching it. The worker is now stopped, and its stage or recording is recorded as cancelled.
- **Files that only a test version of Detail made are refused.** Some kinds of file were written only by test versions from before v1.0.0, and Detail read each through code of its own, some of which could misread it. Each is now refused with one sentence, *Made by a pre-release Detail; not supported.*, wherever the item is listed and by `detail experiment check`. They are: an experiment folder with `sessions/` and no `recordings/`, a run made on downsampled video, keypoint runs in the per-track layout, an embedding run made with temporal stacking or derived from another run, a clustering run (or a snapshot of one) whose names were stored before labels had ids, and a stream with no shape. A node cache from before every cluster listed its clips reads as missing: Interpret opens to **Build the node cache**, which makes a new one. An experiment made by v1.0.0 or later has none of these files.
- **`detail recording backfill-kinematics` is removed.** Every embedding run since v1.0.0 saves its kinematics, so the command only served test versions' runs.

## v1.1.0

- **Detail checks every stored file against a table of formats.** A file made by a newer Detail is refused with a message, *This run was made by a newer Detail. Update Detail to open it.*, instead of being misread.
- **An older copy no longer drops what a newer one added.** When Detail rewrites a file, it keeps the settings it does not know.
- **One file that cannot be read costs only its recording, run or model.** The rest of the experiment opens, and the item is listed with the reason: in the side list, the run history, the Recordings table and the CLI's list and status commands. Those lists show what Detail reads anyway to draw them, so opening an experiment stays quick; the file check below reads everything. Only `config.yaml` can stop an experiment from opening.
- **Check an experiment's files.** `detail experiment check <dir>` reads every record, table and array and lists any this Detail cannot read. It changes nothing.
- **[Stored files](stored-files.md)** says what the number on a file means and what each message about a file means, and **[Troubleshooting](troubleshooting.md)** says what to do about a file Detail refuses.

## v1.0.0

The first labelled release.

- **It reads every file the way Detail did before it.** Nothing about an experiment you already have changes when you update to it.
- **Stored samples of every kind of file Detail writes.** Each later release is tested against them, so a change that would stop an older experiment from opening is caught before it reaches you.
- **Experiments lists an experiment it cannot read, with the reason.** One such experiment no longer keeps the others off the screen. An experiment made by a later release reads *This experiment was made by a newer Detail. Update Detail to open it.*, in the app, in the CLI and in Python.

**If several computers open experiments in one data folder, update Detail on all of them together before you use new features.** Some features of later releases (start and end times, fields of view, compound prompts, the GPU choice, SAM 3 detection runs, tracking several classes in one run, and the others each release's notes list) mark the experiment as needing that version or later. A copy of Detail older than v1.0.0 then refuses that experiment, and its window does not open while that experiment is in its workspace. From v1.0.0 on, an older copy lists the experiment as one it cannot read, with the reason.
