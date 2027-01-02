# Release notes

What changed in each labelled release of Detail, newest first. To get a newer release, see [Launch and update](user-guides/launch-and-update.md).

## v1.4.0

- **Runs wait their turn.** Every run now joins one queue on your computer and starts when a GPU is free: one run on a GPU at a time, in the order you added them, across all your experiments. Before this, two runs started together shared one GPU, and one of them often failed for lack of memory. Work that needs no GPU runs beside it.
- **Any free GPU is the default.** The **GPUs** row in the launch windows lists the GPUs your computer has, by number and name, with **Any free GPU** ticked. It replaces the "CUDA device" number. `--device` left out means the same on the command line.
- **Detail waits while another program is using a GPU.** The run says so, *waiting for GPU 1, in use by another program*, and **Start anyway** starts it there after a warning.
- **Active processes is the queue's screen.** It lists what will run next and why each run waits, with buttons to pause the queue or one run, move a run, start it anyway and cancel it. A run's own page says the same while it waits, and **Remove from queue** takes back a run that has not started.
- **`detail queue` does the same in a terminal:** `list`, `show`, `pause`, `resume`, `move`, `remove`, `cancel`, `start-anyway` and `set`. `--no-wait` returns once a run is queued. In Python it is `detail.api.queue.Queue`.
- **Closing Detail changes nothing.** The queue keeps going with the app closed and the terminal gone.
- **After the computer restarts,** runs that were waiting carry on the next time you open Detail or use a command. A run that was cut off waits for you: **Resume cut-off runs**, or `detail queue resume`.
- **A tool that runs out of GPU memory says which run is using that GPU.** Test prompts, the keypoint test and Quick segment are not queued: they run at once, beside your runs. They now offer to pause the queue or to use another GPU.
- **The launch windows grey Run and say why** while something is missing, and processing and analysis runs start from the same window.
- **A keypoint distill can start without a cut-off when the patch method is the teacher.** It teaches at 0.6; before, it refused to run until you chose one. When the runs you teach from come from methods with different defaults, Detail asks you for one.
- **An exported experiment's list of files no longer names your account.** An archive made by **Export experiment** said of every file whose account it was. Some files inside can still hold it: a model you trained and a run's log keep the paths of the computer they were made on.
- **A folder of videos gets one alias.** Importing several videos from one folder at the same moment could register that folder two or three times under different aliases.

**Install Detail again after you update.** This release needs Ultralytics 8.4.87 or newer. With an older one, a detection or a training could run on another GPU than the one it was given, so Detail now refuses to use it and says which command updates it. The commands are in [Launch and update](user-guides/launch-and-update.md).

**For scripts.**

- `detection run`, `tracking run` and `embedding run`, and the Python calls behind them, join the queue too. The run they return has no id until it has started: `run.id` is `None` before that, so read it after `run.wait()`.
- Their first line changed: `queued detection for cage_a: run_001`, then `started: det_01` once it runs. Before, it was `submitted detection: det_01`.
- A run of one recording is now a run of its experiment too, with an id like `run_001` beside the recording's own `det_01`.
- A run of one recording takes about 2 s longer from start to end, for the queue and the run's own process. Recordings given to one run together (`process detection`) start side by side, and finish sooner than before.
- `--device N` is now the GPU's number in `nvidia-smi`. Before, it was PyTorch's number, which can differ on a computer with GPUs of different models: check yours once.

**If several computers open experiments in one data folder, update Detail on all of them together.** Once a run was started with **Any free GPU**, a Detail older than v1.1.0 refuses to open that experiment. One from v1.1.0 to v1.3.0 still opens it, but knows nothing of the queue: its runs do not wait their turn, it reads **Any free GPU** as GPU 0, and it lets you delete what a waiting run is going to read.

## v1.3.0

- **A run finishes on the code it started with.** Before this, updating Detail (`git pull`, a reinstall) while a run was going could leave that run on a mix of old and new code: the workers it started after the update used the new files, and nothing said so. Now Detail copies its own code when you start a run, and every part of that run uses the copy to the end. Running work is not touched by an update.
- **After an update, restart Detail before you start new runs.** An app or a command that was open during the update refuses to start a run or import a video, with *Detail was updated. Restart Detail to start new runs.* The app also shows that line under its top buttons, with a **Restart Detail** button that closes Detail and opens it again. Closing Detail before you update is still the simplest way.
- **A run stops a recording whose libraries changed under it.** Each run records the Python version and the library versions it started with. If a reinstall changes them while the run is going, its next recording stops with *The libraries changed while this run was going. Start the rest again.* and names what changed; the recordings already finished are kept, and **Retry incomplete recordings** runs the rest.
- **Every run records what it ran with.** Each job's folder gains `build.yaml`: the build of Detail, the Python version and the exact version of every library.
- **The build's name says how far it is past its release.** The top bar and `detail version` read `v1.3.0 plus 14 changes` where they read `v1.3.0` before. The `+` after the commit now means Detail's own code was edited (the `detail` folder or `pyproject.toml`); an edit to the docs or the tests no longer shows it.
- **`detail doctor` has a Code copies row and a Library versions check.** The row says how many copies of its code Detail is keeping for runs, their size, and how many are in use. The check says whether the installed libraries are inside the ranges this Detail was written for.
- **Six buttons no longer freeze their window while a run starts.** Generate dataset, Label dataset, Train model, Distill, Resume training and Resume distill gray their form and say *Starting…*. A run that is being started cannot be stopped part-way, so **Cancel** is grayed for that moment, there and in the analysis launch window.
- **On Windows, a run no longer fails over a character its log cannot hold.** `worker.log` and `coordinator.log` were written in the Windows encoding, and a run ended with a `UnicodeEncodeError` when a line held a character that encoding lacks, such as an arrow. They are now UTF-8 on every computer.
- **A job that could not be started says so.** If starting an analysis, an export, a dataset or a training run failed part-way (a full disk, say), it was left reading *running* with nothing behind it. It now reads *failed*, with the reason, when the experiment is next opened.
- **Resume distill works when training stopped before its first checkpoint.** It failed every time with *has no checkpoint to resume from*. It now keeps the labeled dataset and trains a new model.

The copies are in Detail's own folder on each computer (`~/.config/detail/code/`), about 9 to 12 MB for each version with work still going; Detail removes each one when its work is done, and there is nothing to set up. The first run after an update takes a little longer to start while the copy is made, several seconds on Windows. [Troubleshooting](troubleshooting.md) has an entry for each new message.

**Let running work finish, or stop it, before you update to this release.** A run started by an earlier Detail has no copy of its code. If Detail is updated to v1.3.0 while that run is going, each recording it has not started yet fails with *This process was not started from a run's copy of Detail's code.* The recordings already finished are kept, and **Retry incomplete recordings** after the update runs the rest. Runs started by v1.3.0 or later are not affected by later updates.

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
