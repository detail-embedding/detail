# Launch and update

Already installed Detail? Here is how to start it again, and how to get the latest version.
{ .lead }

Pick your computer's tab. The commands assume Detail is in the `detail` folder in your home
folder, where the install pages put it. If you downloaded it somewhere else, use that folder in
the `cd` command.

## Launch Detail

=== "Windows"

    Double-click the **Detail** shortcut on your desktop, if you made one
    ([how](install-windows.md#recommended-add-a-desktop-shortcut)). Or open **PowerShell** and
    run:

    ```
    cd $HOME\detail; .venv\Scripts\detail-gui.exe
    ```

=== "macOS"

    Open **Terminal**, then run these three commands:

    ```
    cd ~/detail
    ```

    ```
    source .venv/bin/activate
    ```

    ```
    detail-gui
    ```

=== "Linux"

    Open a terminal, then run these three commands:

    ```
    cd ~/detail
    ```

    ```
    source .venv/bin/activate
    ```

    ```
    detail-gui
    ```

    If you installed without `sudo`, type your longer launch command in place of `detail-gui`
    (see [If you can't use `sudo`](install-linux.md#if-you-cant-use-sudo)).

!!! success "Done"
    The Detail window opens.

??? failure "Not yet: on Linux, the terminal prints `Could not load the Qt platform plugin "xcb"`"
    See the **Not yet** box in [Launch Detail](install-linux.md#9-launch-detail) on the Linux
    install page.

## Closing Detail while something runs

Runs carry on without Detail: detection, tracking, distills and the rest each run as
their own process, so you can close the window and open it again later to see how they
stand. **Runs that wait in the queue start without Detail too**: each starts when a GPU is
free, with Detail closed ([Manage the
queue](../how-to/detect-and-track.md#manage-the-queue)). **Video imports do not**: they run
inside Detail, so closing it stops them, and those recordings are marked **failed**. Leave
Detail open until every import says **ready**.

If you close Detail while something is running or waiting, it asks first, in a window called
**Still in progress**. It counts the runs that wait on a line of their own, such as *2 runs are
waiting in the queue. They start when a GPU is free, with Detail closed.*

- **Cancel runs & quit** stops everything that is running, cancels the runs that wait, then
  closes.
- **Leave running & quit** closes and leaves the runs going, and the waiting runs in the
  queue. When only imports are running it says **Quit anyway**, because they stop either way.
- **Don't quit** keeps Detail open.

### After the computer restarts

Detail starts nothing when you log in. The next time you open Detail, or run a `detail`
command:

- **Runs that were waiting** carry on by themselves, in their order.
- **A run that was going** when the computer restarted was cut off. It waits for you: Detail
  says *1 run was cut off by a restart. Resume it to run it again.* under the top buttons.
  Click **Show Active processes →**, then **Resume cut-off runs** to run it again, or select
  it and click **Cancel run** to drop it. The steps are in [Manage the
  queue](../how-to/detect-and-track.md#after-the-computer-restarts).

## Update Detail

Close Detail first. Runs that are going can stay: each run keeps the code it started with,
so an update does not change it.

=== "Windows"

    In **PowerShell**, go to the Detail folder:

    ```
    cd $HOME\detail
    ```

    Download the latest version:

    ```
    git pull
    ```

    If it printed a list of changed files, reinstall so any new libraries arrive:

    ```
    uv pip install -e ".[yolo,torch,gui,analysis,sam3]" --torch-backend=auto
    ```

=== "macOS"

    In **Terminal**, go to the Detail folder and switch its environment on:

    ```
    cd ~/detail
    ```

    ```
    source .venv/bin/activate
    ```

    Download the latest version:

    ```
    git pull
    ```

    If it printed a list of changed files, reinstall so any new libraries arrive:

    ```
    uv pip install -e ".[yolo,torch,gui,analysis,sam3]"
    ```

=== "Linux"

    In a terminal, go to the Detail folder and switch its environment on:

    ```
    cd ~/detail
    ```

    ```
    source .venv/bin/activate
    ```

    Download the latest version:

    ```
    git pull
    ```

    If it printed a list of changed files, reinstall so any new libraries arrive:

    ```
    uv pip install -e ".[yolo,torch,gui,analysis,sam3]"
    ```

Then [launch Detail](#launch-detail) again.

!!! success "Done"
    `git pull` says `Already up to date.`, or the reinstall finishes and the prompt comes back.

### If Detail was open during the update

A Detail that was open while you updated starts no new run and imports no video. It says:

```
Detail was updated. Restart Detail to start new runs.
```

The app shows this under the buttons at the top of its main window for as long as the code on
disk differs from the code the app started with, and each window that starts a run refuses with
the same sentence. Once the update has finished, the reinstall included, click **Restart Detail**
beside it. Detail closes and opens again, and asks first if something is running
([Closing Detail while something runs](#closing-detail-while-something-runs)). Results, previews
and the tools that run inside the app still work in the meantime.

- **A command** prints the sentence as an error only when the code changed while it ran. Run
  it again.
- **A Python script or notebook** notes Detail's code when it opens or creates its first
  experiment, not at `import detail`. If you update in between, it takes the new code as its
  start and does not refuse, though it has already loaded parts of the old code. Start the
  script again after every update.
- **A code file rewritten with the same content counts as an update** in an app or script
  that has not started a run yet, because until then Detail goes by each file's size and
  time. Switching to another git branch and back does this. Restart Detail. After its first
  run, Detail compares the content, and such a file is no longer taken for an update.

### Runs that are going during an update

A run that is going carries on with the code it started with, to its end. Every later
recording of the run uses that code too.

The libraries are not kept this way: every run uses the ones that are installed. If the
reinstall changes a library, a run that is going stops its next recording with
`The libraries changed while this run was going. Start the rest again.` The recordings it
had finished are kept. Retry the rest when the reinstall is done
([Troubleshooting](../troubleshooting.md#libraries-changed)). To avoid this, reinstall when no
run is going.

A retry or a resume (of a training run or a distill) is a new start: it runs the code of the
Detail you start it from, with the libraries installed at that moment.

**Updating from a release in which runs did not keep their code yet?** Let its runs finish
first. A run started by that older Detail has no copy, and the recordings it has not started
fail after the update with `This process was not started from a run's copy of Detail's code.`
Retry them from the updated Detail.

## Going back one version

Use this when a new release misbehaves and you want the one before it.

1. Close Detail.
2. In a terminal, in the Detail folder, list the releases:

    ```
    git tag --list "v*"
    ```

3. Move to the earlier one, for example `v1.0.0`:

    ```
    git checkout v1.0.0
    ```

4. Reinstall, so the libraries match that release. On Windows:

    ```
    uv pip install -e ".[yolo,torch,gui,analysis,sam3]" --torch-backend=auto
    ```

    On macOS or Linux, switch the environment on first (`source .venv/bin/activate`), then:

    ```
    uv pip install -e ".[yolo,torch,gui,analysis,sam3]"
    ```

5. [Launch Detail](#launch-detail) again.

**An experiment a newer Detail has used may then be refused.** If it stored something the
earlier release would misread, the earlier release will not open it and says *This experiment
was made by a newer Detail. Update Detail to open it.* Nothing in the experiment is changed or
lost: [update Detail](#update-detail) and it opens again. Experiments that never used such a
feature open in both releases. [Troubleshooting](../troubleshooting.md#newer-detail) says how to
list the files the earlier release cannot read.

To return to the newest release: `git checkout main`, then [update Detail](#update-detail).
