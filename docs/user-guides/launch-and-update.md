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
stand. **Video imports do not**: they run inside Detail, so closing it stops them, and
those recordings are marked **failed**. Leave Detail open until every import says
**ready**.

If you close Detail while something is running, it asks first, in a window called
**Still in progress**:

- **Cancel runs & quit** stops everything that is running, then closes.
- **Leave running & quit** closes and leaves the runs going. When only imports are
  running it says **Quit anyway**, because they stop either way.
- **Don't quit** keeps Detail open.

## Update Detail

Close Detail first.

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
