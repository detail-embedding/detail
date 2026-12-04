# Install on Windows

This page installs Detail on a Windows 10 or Windows 11 computer. Detail runs everything on
your computer's NVIDIA GPU.

## You will need

- **Windows 10 or 11 (64-bit), with an NVIDIA GPU.** To check for the GPU, press
  ++ctrl+shift+esc++ to open Task Manager, click **More details** if you see it, then the
  **Performance** tab. One of the **GPU** entries on the left must say **NVIDIA**. If none
  does, Detail cannot run on your computer. The other
  [hardware Detail needs](index.md#hardware-and-disk-space) is on the guides' first page.
- **25 GB free on drive `C:`.**
- **An internet connection.** The install downloads a few gigabytes, and the AI models in
  [Configure Detail](configure.md) about 5 GB more.
- **About an hour**, most of it waiting for downloads.
- **Administrator rights for two things only**, and only if your computer needs them:
    - Installing or updating the NVIDIA driver (step 1). Most computers with an NVIDIA GPU
      already have one, and step 1 checks.
    - Installing Git with winget (step 2). If Git is already installed, or you install it
      the other way in step 2's **If you don't have administrator rights** box, you need none.

    Everything else installs into your own user folder and needs no administrator rights.

??? info "On a work or university computer without administrator rights"
    Ask your IT department for these two things, and do the rest of this page yourself:

    1. "Please make sure the NVIDIA driver is installed and up to date."
    2. "Please install Git for Windows (git-scm.com)."

    If you are allowed to install programs for yourself, you can install Git on your own
    instead: see step 2.

## The steps at a glance

Each box is one step on this page. Click a box to go to that step. The tags say where the step happens.

<div class="guide-flow" markdown>

1. [Check the NVIDIA driver](#1-check-the-nvidia-driver) <span class="where where-powershell">PowerShell</span> <span class="note">Update it only if the check fails.</span>
1. [Install Git and uv](#2-install-git-and-uv) <span class="where where-powershell">PowerShell</span>
1. [Download Detail](#3-download-detail) <span class="where where-powershell">PowerShell</span>
1. [Create the environment and install Detail](#4-create-the-environment-and-install-detail) <span class="where where-powershell">PowerShell, same window</span>
1. [Launch Detail](#5-launch-detail) <span class="where where-powershell">PowerShell, same window</span> <span class="where where-detail">Detail window</span> <span class="note">Then go on to Configure Detail.</span>

</div>

## Before you start: open PowerShell

Every command on this page runs in **PowerShell**, the Windows terminal.

1. Click the Start menu and type `PowerShell`.
2. Click **Windows PowerShell**. Do not choose the one marked **ISE** or **(x86)**.

A window opens with a prompt like `PS C:\Users\yourname>`. Keep it open while you work through
this page.

??? info "About this step: running a command"
    To run a command from this page:

    1. Click the copy button at the right edge of the command's grey box.
    2. Click inside the PowerShell window and right-click. PowerShell pastes on right-click
       (++ctrl+v++ also works on Windows 11).
    3. Press ++enter++.
    4. Wait for the `PS ...>` prompt to come back before running the next command.

    If you close PowerShell partway through, open it again the same way. From step 4 on,
    go back into the Detail folder first:

    ```
    cd $HOME\detail
    ```

## 1. Check the NVIDIA driver

The driver is the software that lets Windows use the GPU. In **PowerShell**, run:

```
nvidia-smi
```

- **A table prints with your GPU's name, and its top line includes `CUDA Version`:** the
  driver is installed. Go on to step 2.
- **`nvidia-smi` is not recognized, or it prints an error:** install the driver as below.

To install or update the driver (this needs administrator rights):

1. Open [NVIDIA drivers](https://www.nvidia.com/download/index.aspx).
2. Choose your GPU (its name is in Task Manager's GPU entry), download the driver, and run
   the installer with its default choices.
3. Restart the computer when it asks, then run `nvidia-smi` again.

??? info "About this step"
    Detail's AI models use NVIDIA's CUDA software, which comes with the driver. The
    `CUDA Version` on the table's top line is the newest CUDA your driver supports. The
    install in step 4 picks the PyTorch build that matches it. If your driver turns out to
    be too old, Detail's **Configuration** screen says so later, and you update it then.

??? warning "If this doesn't work"
    - **`nvidia-smi` is still not recognized after installing:** Windows has not restarted
      since the install. Restart and try again.
    - **"NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver":**
      reinstall the driver, then restart.
    - **You don't have administrator rights:** ask your IT department to install or update
      the NVIDIA driver. You can do steps 2 to 4 while you wait.

## 2. Install Git and uv

Detail needs two free tools: **Git** downloads Detail and its updates, and **uv** installs
Detail and the libraries it uses.

First see whether your computer has them already. In **PowerShell**, run:

```
git --version
```

```
uv --version
```

If both print a version number, skip to step 3. Otherwise install the one that is missing.

**Git:** install it with **winget**, the program installer built into Windows:

```
winget install --id Git.Git -e
```

The first time, winget asks you to agree to its source terms: type `Y` and press ++enter++.
Windows asks whether to allow an app to make changes to your device: click **Yes**.

**uv:** install it with its own installer. It needs no administrator rights:

```
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

It ends with `everything's installed!`.

**Close PowerShell and open it again**, so it finds the new tools. Then check each one again:

```
git --version
```

```
uv --version
```

Each prints a version number.

??? info "About this step"
    - **Git** downloads Detail, and later fetches its updates.
    - **uv** installs Detail and its libraries into a separate folder, its *environment*, so
      they cannot clash with other Python software on the computer. It also downloads the
      version of Python that Detail needs, so you do not install Python yourself.

    The uv command downloads uv's official installer from its makers' website and runs it.
    It installs uv into your own user folder. PowerShell only looks for new programs when it
    starts, which is why you reopen it.

??? warning "If you don't have administrator rights"
    Only the winget command for Git needs them. Click **No** if Windows asks for an
    administrator password, then install Git for yourself only:

    1. Open [Git for Windows](https://git-scm.com/install/windows) and click the link to
       download the latest **x64** version.
    2. Run it. If it asks whether to install for all users or only for you, choose only for
       you. Keep its other default choices.
    3. Close PowerShell, open it again, and run `git --version`.

    If you are not allowed to install programs at all, ask your IT department to install
    Git for Windows.

??? warning "If this doesn't work"
    - **winget fails with an error such as `0x8a15000f` "Data required by the source is
      missing", `winget` is not recognized, or your organization blocks it:** install Git
      from its own installer, as in the box above. It works with or without administrator
      rights.
    - **Your security software shows a warning and stops the uv command**, such as
      CylancePROTECT's "powershell.exe performed a suspicious action": the security
      software, not Detail or uv, refused the command. Send your IT department the command
      you ran, the text of the warning, and this note: "This installs uv, a Python package
      manager, from astral.sh into my user folder." When they allow it, run the command
      again. The same applies if a later command on this page is stopped this way.
    - **A tool is not recognized after reopening PowerShell:** close every PowerShell window
      and open a new one. If it is still not found, restart the computer.

## 3. Download Detail

In **PowerShell**, go to your home folder:

```
cd $HOME
```

Download Detail into a new folder there, named `detail`:

```
git clone https://github.com/detail-embedding/detail.git detail
```

Go into it:

```
cd detail
```

**Check:** the prompt now ends in `\detail>`.

??? info "About this step"
    Your home folder is `C:\Users\yourname`, so Detail ends up in `C:\Users\yourname\detail`.
    Detail is public, so the download needs no account and no sign-in.

??? warning "If this doesn't work"
    - **"destination path 'detail' already exists":** Detail was downloaded before. Run
      `cd detail` and go on to step 4.

## 4. Create the environment and install Detail

In the same **PowerShell** window, still inside the `detail` folder (the prompt ends
in `\detail>`), create the environment:

```
uv venv --seed --python 3.12
```

It ends with a line starting `Activate with:`. Skip that: nothing on this page needs it.

Install Detail and everything it needs into it:

```
uv pip install -e ".[yolo,torch,gui,analysis,sam3]" --torch-backend=auto
```

This downloads several gigabytes and can take ten minutes or more. Wait for the prompt.

**Check:**

```
.venv\Scripts\detail.exe --help
```

A list of Detail commands prints.

??? info "About this step"
    The environment is the `.venv` folder inside `detail`. Everything Detail installs goes
    there and nowhere else, so removing that folder removes it all. If your computer has no
    Python 3.12, uv downloads one for the environment. It does not change any other Python
    on your computer.

    You run uv from inside the `detail` folder, and uv installs into the `.venv` folder it
    finds there. Detail's programs are in `.venv\Scripts`, and this page always runs them
    by that path, so there is nothing to switch on first.

    The words in brackets are optional parts of Detail to include: `yolo` and `sam3` for
    detection models, `torch` for the AI libraries, `gui` for the desktop app, and `analysis`
    for clustering. `--torch-backend=auto` reads your NVIDIA driver and installs the
    PyTorch build that can use your GPU.

??? warning "If this doesn't work"
    - **"No virtual environment found":** you are not in the `detail` folder. Run
      `cd $HOME\detail` and run the command again.
    - **The install stops with an error:** run the same install command again. A dropped
      download is the usual cause, and uv keeps the files it already downloaded.
    - **You typed `python` or `detail` on its own and got "No module named torch" or "not
      recognized":** those reach a different Python, or nothing. Use the full path from the
      `detail` folder instead: `.venv\Scripts\python.exe` and `.venv\Scripts\detail.exe`.
    - **You use Anaconda or Miniconda,** and the prompt starts with `(base)` or another name
      in brackets: run `conda deactivate`, then run this step's commands again.

## 5. Launch Detail

In the same **PowerShell** window, still inside the `detail` folder:

```
.venv\Scripts\detail-gui.exe
```

The Detail window opens on **Experiments**, which is empty for now:

![The Detail window on first launch: the mode buttons along the top and an empty Experiments list.](../assets/user-guides/install/first-launch.png)

Leave it open and go on to [Configure Detail](configure.md).

??? info "About this step"
    PowerShell stays busy while Detail is open, and closing PowerShell closes Detail. Use a
    second PowerShell window for any other commands.

### Optional: add a desktop shortcut

A shortcut on your desktop launches Detail with a double-click. In a **new PowerShell**
window, run:

```
$s = (New-Object -ComObject WScript.Shell).CreateShortcut("$([Environment]::GetFolderPath('Desktop'))\Detail.lnk"); $s.TargetPath = "$HOME\detail\.venv\Scripts\detail-gui.exe"; $s.WorkingDirectory = "$HOME\detail"; $s.Save()
```

**Check:** a **Detail** icon appears on your desktop.

When you start Detail from the shortcut, a second, black window opens beside it. Leave it
open: it is the window Detail runs in, and closing it closes Detail.

??? info "Make the shortcut without PowerShell"
    1. Open File Explorer, click the address bar, type `%USERPROFILE%\detail\.venv\Scripts`
       and press ++enter++.
    2. Right-click **detail-gui** (shown as `detail-gui.exe` if file extensions are on).
    3. On Windows 11, click **Show more options**.
    4. Click **Send to**, then **Desktop (create shortcut)**.

## Launch it again later

Double-click the **Detail** shortcut on your desktop, if you made one. Or open PowerShell and
run:

```
cd $HOME\detail; .venv\Scripts\detail-gui.exe
```

## Update Detail

Close Detail first. Then, in PowerShell, go to the Detail folder:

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

Then launch Detail again.

## Next

[Configure Detail](configure.md).
