# Installing on Windows

Let's get Detail installed on your Windows machine!
{ .lead }

Already installed? See [Launch and update](launch-and-update.md).

<div class="fit" markdown>

**You will need:**

- Windows 10 or 11 (64-bit), with an NVIDIA GPU (to check, see
  [Does my computer have an NVIDIA GPU?](index.md#does-my-computer-have-an-nvidia-gpu))
- 25 GB free on drive C:
- Administrator rights, if the NVIDIA driver needs installing or updating
- A Hugging Face account (step 0 shows how to make one)
- Your favorite beverage and an hour to spare

</div>

!!! info ""
    You will need administrator rights only to install or update the NVIDIA driver (step 3).
    Everything else installs into your own user folder.

    On a work or university computer without administrator rights, ask your IT department to
    "make sure the NVIDIA driver is installed and up to date", and do the rest of this page
    yourself.

## Install at a glance

Just eight steps to get you started with Detail. Click a box to go to that step. The tags say
where the step happens.

<div class="guide-flow from-zero" markdown>

1. [Make a Hugging Face account](#0-make-a-hugging-face-account) <span class="where where-web">Hugging Face website</span>
1. [Request access to the models](#1-request-access-to-the-models) <span class="where where-web">Hugging Face website</span> <span class="note">Approval takes a while, so do it first.</span>
1. [Open PowerShell](#2-open-powershell) <span class="where where-powershell">PowerShell</span>
1. [Check the NVIDIA driver](#3-check-the-nvidia-driver) <span class="where where-powershell">PowerShell</span> <span class="note">Update it only if the check fails.</span>
1. [Install Git and uv](#4-install-git-and-uv) <span class="where where-powershell">PowerShell</span>
1. [Download Detail](#5-download-detail) <span class="where where-powershell">PowerShell</span>
1. [Create the environment and install Detail](#6-create-the-environment-and-install-detail) <span class="where where-powershell">PowerShell, same window</span>
1. [Launch Detail](#7-launch-detail) <span class="where where-powershell">PowerShell, same window</span> <span class="where where-detail">Detail window</span> <span class="note">Then go on to Configure Detail: Hugging Face access and the models.</span>

</div>

## 0. Make a Hugging Face account

Detail's AI models download from Hugging Face, a website that hosts model weights. You need a
free account there.

If you do not have one, create a free account at
[Hugging Face sign-up](https://huggingface.co/join) and confirm your email address.

!!! success "Done"
    You can sign in to Hugging Face, and your email address is confirmed. Go on to
    [step 1](#1-request-access-to-the-models).

## 1. Request access to the models

Two of Detail's models, SAM 3 and DINOv3, are "gated", meaning you need to request access
before you can download them. Approval usually takes less than 30 minutes, so request it now,
while Detail installs.

1. Open the model's page on Hugging Face:
    - [SAM 3](https://huggingface.co/facebook/sam3)
    - [DINOv3](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m). This one
      request covers every size of DINOv3.
2. On the page's **Model card** tab, find the box at the top titled **You need to agree to
   share your Hugging Face information to access this model**.
3. If the box shows **Log in** and **Sign Up** buttons, you are not signed in. Click **Log
   in**, sign in, and you come back to the same page.
4. Signed in, the box holds the model's terms and a short form. Fill in every field and
   submit the form.

Your request goes to the model's makers, Meta. Hugging Face emails you when it is approved.
You download the models later, in [Configure Detail](configure.md).

!!! success "Done"
    Each model you asked for is listed under
    [Gated repositories](https://huggingface.co/settings/gated-repos) in your Hugging Face
    settings. You don't need to wait for approval: go on to
    [step 2](#2-open-powershell).

## 2. Open PowerShell

Every command on this page runs in **PowerShell**, the Windows terminal.

1. Click the Start menu and type `PowerShell`.
2. Click **Windows PowerShell**. Do not choose the one marked **ISE** or **(x86)**.

A window opens with a prompt like `PS C:\Users\yourname>`. Keep it open while you work through
this page.

??? info "New to the terminal?"
    A terminal is a window where you type commands instead of clicking. PowerShell is the
    Windows terminal. The prompt, `PS C:\Users\yourname>`, means it is ready for a command.

    To run a command from this page:

    1. Click the copy button at the right edge of the command's grey box.
    2. Click inside the PowerShell window and right-click. PowerShell pastes on right-click
       (++ctrl+v++ also works on Windows 11).
    3. Press ++enter++.
    4. Wait for the `PS ...>` prompt to come back before running the next command. Some
       commands take minutes and print a lot of text while they work. That is normal.

    Red text or a line containing `error` usually means the command failed. Stop there and
    check that step's **Not yet** box before going on.

    If you close PowerShell partway through, open it again the same way. From step 6 on,
    go back into the Detail folder first:

    ```
    cd $HOME\detail
    ```

!!! success "Done"
    **PowerShell** is open, and its prompt looks like `PS C:\Users\yourname>`. Go on to
    [step 3](#3-check-the-nvidia-driver).

## 3. Check the NVIDIA driver

The driver is the software that lets Windows use the GPU. In **PowerShell**, run:

```
nvidia-smi
```

!!! success "Done"
    You see a table with your GPU's name, and its top line includes `CUDA Version` (or
    `CUDA UMD Version` on newer drivers): the driver is installed. Go on to
    [step 4](#4-install-git-and-uv).

??? failure "Not yet: `nvidia-smi` is not recognized, or prints an error: install the driver"
    This needs administrator rights.

    1. Open [NVIDIA drivers](https://www.nvidia.com/download/index.aspx).
    2. Choose your GPU (its name is in Task Manager's GPU entry), download the driver, and run
       the installer with its default choices.
    3. Restart the computer when it asks, then run it again:

        ```
        nvidia-smi
        ```

    **Still not working?**

    - **`nvidia-smi` is still not recognized after installing:** Windows has not restarted
      since the install. Restart and try again.
    - **"NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver":**
      reinstall the driver, then restart.
    - **You don't have administrator rights:** ask your IT department to install or update
      the NVIDIA driver. You can do steps 4 to 6 while you wait.

??? info "About this step"
    Detail's AI models use NVIDIA's CUDA software, which comes with the driver. The
    `CUDA Version` on the table's top line is the newest CUDA your driver supports. The
    install in step 6 picks the PyTorch build that matches it. If your driver turns out to
    be too old, Detail's **Configuration** screen says so later, and you update it then.

## 4. Install Git and uv

Detail needs two free tools: **Git** downloads Detail and its updates, and **uv** installs
Detail and the libraries it uses.

First see whether your computer has them already. In **PowerShell**, run:

```
git --version
```

```
uv --version
```

!!! success "Done"
    Both print a version number. Go on to [step 5](#5-download-detail).

??? failure "Not yet: `git` or `uv` is not recognized: install it"
    **Git:** install it with its own installer:

    1. Open [Git for Windows](https://git-scm.com/install/windows) and click the link to
       download the latest **x64** version.
    2. Run it. If it asks whether to install for all users or only for you, choose only for
       you: that needs no administrator rights. Keep its other default choices.

    If you are not allowed to install programs at all, ask your IT department to install Git
    for Windows.

    **uv:** install it with its own installer. It needs no administrator rights:

    ```
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    ```

    It ends with `everything's installed!`.

    **Close PowerShell and open it again**, so it finds the new tools. Then check each one
    again. Each prints a version number:

    ```
    git --version
    ```

    ```
    uv --version
    ```

    **Still not working?**

    - **A tool is still not recognized:** close every PowerShell window and open a new one. If
      it is still not found, restart the computer.
    - **Your security software shows a warning and stops the uv command**, such as
      CylancePROTECT's "powershell.exe performed a suspicious action": the security
      software, not Detail or uv, refused the command. Send your IT department the command
      you ran, the text of the warning, and this note: "This installs uv, a Python package
      manager, from astral.sh into my user folder." When they allow it, run the command
      again. The same applies if a later command on this page is stopped this way.

??? info "About this step"
    - **Git** downloads Detail, and later fetches its updates.
    - **uv** installs Detail and its libraries into a separate folder, its *environment*, so
      they cannot clash with other Python software on the computer. It also downloads the
      version of Python that Detail needs, so you do not install Python yourself.

    The uv command downloads uv's official installer from its makers' website and runs it.
    It installs uv into your own user folder. PowerShell only looks for new programs when it
    starts, which is why you reopen it.

## 5. Download Detail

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

!!! success "Done"
    The prompt now ends in `\detail>`. Go on to
    [step 6](#6-create-the-environment-and-install-detail).

??? failure "Not yet: it says “destination path 'detail' already exists”"
    A folder named `detail` is already in your home folder. Check what it holds:

    ```
    git -C detail remote get-url origin
    ```

    - **It prints `https://github.com/detail-embedding/detail.git`:** Detail was downloaded
      before. Go into it and get the latest version:

        ```
        cd detail
        ```

        ```
        git pull
        ```

        Then go on to [step 6](#6-create-the-environment-and-install-detail). There, uv asks whether to replace the
        environment that is already in the folder: type `y` and press ++enter++.

    - **It prints anything else, or an error:** the folder holds something other than
      Detail. Rename it, then run the `git clone` command again:

        ```
        Rename-Item detail detail-old
        ```

??? info "About this step"
    Your home folder is `C:\Users\yourname`, so Detail ends up in `C:\Users\yourname\detail`.
    Detail is public, so the download needs no account and no sign-in.

## 6. Create the environment and install Detail

In the same **PowerShell** window, still inside the `detail` folder (the prompt ends
in `\detail>`), create the environment:

```
uv venv --seed --python 3.12
```

Its last line suggests a command to "activate" the environment. You don't need it: this page
starts Detail's programs by their full path instead.

Install Detail and everything it needs into it:

```
uv pip install -e ".[yolo,torch,gui,analysis,sam3]" --torch-backend=auto
```

This downloads several gigabytes and can take ten minutes or more. Wait for the prompt.

Check that it installed:

```
.venv\Scripts\detail.exe --help
```

!!! success "Done"
    A list of Detail commands prints. Go on to [step 7](#7-launch-detail).

??? failure "Not yet: it says “not recognized” or prints an error"
    - **"No virtual environment found":** you are not in the `detail` folder. Go into it,
      then run the command again:

        ```
        cd $HOME\detail
        ```
    - **The install stops with an error:** run the same install command again. A dropped
      download is the usual cause, and uv keeps the files it already downloaded.
    - **You typed `python` or `detail` on its own and got "No module named torch" or "not
      recognized":** those reach a different Python, or nothing. Use the full path from the
      `detail` folder instead: `.venv\Scripts\python.exe` and `.venv\Scripts\detail.exe`.
    - **You use Anaconda or Miniconda,** and the prompt starts with `(base)` or another name
      in brackets: run this, then run this step's commands again:

        ```
        conda deactivate
        ```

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

## 7. Launch Detail

In the same **PowerShell** window, still inside the `detail` folder, launch Detail:

```
.venv\Scripts\detail-gui.exe
```

The Detail window opens on **Experiments**, which is empty for now:

![The Detail window on first launch: the mode buttons along the top and an empty Experiments list.](../assets/user-guides/install/first-launch.png)

!!! success "Done"
    The Detail window is open. Leave it open and go on to [Configure Detail](configure.md).

??? info "About this step"
    PowerShell stays busy while Detail is open, and closing PowerShell closes Detail. Use a
    second PowerShell window for any other commands.

### Recommended: add a desktop shortcut

A shortcut on your desktop launches Detail with a double-click. In a **new PowerShell**
window, run:

```
$s = (New-Object -ComObject WScript.Shell).CreateShortcut("$([Environment]::GetFolderPath('Desktop'))\Detail.lnk"); $s.TargetPath = "$HOME\detail\.venv\Scripts\detail-gui.exe"; $s.WorkingDirectory = "$HOME\detail"; $s.Save()
```

!!! success "Done"
    A **Detail** icon appears on your desktop.

When you start Detail from the shortcut, a second, black window opens beside it. Leave it
open: it is the window Detail runs in, and closing it closes Detail.

??? info "Make the shortcut without PowerShell"
    1. Open File Explorer, click the address bar, type this and press ++enter++:

        ```
        %USERPROFILE%\detail\.venv\Scripts
        ```

    2. Right-click **detail-gui** (shown as `detail-gui.exe` if file extensions are on).
    3. On Windows 11, click **Show more options**.
    4. Click **Send to**, then **Desktop (create shortcut)**.

## Next

[Configure Detail](configure.md).

Later, to launch Detail again or update it, see [Launch and update](launch-and-update.md).
