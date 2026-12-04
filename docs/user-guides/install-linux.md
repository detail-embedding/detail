# Install on Linux

This page installs Detail on a Linux computer with an NVIDIA GPU. The commands are for Ubuntu
22.04 or newer. Other Linux systems work too, with their own commands for installing system
software in steps 1 and 2.

Detail runs everything on your computer's NVIDIA GPU.

## You will need

- **A Linux computer with an NVIDIA GPU.** To check, [open a
  terminal](#before-you-start-open-a-terminal) and run `lspci | grep -i nvidia`. A line naming
  an NVIDIA device must print. If nothing prints, Detail cannot run on your computer. Check
  the [hardware](index.md#hardware-and-disk-space) Detail needs, too.
- **25 GB of free disk space** in your home folder.
- **An internet connection.** The install downloads several gigabytes.
- **Administrator rights (`sudo`) for steps 1 and 2 only.** Step 1 installs the NVIDIA driver
  and restarts the computer. Step 2 installs Git and the display libraries. Steps 3 to 7
  install into your own home folder and need no administrator rights.
- **About 30 minutes.** Less if the NVIDIA driver is already installed and your internet
  connection is fast.

??? info "If you can't use `sudo` on this computer"
    On a shared or managed computer, your account may not be allowed to use `sudo`. To check,
    run this in a terminal:

    ```
    groups
    ```

    If the list it prints includes `sudo`, you can use it: follow this page as written. If
    not, the computer's administrator has to do steps 1 and 2 for you. Send them this:

    - Step 1, only if `nvidia-smi` does not print a table with your GPU's name: install the
      NVIDIA driver and restart the computer.
    - Step 2, both commands: `sudo apt update`, then the `sudo apt install` line.

    Some of it may be installed already. If `nvidia-smi` prints the table, skip step 1. If
    `git --version` prints a version number, you can do steps 3 to 6 now, without waiting for
    the administrator. Step 7 opens Detail's window, and that needs step 2's display
    libraries.

    To open the window before the administrator has done step 2, you can get one of the
    libraries, `libxcb-cursor0`, without `sudo`. That is enough when the others are already
    installed:

    ```
    cd ~
    ```

    ```
    apt download libxcb-cursor0
    ```

    ```
    dpkg -x libxcb-cursor0_*.deb detail-libs
    ```

    Then, in step 7 and every time you launch Detail, type this in place of `detail-gui`:

    ```
    LD_LIBRARY_PATH=$HOME/detail-libs/usr/lib/x86_64-linux-gnu detail-gui
    ```

## The steps at a glance

Each box is one step on this page. Click a box to go to that step. The tags say where the step happens.

<div class="guide-flow" markdown>

1. [Install the NVIDIA driver](#1-install-the-nvidia-driver) <span class="where where-terminal">Terminal</span> <span class="note">Needs sudo. Skip if nvidia-smi already shows your GPU.</span>
1. [Install Git and the display libraries](#2-install-git-and-the-display-libraries) <span class="where where-terminal">Terminal</span> <span class="note">Needs sudo.</span>
1. [Install uv](#3-install-uv) <span class="where where-terminal">Terminal</span>
1. [Install Python 3.12](#4-install-python-312) <span class="where where-terminal">Terminal</span>
1. [Download Detail](#5-download-detail) <span class="where where-terminal">Terminal</span>
1. [Create the environment and install Detail](#6-create-the-environment-and-install-detail) <span class="where where-terminal">Terminal, same window</span>
1. [Launch Detail](#7-launch-detail) <span class="where where-terminal">Terminal, same window</span> <span class="where where-detail">Detail window</span> <span class="note">Then go on to Configure Detail.</span>

</div>

## Before you start: open a terminal

Every command on this page runs in a terminal. On Ubuntu, press ++ctrl+alt+t++, or open
**Terminal** from the applications menu. The prompt looks like `yourname@computer:~$`.

??? info "About this step: running a command"
    To run a command from this page:

    1. Click the copy button at the right edge of the command's grey box.
    2. Click inside the terminal and press ++ctrl+shift+v++ to paste. (++ctrl+v++ does not
       paste in a Linux terminal.)
    3. Press ++enter++.
    4. Wait for the prompt, ending in `$`, to come back before running the next command.

    The commands in steps 1 and 2 start with `sudo`, which runs them as administrator. The
    first `sudo` in a while asks for your password. Nothing appears while you type it, not
    even dots. Type it and press ++enter++. No other step uses `sudo`.

## 1. Install the NVIDIA driver

In the terminal, first check whether a working driver is already installed:

```
nvidia-smi
```

- **A table prints with your GPU's name** and a `CUDA Version` (or `CUDA UMD Version`) on its
  top line: the driver works. Skip to step 2.
- **`nvidia-smi` is not found, or prints an error:** install the driver.

Ubuntu picks and installs the right driver for your GPU:

```
sudo ubuntu-drivers install
```

**Restart the computer**, open a terminal again, and check:

```
nvidia-smi
```

A table prints with your GPU's name. Its top line includes `CUDA Version`, or
`CUDA UMD Version` on newer drivers.

??? info "About this step"
    The driver is the software that lets Linux use the GPU. Detail's AI models use NVIDIA's
    CUDA software, which comes with it. An old driver supports only old versions of CUDA, and
    so only old versions of PyTorch, the library the models run on.

    You can also install the driver from **Software & Updates ▸ Additional Drivers**: pick the
    newest entry marked **proprietary, tested**.

??? warning "If this doesn't work"
    - **The computer asks you to "Enroll MOK" or set a Secure Boot password during the
      install:** choose a password and write it down. After the restart a blue screen appears:
      choose **Enroll MOK**, then **Continue**, and type that password. Without this, Secure
      Boot stops the driver from loading.
    - **`ubuntu-drivers` is not found:** run `sudo apt install -y ubuntu-drivers-common`
      first.
    - **`nvidia-smi` still fails after the restart:** ask your IT support. Some computers
      need the driver installed a different way.

## 2. Install Git and the display libraries

In the terminal, bring the list of available software up to date:

```
sudo apt update
```

Install Git and the display libraries Detail's window needs:

```
sudo apt install -y git libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-render-util0 libxcb-shape0 libxcb-xkb1 libxcb-util1 libxkbcommon-x11-0
```

**Check:**

```
git --version
```

It prints a version number.

??? info "About this step: what each tool is"
    - **Git** downloads Detail and later fetches its updates.
    - **The `libxcb` and `libxkbcommon` libraries** let Detail's window open. Most desktop
      installs have them already, and `apt` skips any that are.

??? warning "If this doesn't work"
    - **`sudo` says your account "is not in the sudoers file":** your account has no
      administrator rights. See [If you can't use `sudo` on this
      computer](#you-will-need), near the top of this page.

## 3. Install uv

**uv** is the tool that installs Python and Detail. In the terminal:

```
wget -qO- https://astral.sh/uv/install.sh | sh
```

**Close the terminal and open it again**, so it finds uv. Then check:

```
uv --version
```

It prints a version number.

??? info "About this step"
    uv installs Python, Detail, and the libraries Detail uses, into a separate folder (its
    *environment*) so they cannot clash with the system's own software. uv itself goes into
    your home folder, in `~/.local/bin`.

??? warning "If this doesn't work"
    - **`wget` is not found:** run `curl -LsSf https://astral.sh/uv/install.sh | sh` instead.
    - **`uv` is not found after you open the terminal again:** your terminal runs a
      different shell, `sh`. Run `bash`, then run `uv --version` again. Run `bash` first in
      every new terminal you open for Detail.

## 4. Install Python 3.12

Detail needs Python version **3.12** exactly. Linux comes with its own Python, which may be a
different version. Leave it alone: the system's own tools use it. uv installs a separate
Python 3.12 next to it.

In the terminal:

```
uv python install 3.12
```

**Check:**

```
uv python find 3.12
```

It prints the path of a Python 3.12 program.

??? info "About this step: why 3.12, and having several versions"
    Detail is built and tested on Python 3.12. Some libraries it depends on, PyTorch and
    SAM 3 among them, are slow to support each new Python, so a newer version can fail
    partway through the install.

    The Python uv installs lives in uv's own folder, with a `python3.12` command of its
    own. It does not replace the system's `python3`. If `uv python find 3.12` finds a
    Python 3.12 that was already installed, that is fine too.

??? warning "If this doesn't work"
    - **You use Anaconda or Miniconda,** and the prompt starts with `(base)` or another name
      in brackets: run `conda deactivate` before step 6, so the environment is made from
      Python 3.12 rather than from conda's Python.

## 5. Download Detail

In the terminal, go to your home folder:

```
cd ~
```

Download Detail into a new folder there, named `detail`:

```
git clone https://github.com/detail-embedding/detail.git detail
```

Go into it:

```
cd detail
```

**Check:** the prompt now ends in `~/detail$`.

??? info "About this step"
    Your home folder is `/home/yourname`, so Detail ends up in `/home/yourname/detail`.

??? warning "If this doesn't work"
    - **"destination path 'detail' already exists":** Detail was downloaded before. Run
      `cd detail` and go on to step 6.

## 6. Create the environment and install Detail

In the same terminal window, still inside the `detail` folder (the prompt ends in
`~/detail$`), create the environment, using the Python 3.12 from step 4:

```
uv venv --seed --python 3.12
```

Switch it on:

```
source .venv/bin/activate
```

**Check:** the prompt now starts with `(detail)`.

Install Detail and everything it needs into the environment:

```
uv pip install -e ".[yolo,torch,gui,analysis,sam3]"
```

This downloads several gigabytes and can take ten minutes or more. Wait for the prompt.

**Check:**

```
detail --help
```

A list of Detail commands prints.

??? info "About this step"
    The environment is the `.venv` folder inside `detail`. Everything Detail installs goes
    there and nowhere else, so removing that folder removes it all.

    You switch the environment on (activate it) every time you open a new terminal to use
    Detail. While it is on, the prompt starts with `(detail)`.

    The words in brackets are optional parts of Detail to include: `yolo` and `sam3` for
    detection models, `torch` for the AI libraries, `gui` for the desktop app, and `analysis`
    for clustering.

??? warning "If this doesn't work"
    - **`source: not found`:** your terminal runs a different shell, `sh`. Run `bash`, then
      run the `source` command again. Run `bash` first in every new terminal you open for
      Detail.
    - **`detail` is not found:** the environment is not on. Run `source .venv/bin/activate`
      from inside the `detail` folder.
    - **The install stops with an error:** run the same install command again. A dropped
      download is the usual cause, and uv keeps the files it already downloaded.

## 7. Launch Detail

In the same terminal window, with the environment on (the prompt starts with
`(detail)`):

```
detail-gui
```

The Detail window opens on **Experiments**, which is empty for now:

![The Detail window on first launch: the mode buttons along the top and an empty Experiments list.](../assets/user-guides/install/first-launch.png)

Leave it open and go on to [Configure Detail](configure.md).

??? info "About this step"
    The terminal stays busy while Detail is open, and closing it closes Detail. Open a second
    terminal for any other commands.

??? warning "If this doesn't work"
    **No window opens, and the terminal prints `Could not load the Qt platform plugin
    "xcb"`.** Check whether the terminal has a screen to open a window on:

    ```
    echo $DISPLAY
    ```

    - **It prints an empty line:** there is no screen. This happens when you are connected
      to the computer from another one, over SSH. Open the terminal on the computer's own
      desktop.
    - **It prints something, such as `:0`:** the display libraries from step 2 are missing.
      Run step 2's `sudo apt install` command, or see [If you can't use `sudo` on this
      computer](#you-will-need).

## Launch it again later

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

## Update Detail

Close Detail first. Then, in a terminal, go to the Detail folder and switch on its
environment (the first two commands under [Launch it again later](#launch-it-again-later)).
Download the latest version:

```
git pull
```

If it printed a list of changed files, reinstall so any new libraries arrive:

```
uv pip install -e ".[yolo,torch,gui,analysis,sam3]"
```

Then launch Detail again.

## Next

[Configure Detail](configure.md).
