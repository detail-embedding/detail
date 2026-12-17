# Installing on Linux

Let's get Detail installed on your Linux machine!
{ .lead }

Already installed? See [Launch and update](launch-and-update.md).

<div class="fit" markdown>

**You will need:**

- Ubuntu 22.04 or newer, with an NVIDIA GPU (to check, see
  [Does my computer have an NVIDIA GPU?](index.md#does-my-computer-have-an-nvidia-gpu)).
  Other Linux systems work too, with their own commands for steps 3 and 4.
- 25 GB free in your home folder
- Administrator rights (`sudo`) for steps 3 and 4
- A Hugging Face account (step 0 shows how to make one)
- Your favorite beverage and an hour to spare

</div>

!!! info ""
    You will need administrator rights (`sudo`) only for steps 3 and 4: the NVIDIA driver, and
    Git and the display libraries. Everything else installs into your own home folder.

    On a work or university computer without `sudo`, ask the computer's administrator to do
    steps 3 and 4, and do the rest of this page yourself. See
    [If you can't use `sudo` on this computer](#if-you-cant-use-sudo), just below.

<a id="if-you-cant-use-sudo"></a>

??? info "If you can't use `sudo` on this computer"
    On a shared or managed computer, your account may not be allowed to use `sudo`. To check,
    run this in a terminal:

    ```
    groups
    ```

    If the list it prints includes `sudo`, you can use it: follow this page as written. If
    not, the computer's administrator has to do steps 3 and 4 for you. Send them this:

    - Step 3, only if `nvidia-smi` does not print a table with your GPU's name: install the
      NVIDIA driver and restart the computer.
    - Step 4, both commands: `sudo apt update`, then the `sudo apt install` line.

    Some of it may be installed already. If `nvidia-smi` prints the table, skip step 3. If
    `git --version` prints a version number, you can do steps 5 to 8 now, without waiting for
    the administrator. Step 9 opens Detail's window, and that needs step 4's display
    libraries.

    To open the window before the administrator has done step 4, you can get one of the
    libraries, `libxcb-cursor0`, without `sudo`. That is enough when the others are already
    installed. To check, run this. Each library's line starts with `ii`:

    ```
    dpkg -l libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-render-util0 libxcb-shape0 libxcb-xkb1 libxcb-util1 libxkbcommon-x11-0
    ```

    Then get `libxcb-cursor0`:

    ```
    cd ~
    ```

    ```
    apt download libxcb-cursor0
    ```

    ```
    dpkg -x libxcb-cursor0_*.deb detail-libs
    ```

    The second command leaves a `libxcb-cursor0_….deb` file in your home folder. You can
    delete it once the third has run.

    Then, in step 9 and every time you launch Detail, type this in place of `detail-gui`:

    ```
    LD_LIBRARY_PATH=$HOME/detail-libs/usr/lib/x86_64-linux-gnu detail-gui
    ```

## Install at a glance

Just ten steps to get you started with Detail. Click a box to go to that step. The tags say
where the step happens.

<div class="guide-flow from-zero" markdown>

1. [Make a Hugging Face account](#0-make-a-hugging-face-account) <span class="where where-web">Hugging Face website</span>
1. [Request access to the models](#1-request-access-to-the-models) <span class="where where-web">Hugging Face website</span> <span class="note">Approval takes a while, so do it first.</span>
1. [Open a terminal](#2-open-a-terminal) <span class="where where-terminal">Terminal</span>
1. [Check the NVIDIA driver](#3-check-the-nvidia-driver) <span class="where where-terminal">Terminal</span> <span class="note">Install it only if the check fails. Needs sudo.</span>
1. [Install Git and the display libraries](#4-install-git-and-the-display-libraries) <span class="where where-terminal">Terminal</span> <span class="note">Needs sudo.</span>
1. [Install uv](#5-install-uv) <span class="where where-terminal">Terminal</span>
1. [Install Python 3.12](#6-install-python-312) <span class="where where-terminal">Terminal</span>
1. [Download Detail](#7-download-detail) <span class="where where-terminal">Terminal</span>
1. [Create the environment and install Detail](#8-create-the-environment-and-install-detail) <span class="where where-terminal">Terminal, same window</span>
1. [Launch Detail](#9-launch-detail) <span class="where where-terminal">Terminal, same window</span> <span class="where where-detail">Detail window</span> <span class="note">Then go on to Configure Detail: Hugging Face access and the models.</span>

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
    [step 2](#2-open-a-terminal).

## 2. Open a terminal

Every command on this page runs in a terminal. On Ubuntu, press ++ctrl+alt+t++, or open
**Terminal** from the applications menu. The prompt looks like `yourname@computer:~$`. On some
terminals it ends in `%` instead of `$`, which means the same. Keep it open while you work
through this page.

??? info "New to the terminal?"
    A terminal is a window where you type commands instead of clicking. The prompt, ending in
    `$`, means it is ready for a command.

    To run a command from this page:

    1. Click the copy button at the right edge of the command's gray box.
    2. Click inside the terminal and press ++ctrl+shift+v++ to paste. (++ctrl+v++ does not
       paste in a Linux terminal.)
    3. Press ++enter++.
    4. Wait for the prompt, ending in `$`, to come back before running the next command. Some
       commands take minutes and print a lot of text while they work. That is normal.

    The commands in steps 3 and 4 start with `sudo`, which runs them as administrator. The
    first `sudo` in a while asks for your password. Nothing appears while you type it, not
    even dots. Type it and press ++enter++. No other step uses `sudo`.

    Red text or a line containing `error` usually means the command failed. Stop there and
    check that step's **Not yet** box before going on.

    If you close the terminal partway through, open it again the same way. From step 8 on,
    go back into the Detail folder and switch its environment on first:

    ```
    cd ~/detail
    ```

    ```
    source .venv/bin/activate
    ```

!!! success "Done"
    A terminal is open, and its prompt looks like `yourname@computer:~$`. Go on to
    [step 3](#3-check-the-nvidia-driver).

## 3. Check the NVIDIA driver

The driver is the software that lets Linux use the GPU. In the terminal, run:

```
nvidia-smi
```

!!! success "Done"
    You see a table with your GPU's name, and its top line includes `CUDA Version` (or
    `CUDA UMD Version` on newer drivers): the driver works. Go on to
    [step 4](#4-install-git-and-the-display-libraries).

??? failure "Not yet: `nvidia-smi` is not found, or prints an error: install the driver"
    Ubuntu picks and installs the right driver for your GPU:

    ```
    sudo ubuntu-drivers install
    ```

    **Restart the computer**, open a terminal again, and check:

    ```
    nvidia-smi
    ```

    A table prints with your GPU's name. Go on to [step 4](#4-install-git-and-the-display-libraries).

    **Still not working?**

    - **The computer asks you to "Enroll MOK" or set a Secure Boot password during the
      install:** choose a password and write it down. After the restart a blue screen appears:
      choose **Enroll MOK**, then **Continue**, and type that password. Without this, Secure
      Boot stops the driver from loading.
    - **`ubuntu-drivers` is not found:** run this first, then the install command again:

        ```
        sudo apt install -y ubuntu-drivers-common
        ```

    - **`nvidia-smi` still fails after the restart:** ask your IT support. Some computers
      need the driver installed a different way.

??? info "About this step"
    Detail's AI models use NVIDIA's CUDA software, which comes with the driver. An old driver
    supports only old versions of CUDA, and so only old versions of PyTorch, the library the
    models run on.

    You can also install the driver from **Software & Updates ▸ Additional Drivers**: pick the
    newest entry marked **proprietary, tested**.

## 4. Install Git and the display libraries

In the terminal, bring the list of available software up to date:

```
sudo apt update
```

Install Git and the display libraries Detail's window needs:

```
sudo apt install -y git libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-render-util0 libxcb-shape0 libxcb-xkb1 libxcb-util1 libxkbcommon-x11-0
```

Check that Git is installed:

```
git --version
```

!!! success "Done"
    It prints a version number. Go on to [step 5](#5-install-uv).

??? failure "Not yet: `sudo` says your account “is not in the sudoers file”"
    Your account has no administrator rights. See
    [If you can't use `sudo` on this computer](#if-you-cant-use-sudo), near the top of this
    page.

??? info "About this step: what each tool is"
    - **Git** downloads Detail and later fetches its updates.
    - **The `libxcb` and `libxkbcommon` libraries** let Detail's window open. Most desktop
      installs have them already, and `apt` skips any that are.

## 5. Install uv

**uv** is the tool that installs Python and Detail. First see whether your computer has it
already. In the terminal, run:

```
uv --version
```

!!! success "Done"
    It prints a version number. Go on to [step 6](#6-install-python-312).

??? failure "Not yet: `uv` is not found: install it"
    Install uv with its own installer. It needs no administrator rights:

    ```
    wget -qO- https://astral.sh/uv/install.sh | sh
    ```

    **Close the terminal and open it again**, so it finds uv. Then check again. It prints a
    version number:

    ```
    uv --version
    ```

    **Still not working?**

    - **`wget` is not found:** run this instead, then close and reopen the terminal:

        ```
        curl -LsSf https://astral.sh/uv/install.sh | sh
        ```

    - **`uv` is not found after you open the terminal again:** your terminal runs a
      different shell, `sh`. Run this, then run `uv --version` again:

        ```
        bash
        ```

        Run `bash` first in every new terminal you open for Detail.

??? info "About this step"
    uv installs Python, Detail, and the libraries Detail uses, into a separate folder (its
    *environment*) so they cannot clash with the system's own software. uv itself goes into
    your home folder, in `~/.local/bin`.

## 6. Install Python 3.12

Detail needs Python version **3.12** exactly. Linux comes with its own Python, which may be a
different version. Leave it alone: the system's own tools use it. uv installs a separate
Python 3.12 next to it.

In the terminal:

```
uv python install 3.12
```

Check:

```
uv python find 3.12
```

!!! success "Done"
    It prints the path of a Python 3.12 program. Go on to [step 7](#7-download-detail).

??? failure "Not yet: the prompt starts with `(base)` or another name in brackets"
    You use Anaconda or Miniconda. Run this before step 8, so the environment is made from
    Python 3.12 rather than from conda's Python:

    ```
    conda deactivate
    ```

??? info "About this step: why 3.12, and having several versions"
    Detail is built and tested on Python 3.12. Some libraries it depends on, PyTorch and
    SAM 3 among them, are slow to support each new Python, so a newer version can fail
    partway through the install.

    The Python uv installs lives in uv's own folder, with a `python3.12` command of its
    own. It does not replace the system's `python3`. If `uv python find 3.12` finds a
    Python 3.12 that was already installed, that is fine too.

## 7. Download Detail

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

!!! success "Done"
    The prompt now ends in `~/detail$` (or `~/detail %`). Go on to
    [step 8](#8-create-the-environment-and-install-detail).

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

        Then go on to [step 8](#8-create-the-environment-and-install-detail). There, if uv asks whether to replace
        the environment that is already in the folder, type `y` and press ++enter++.

    - **It prints anything else, or an error:** the folder holds something other than
      Detail. Rename it, then run the `git clone` command again:

        ```
        mv detail detail-old
        ```

??? info "About this step"
    Your home folder is `/home/yourname`, so Detail ends up in `/home/yourname/detail`.
    Detail is public, so the download needs no account and no sign-in.

## 8. Create the environment and install Detail

In the same terminal window, still inside the `detail` folder (the prompt ends in
`~/detail$` or `~/detail %`), create the environment, using the Python 3.12 from step 6:

```
uv venv --seed --python 3.12
```

Switch it on:

```
source .venv/bin/activate
```

The prompt now starts with `(detail)`. If your terminal uses a custom
prompt, it may not change: the `detail --help` check below is what counts.

Install Detail and everything it needs into the environment:

```
uv pip install -e ".[yolo,torch,gui,analysis,sam3]"
```

This downloads several gigabytes and can take ten minutes or more. Wait for the prompt.

Check that it installed:

```
detail --help
```

!!! success "Done"
    A list of Detail commands prints. Go on to [step 9](#9-launch-detail).

??? failure "Not yet: it says “not found” or prints an error"
    - **`source: not found`:** your terminal runs a different shell, `sh`. Run this, then
      run the `source` command again:

        ```
        bash
        ```

        Run `bash` first in every new terminal you open for Detail.

    - **`detail` is not found:** the environment is not on. From inside the `detail` folder,
      run:

        ```
        source .venv/bin/activate
        ```

    - **The install stops with an error:** run the same install command again. A dropped
      download is the usual cause, and uv keeps the files it already downloaded.

??? info "About this step"
    The environment is the `.venv` folder inside `detail`. Everything Detail installs goes
    there and nowhere else, so removing that folder removes it all.

    You switch the environment on (activate it) every time you open a new terminal to use
    Detail. While it is on, the prompt starts with `(detail)`.

    The words in brackets are optional parts of Detail to include: `yolo` and `sam3` for
    detection models, `torch` for the AI libraries, `gui` for the desktop app, and `analysis`
    for clustering.

## 9. Launch Detail

In the same terminal window, with the environment on (the prompt starts with `(detail)`),
launch Detail:

```
detail-gui
```

The Detail window opens on **Experiments**, which is empty for now:

![The Detail window on first launch: the mode buttons along the top and an empty Experiments list.](../assets/user-guides/install/first-launch.png)

!!! success "Done"
    The Detail window is open. Leave it open and go on to [Configure Detail](configure.md).

??? failure "Not yet: no window opens, and the terminal prints `Could not load the Qt platform plugin "xcb"`"
    Check whether the terminal has a screen to open a window on:

    ```
    echo $DISPLAY
    ```

    - **It prints an empty line:** there is no screen. This happens when you are connected
      to the computer from another one, over SSH. Open the terminal on the computer's own
      desktop, or in a remote desktop session on it. Detail's window needs a desktop, so a
      computer with none cannot show it.
    - **It prints something, such as `:0`:** the display libraries from step 4 are missing.
      Run step 4's `sudo apt install` command, or see
      [If you can't use `sudo` on this computer](#if-you-cant-use-sudo).

??? info "About this step"
    The terminal stays busy while Detail is open, and closing it closes Detail. Open a second
    terminal for any other commands.

## Next

[Configure Detail](configure.md).

Later, to launch Detail again or update it, see [Launch and update](launch-and-update.md).
