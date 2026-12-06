# Installing on macOS

Let's get Detail installed on your Mac!
{ .lead }

Already installed? See [Launch and update](user-guides/launch-and-update.md).

<div class="fit" markdown>

**You will need:**

- A Mac with Apple silicon (M1 or newer). Detail is tested on macOS 26; Intel Macs are not
  tested.
- About 4 GB free in your home folder, plus room for the model weights you download
- Administrator rights, if your Mac does not have Apple's command line developer tools yet
- A Hugging Face account (step 0 shows how to make one)
- Your favorite beverage and an hour to spare

</div>

!!! info ""
    You will need administrator rights only if your Mac does not have Apple's command line
    developer tools yet (step 3). Everything else installs into your own home folder.

    On a work or university Mac without administrator rights, ask your IT department to
    "install Apple's command line developer tools", and do the rest of this page yourself.

<a id="what-runs-on-a-mac"></a>

??? info "What runs on a Mac"
    On a Mac with Apple silicon, every model in Detail runs on the Mac's own GPU except SAM 3,
    which needs an NVIDIA GPU. That includes DINOv3 embedding, keypoints, and a detector
    trained or imported from YOLO.

    SAM 3 is the model that [Detect and track](how-to/detect-and-track.md) uses to
    teach a detector what your animal looks like, so a Mac cannot do that step. To use Detail
    on a Mac, distill the detector on a computer with an NVIDIA GPU,
    [promote it to global](how-to/detect-and-track.md#use-a-detector-in-other-experiments),
    save it there with `detail model export`, and add it to the Mac with `detail model restore`.

## Install at a glance

Just eight steps to get you started with Detail. Click a box to go to that step. The tags say
where the step happens.

<div class="guide-flow from-zero" markdown>

1. [Make a Hugging Face account](#0-make-a-hugging-face-account) <span class="where where-web">Hugging Face website</span>
1. [Request access to the models](#1-request-access-to-the-models) <span class="where where-web">Hugging Face website</span> <span class="note">Approval takes a while, so do it first.</span>
1. [Open Terminal](#2-open-terminal) <span class="where where-terminal">Terminal</span>
1. [Check for Git](#3-check-for-git) <span class="where where-terminal">Terminal</span> <span class="note">Install Apple's developer tools only if the check fails.</span>
1. [Install uv](#4-install-uv) <span class="where where-terminal">Terminal</span>
1. [Download Detail](#5-download-detail) <span class="where where-terminal">Terminal</span>
1. [Create the environment and install Detail](#6-create-the-environment-and-install-detail) <span class="where where-terminal">Terminal, same window</span>
1. [Launch Detail](#7-launch-detail) <span class="where where-terminal">Terminal, same window</span> <span class="where where-detail">Detail window</span> <span class="note">Then go on to Configure Detail: Hugging Face access and the models.</span>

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

The model a Mac uses, DINOv3, is "gated", meaning you need to request access before you
can download it. Approval usually takes less than 30 minutes, so request it now,
while Detail installs.

1. Open the model's page on Hugging Face:
    - [DINOv3](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m). This one
      request covers every size of DINOv3.
2. On the page's **Model card** tab, find the box at the top titled **You need to agree to
   share your Hugging Face information to access this model**.
3. If the box shows **Log in** and **Sign Up** buttons, you are not signed in. Click **Log
   in**, sign in, and you come back to the same page.
4. Signed in, the box holds the model's terms and a short form. Fill in every field and
   submit the form.

Your request goes to the model's makers, Meta. Hugging Face emails you when it is approved.
You download the models later, in [Configure Detail](user-guides/configure.md).

!!! success "Done"
    Each model you asked for is listed under
    [Gated repositories](https://huggingface.co/settings/gated-repos) in your Hugging Face
    settings. You don't need to wait for approval: go on to
    [step 2](#2-open-terminal).

## 2. Open Terminal

Every command on this page runs in **Terminal**. Press ++cmd+space++, type `Terminal`, and
press ++enter++. The prompt looks like `yourname@Mac ~ %`. Keep it open while you work through
this page.

??? info "New to the terminal?"
    A terminal is a window where you type commands instead of clicking. The prompt, ending in
    `%`, means it is ready for a command.

    To run a command from this page:

    1. Click the copy button at the right edge of the command's gray box.
    2. Click inside the Terminal window and press ++cmd+v++ to paste.
    3. Press ++enter++.
    4. Wait for the prompt, ending in `%`, to come back before running the next command. Some
       commands take minutes and print a lot of text while they work. That is normal.

    Red text or a line containing `error` usually means the command failed. Stop there and
    check that step's **Not yet** box before going on.

    If you close Terminal partway through, open it again the same way. From step 6 on, go
    back into the Detail folder and switch its environment on first:

    ```
    cd ~/detail
    ```

    ```
    source .venv/bin/activate
    ```

!!! success "Done"
    **Terminal** is open, and its prompt looks like `yourname@Mac ~ %`. Go on to
    [step 3](#3-check-for-git).

## 3. Check for Git

**Git** downloads Detail and later fetches its updates. It comes with Apple's command line
developer tools. In **Terminal**, run:

```
git --version
```

!!! success "Done"
    It prints a version number. Go on to [step 4](#4-install-uv).

??? failure "Not yet: a window asks to install the command line developer tools: install them"
    This needs administrator rights.

    1. Click **Install** and wait for it to finish. It asks for an administrator's name and
       password.
    2. Run it again:

        ```
        git --version
        ```

    It prints a version number. Go on to [step 4](#4-install-uv).

    **Still not working?**

    - **`xcrun: error: invalid active developer path`:** the command line developer tools are
      missing, often after a macOS update. Run this, click **Install**, then check again:

        ```
        xcode-select --install
        ```

## 4. Install uv

**uv** is the tool that installs Python and Detail. First see whether your Mac has it already.
In **Terminal**, run:

```
uv --version
```

!!! success "Done"
    It prints a version number. Go on to [step 5](#5-download-detail).

??? failure "Not yet: `zsh: command not found: uv`: install it"
    Install uv with its own installer. It needs no administrator rights:

    ```
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```

    **Close the Terminal window and open a new one**, so it finds uv. Then check again. It
    prints a version number:

    ```
    uv --version
    ```

    **Still not working?**

    - **`zsh: command not found: uv` after you open a new window:** run this, or close every
      Terminal window and open a new one:

        ```
        source $HOME/.local/bin/env
        ```

??? info "About this step"
    uv installs Python, Detail, and the libraries Detail uses, into a separate folder (its
    *environment*) so they cannot clash with other Python software on your Mac. uv itself
    goes into your home folder, in `~/.local/bin`.

    If you use Homebrew, `brew install uv` installs uv too. Installing Homebrew itself needs
    administrator rights, which is why this page uses uv's own installer. Install uv one way
    only: a second copy only makes the installer warn that its commands are shadowed.

## 5. Download Detail

In **Terminal**, go to your home folder:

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
    The prompt now ends in `detail %`. Go on to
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
        mv detail detail-old
        ```

??? info "About this step"
    Your home folder is `/Users/yourname`, so Detail ends up in `/Users/yourname/detail`.
    Detail is public, so the download needs no account and no sign-in.

## 6. Create the environment and install Detail

In the same **Terminal** window, still inside the `detail` folder (the prompt ends in
`detail %`), create the environment. uv downloads Python 3.12 into your home folder if your Mac
does not have it:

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

This downloads about 2 GB and can take several minutes. Wait for the prompt.

Check that it installed:

```
detail --help
```

!!! success "Done"
    A list of Detail commands prints. Go on to [step 7](#7-launch-detail).

??? failure "Not yet: it says “not found” or prints an error"
    - **`detail` is not found, or the prompt does not start with `(detail)`:** the
      environment is not on. Go into the `detail` folder, switch it on, then run the install
      command again:

        ```
        cd ~/detail
        ```

        ```
        source .venv/bin/activate
        ```

    - **The install stops with an error:** run the same install command again. A dropped
      download is the usual cause, and uv keeps the files it already downloaded.
    - **You use Anaconda or Miniconda,** and the prompt starts with `(base)` or another name
      in brackets: run this, then run this step's commands again:

        ```
        conda deactivate
        ```

??? info "Lines starting with `objc[`?"
    On a Mac, each Detail command can first print two lines like
    `objc[1234]: Class AVFFrameReceiver is implemented in both ...`. Two of Detail's video
    libraries each include a copy of the same camera-input code. Detail reads video files, not
    cameras, so you can ignore these lines.

??? info "About this step"
    The environment is the `.venv` folder inside `detail`. Everything Detail installs goes
    there and nowhere else, so removing that folder removes it all.

    You switch the environment on (activate it) every time you open a new Terminal window to
    use Detail. While it is on, the prompt starts with `(detail)`.

    The words in brackets are optional parts of Detail to include: `yolo` and `sam3` for
    detection models, `torch` for the AI libraries, `gui` for the desktop app, and `analysis`
    for clustering. On a Mac `sam3` installs, but SAM 3 cannot run.

## 7. Launch Detail

In the same **Terminal** window, with the environment on (the prompt starts with `(detail)`),
launch Detail:

```
detail-gui
```

The Detail window opens on **Experiments**, which is empty for now:

![The Detail window on first launch: the mode buttons along the top and an empty Experiments list.](assets/user-guides/install/first-launch.png)

!!! success "Done"
    The Detail window is open. Leave it open and go on to
    [Configure Detail](user-guides/configure.md).

??? info "About this step"
    Terminal stays busy while Detail is open, and closing it closes Detail. Open a second
    Terminal window for any other commands.

## Next

[Configure Detail](user-guides/configure.md).

SAM 3 does not run on a Mac. Before [Detect and track](how-to/detect-and-track.md), open
[What runs on a Mac](#what-runs-on-a-mac), near the top of this page.

Later, to launch Detail again or update it, see [Launch and update](user-guides/launch-and-update.md).
