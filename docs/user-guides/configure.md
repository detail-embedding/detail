# Configure Detail

Let's finish setting up Detail!
{ .lead }

To complete setup, we need to check off every item in Detail's **Configuration** tab:

- Updating PyTorch to use the GPU (**GPU / CUDA**)
- Hugging Face access
- Installing SAM 3 (**SAM 3 backend package**)
- Downloading model weights (**SAM 3 weights**)

<div class="fit" markdown>

**You will need:**

- Detail installed and open (see [Install](index.md))

</div>

!!! info ""
    On a Mac, you will skip steps 1 and 5, and request and download only DINOv3, because a Mac
    has no NVIDIA GPU and cannot run SAM 3. **Setup complete** appears only once you add a
    detection model that runs without one: see **What runs on a Mac** on
    [Installing on macOS](../getting-started.md#what-runs-on-a-mac).

## Setup at a glance

Just seven steps to get Detail ready for your first experiment. Click a box to go to that step.
The tags say where the step happens.

<div class="guide-flow" markdown>

1. [Set up PyTorch for your GPU](#1-set-up-pytorch-for-your-gpu) <span class="where where-detail">Detail window</span> <span class="where where-terminal">Terminal or PowerShell</span> <span class="note">Often already done.</span>
1. [Make a Hugging Face account](#2-make-a-hugging-face-account) <span class="where where-web">Hugging Face website</span>
1. [Request access to the models](#3-request-access-to-the-models) <span class="where where-web">Hugging Face website</span>
1. [Get a token and give it to Detail](#4-get-a-token-and-give-it-to-detail) <span class="where where-web">Hugging Face website</span> <span class="where where-detail">Detail window</span>
1. [Install the SAM 3 backend](#5-install-the-sam-3-backend) <span class="where where-detail">Detail window</span> <span class="where where-terminal">Terminal or PowerShell</span>
1. [Download the models](#6-download-the-models) <span class="where where-detail">Detail window</span>
1. [Check that setup is done](#7-check-that-setup-is-done) <span class="where where-detail">Detail window</span> <span class="note">Then create your first experiment!</span>

</div>

## 0. Open the Configuration checklist

Click **Configuration** in the row of buttons along the top of the Detail window:

![The Configuration screen's Get started checklist before PyTorch can use the GPU. The first row reads GPU / CUDA (no NVIDIA GPU detected), and the Configuration button and that row's Open button are highlighted.](../assets/user-guides/configure/checklist-fresh.png)

Clicking **Open** takes you to the screen for completing the task.

Your list may look different: rows already done show ✓, and some rows appear only when no
NVIDIA GPU is detected.

??? info "About this step: when PyTorch can't use the GPU"
    PyTorch is the library Detail's AI models run on. It comes in versions with and without
    GPU support. An install made without the install page's `--torch-backend=auto` (on
    Windows), or on a driver too old for any GPU build, gets the version without it. Step 1
    swaps in the version that can use your GPU.

    The row cannot tell a PyTorch that can't use the GPU from a computer with no NVIDIA GPU:
    it says **no NVIDIA GPU detected** for both. The **GPU / CUDA** screen in step 1 tells
    them apart. If it says no NVIDIA driver was found, check that the NVIDIA driver step on
    your install page worked (`nvidia-smi` prints a table).

## 1. Set up PyTorch for your GPU

In the checklist, click **Open** on the **GPU / CUDA** row.

![The GPU / CUDA screen: NVIDIA GPU found, but PyTorch can't use it, the list of the computer's two GPUs with PyTorch cannot use CUDA under it, and a reinstall command with its Copy button highlighted.](../assets/user-guides/configure/gpu-cuda.png)

!!! success "Done"
    The top line says **CUDA working** and names your GPU, in green, and in **Configuration**
    the **GPU / CUDA** row shows ✓:

    ![The checklist after the GPU step: GPU / CUDA has a check mark, and the Hugging Face access row's Open button is highlighted.](../assets/user-guides/configure/checklist-gpu.png)

    Go on to [step 2](#2-make-a-hugging-face-account).

??? failure "Not yet: it says “NVIDIA GPU found, but PyTorch can't use it”: install the right PyTorch"
    The screen shows a command that installs the right PyTorch for your driver.

    1. Click **Copy** beside the command.
    2. **Close Detail.**
    3. Run the command, then launch Detail again:

        === "Windows"

            Open **PowerShell** and go to the Detail folder:

            ```
            cd $HOME\detail
            ```

            Paste the command and press ++enter++. It downloads a few gigabytes. Wait for
            the prompt. Then launch Detail, or use your desktop shortcut:

            ```
            .venv\Scripts\detail-gui.exe
            ```

        === "Linux"

            Go to the terminal window Detail was running in. Now that Detail is closed, its
            prompt is back, still starting with `(detail)`. Paste the command and press
            ++enter++. It downloads a few gigabytes. Wait for the prompt. Then launch Detail:

            ```
            detail-gui
            ```

            If you installed without `sudo`, type your longer launch command instead (see
            [If you can't use `sudo`](install-linux.md#if-you-cant-use-sudo)).

    4. Open **Configuration**. The **GPU / CUDA** row shows ✓. Go on to
       [step 2](#2-make-a-hugging-face-account).

    **Still not working?**

    - **The command fails with "Access is denied" or "being used by another process":**
      Detail, or another Python program, is still running. Close it and run the command again.
    - **On Windows, uv says "No virtual environment found":** the terminal is not in the
      Detail folder. Run this, then run the command again:

        ```
        cd $HOME\detail
        ```

    - **On Linux, the terminal says `uv` or the command is not recognized:** the environment
      is not on. Go to the Detail folder and switch it on (the first two commands under
      **Launch Detail** on [Launch and update](launch-and-update.md)), then run the command
      again.
    - **After the restart it still says PyTorch can't use the GPU, and names the driver:**
      the driver is too old for any PyTorch build. Update it (the **NVIDIA driver download**
      button), restart the computer, and open this screen again.

??? info "About this step"
    PyTorch is built separately for each version of NVIDIA's CUDA software, and your driver
    supports CUDA only up to a certain version. The screen reads that version from the driver
    and picks the newest PyTorch build that can run on it. You close Detail first because a
    running Detail keeps the old PyTorch loaded, and on Windows a file that is in use cannot
    be replaced.

## 2. Make a Hugging Face account

Did steps 0 and 1 of your install page? Go on to [step 4](#4-get-a-token-and-give-it-to-detail).

Hugging Face is a website that hosts model weights, among other things. We use Hugging Face to
download the SAM 3 and DINOv3 models that Detail needs for detection and embedding.

These models are "gated", meaning you need to request access before you can download them.

Once you are granted access (this usually takes less than 30 minutes), you can download the
models through Detail using your personal access key, called a token. Steps 2 to 4 set that up.

If you do not have one, create a free account at [Hugging Face sign-up](https://huggingface.co/join)
and confirm your email address.

!!! success "Done"
    You can sign in to Hugging Face, and your email address is confirmed. Go on to
    [step 3](#3-request-access-to-the-models).

## 3. Request access to the models

Request access once for each model.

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

!!! success "Done"
    Each model you asked for is listed under
    [Gated repositories](https://huggingface.co/settings/gated-repos) in your Hugging Face
    settings. You don't need to wait for approval: go on to
    [step 4](#4-get-a-token-and-give-it-to-detail).

## 4. Get a token and give it to Detail

### Create a token

1. Open your [Hugging Face token settings](https://huggingface.co/settings/tokens) and click
   **Create new token**.
2. Choose the **Fine-grained** token type, and give it a name such as `detail`.
3. Under **Repositories**, tick **Read access to contents of all public gated repos you can
   access**.
4. Click **Create token** at the bottom.
5. Copy the token. It starts with `hf_`. Hugging Face shows it only once, so keep the page
   open until you have pasted it into Detail.

### Give the token to Detail

In the checklist, click **Open** on the **Hugging Face access** row.

![The Hugging Face screen: links to create an account and a token, request-access buttons for DINOv3 and SAM 3, and the token field with Save token highlighted.](../assets/user-guides/configure/hugging-face.png)

Paste the token into the **Token** box and click **Save token**.

!!! success "Done"
    The top line turns green and says **Token saved**. Go on to
    [step 5](#5-install-the-sam-3-backend).

??? failure "Not yet: it says “Invalid token” or similar"
    The token was not copied whole. Create a new one and paste it again.

??? info "About this step"
    The token is like a password that only allows downloading. Detail keeps it on your
    computer, in your user settings folder, and never puts it inside an experiment. The
    **Create account**, **Create token** and **Request access** buttons on this screen open
    the same web pages as the links in steps 2 to 4.

## 5. Install the SAM 3 backend

SAM 3 is the model Detail uses to find animals in video.

In the checklist, click **Open** on the **SAM 3 backend package** row.

![The SAM 3 backend screen: a block of install commands for this machine with its Copy button highlighted, and a second block for macOS and Linux.](../assets/user-guides/configure/sam3-backend.png)

The first block, marked **(this machine)**, is the list of commands for your computer, with
your own folders already filled in. The block under it is for the other kind of computer:
ignore it. Lines starting with `#` describe the command below them.

1. Click **Copy** under the first block.
2. Open a new terminal window, leaving Detail open in the first: **PowerShell** on Windows,
   **Terminal** on Linux. Paste the commands there. On Windows, the **Open PowerShell** button
   beside **Copy** opens one for you. The commands start by going to the Detail folder (and, on
   Linux, switching on its environment), so the new window needs nothing else first. They run
   one after another. Wait for the prompt.
3. Back in Detail, click **Check readiness**.

On Linux, the terminal may print `command not found: #` or `unknown file attribute`. That is
harmless: some terminals read the `#` lines as commands, and the real commands still run.

!!! success "Done"
    The top line turns green and says **SAM 3 backend package is importable**. The last
    command, `model check sam3`, may report that the weights are not installed yet: step 6
    installs them. Go on to [step 6](#6-download-the-models).

??? failure "Not yet: it still says the package is not importable"
    - **On Linux, the commands start with `pip` instead of `uv pip`:** your block shows
      whichever installer your environment has, and either works.
    - **A command fails on Windows with "Access is denied", or "The process cannot access
      the file because it is being used by another process":** close Detail, run the
      commands again, then launch Detail and click **Check readiness**.
    - **It says the package is installed but fails to import, and mentions `torch.jit`:**
      your PyTorch is a version SAM 3 can't run on (2.16 or later). The message ends with a
      command that reinstalls a PyTorch SAM 3 can run. Close Detail, run that command in the
      Detail folder, then launch Detail and click **Check readiness**.
    - **The commands finished without errors:** close Detail and launch it again.

??? info "About this step: what the commands do"
    The commands go to the Detail folder, download SAM 3's source code from GitHub into a
    `sam3` folder beside `detail`, and install it into Detail's environment. The other lines
    add a few libraries SAM 3 needs, and, on Windows, `triton`, a GPU library SAM 3 uses.
    On Windows the commands name the environment instead of switching it on: `uv` installs
    into the `.venv` folder of the Detail folder, and the last line runs
    `.venv\Scripts\detail.exe`. They add SAM 3's libraries without reinstalling Detail
    itself, so Detail can stay open while they run.

    This step installs SAM 3's *software*. Its *weights*, the trained model itself, are a
    separate download (step 6).

## 6. Download the models

!!! warning "Wait for the approval emails first"
    A model downloads only after Hugging Face has approved your request for it (step 3).
    Wait until you have the approval email for each model before you start. Until then, its
    download fails.

Click **Model manager** in the row of buttons along the top. The **Hugging Face** table lists
the models Detail can download. The line above it names the ones to install first, which are
also the top rows. The other rows are optional: other sizes and other embedding models.

![The Model manager: the line naming the models to install first, the Hugging Face table with the sam3 row selected, and the Install button highlighted.](../assets/user-guides/configure/model-manager.png)

Install SAM 3:

1. Click the **sam3** row.
2. Click **Check access**. It confirms your token and your approved request, and says
   **Ready to use.**
3. Click **Install**. A progress line under the table shows the file and how much has
   downloaded, about 3.4 GB in all.

Then install DINOv3, the model Detail uses to describe what the animal looks like:

1. Click the **dinov3_vit** row whose size is **vit_large**.
2. Click **Install**. It is about 1.2 GB.

!!! success "Done"
    Both rows show **installed** in the **Status** column (on a Mac, only the **dinov3_vit**
    row).
    Go on to [step 7](#7-check-that-setup-is-done).

??? failure "Not yet: “Check access” says no access, or the install fails with a 403 or “access” error"
    Either the token lacks the gated-repos permission (item 3 of
    [step 4](#4-get-a-token-and-give-it-to-detail)), or your access request for that model has not been
    approved yet. Check your requests under
    [Gated repositories](https://huggingface.co/settings/gated-repos) in your Hugging Face
    settings.

    **Still not working?**

    - **The download stops partway:** click **Install** again. It continues from where it
      stopped.
    - **On Windows, the install stops with "Windows refused to create a link in the model
      folder", or with `[WinError 1314] A required privilege is not held by the client`:**
      click **Install** again. If it stops the same way, turn on Developer Mode: open
      Settings, then **System** (on Windows 10, **Update & Security**), then **For
      developers**, and switch **Developer Mode** on. Then click **Install** again.
      Developer Mode needs administrator rights: if you do not have them, ask your IT
      department to turn it on for your computer.

??? info "About this step"
    These downloads are the trained models themselves, which is why they are large. They are
    stored once per computer and shared by every experiment. DINOv3 comes in several sizes,
    each a separate download. `vit_large` is the one Detail uses unless you choose another.

## 7. Check that setup is done

Click **Configuration** again.

!!! success "Done"
    The first four rows show ✓ (on a Mac, **Hugging Face access** and **Install a runnable
    detection model**), and the last line says **Setup complete**:

    ![The checklist with GPU / CUDA, Hugging Face access, SAM 3 backend package and SAM 3 weights all checked, and Setup complete. You're ready to run.](../assets/user-guides/configure/checklist-done.png)

    Go on to [Using Detail](../how-to/index.md).

??? info "Run the same checks in a terminal"
    The same checks run in a terminal, which is useful when asking for help.

    === "Windows"

        Open **PowerShell** and run:

        ```
        cd $HOME\detail; .venv\Scripts\detail.exe doctor
        ```

    === "macOS"

        Open **Terminal** and run these three commands:

        ```
        cd ~/detail
        ```

        ```
        source .venv/bin/activate
        ```

        ```
        detail doctor
        ```

        On a Mac, the CUDA and SAM 3 lines never pass: SAM 3 needs an NVIDIA GPU.

    === "Linux"

        Open a terminal and run these three commands:

        ```
        cd ~/detail
        ```

        ```
        source .venv/bin/activate
        ```

        ```
        detail doctor
        ```

### The rest of the checklist

The other rows are set up later, once you have an experiment:

| Row | Where |
|-----|-------|
| See it segment a clip | Optional: **Quick tools** tries SAM 3 on one video, without an experiment. Without an NVIDIA GPU it runs a detection model you have installed instead. Ticked once a run finishes. |
| Recommended: distill a fast model | [Detect and track](../how-to/detect-and-track.md). Ticked once you have a distilled model. |
| New here? | **Set up your first experiment ↗** opens Detail's documentation. |

Under the checklist, **Preview cache** shows where Detail keeps the small copies of your videos
that its clip previews play from, and how much space they take. **Clear** deletes them. That
loses nothing: they are made again when they are next needed.

