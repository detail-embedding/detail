# Install on macOS or from source

This page installs Detail on a Mac with Apple silicon. It is also the short install for a
developer at ease in a terminal, on any computer. On Windows or Linux, follow
[Install on Windows](user-guides/install-windows.md) or
[Install on Linux](user-guides/install-linux.md) instead: they cover every step, including the
NVIDIA driver.

A full setup runs through the sections below, in order:

1. [Install](#install) Detail and its Python dependencies into a virtual environment.
2. [Hugging Face access](#hugging-face-access): get a token for the gated DINOv3 and SAM 3
   weights.
3. [Run](#run) the desktop app or the command line.

On a computer with an NVIDIA GPU, two more sections come between Install and Hugging Face
access: [GPU and CUDA](#gpu-and-cuda) and [SAM3 backend](#sam3-backend). A Mac skips both.

Already installed? See [Launch it again later](#launch-it-again-later) and
[Update Detail](#update-detail).

## What runs on a Mac

On a Mac with Apple silicon, every model in Detail runs on the Mac's own GPU except SAM 3,
which needs an NVIDIA GPU. That includes DINOv3 embedding, keypoints, and a detector trained or
imported from YOLO.

SAM 3 is the model that [chapter 3](user-guides/single-animal/detect-and-track.md) of the user
guides uses to teach a detector what your animal looks like, so a Mac cannot do that step. To
follow the guides on a Mac, distill the detector on a computer with an NVIDIA GPU, save it there
with `detail model export`, and add it to the Mac with `detail model restore`.

## You will need

- A Mac with Apple silicon (M1 or newer). Tested on macOS 26 with an M-series chip; Intel Macs
  are not tested.
- About 4 GB of free disk space: 2 GB for Detail, and 2 GB for the copy of each download that
  uv keeps so a reinstall is quick. Add room for the model weights you download.
- A free [Hugging Face account](https://huggingface.co/join), for the DINOv3 weights.
- **Administrator rights, only for step 2, and only if your Mac does not have Apple's command
  line developer tools yet.** No other step needs them: uv, Python and Detail all install into
  your home folder.

## Install

1. Open Terminal: press ++cmd+space++, type `Terminal`, and press ++enter++.

2. Check that Git is installed:

    ```
    git --version
    ```

    A version number prints. If a window asks to install the command line developer tools
    instead, click **Install** and wait for it to finish. It asks for an administrator's name
    and password. Then run `git --version` again.

3. Install uv, the tool that installs Python and Detail:

    ```
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```

4. Close the Terminal window and open a new one, so it finds uv. Check:

    ```
    uv --version
    ```

    A version number prints.

5. Download Detail into a folder named `detail` in your home folder:

    ```
    git clone https://github.com/detail-embedding/detail.git ~/detail
    ```

6. Go into that folder:

    ```
    cd ~/detail
    ```

7. Create the environment. uv downloads Python 3.12 into your home folder if your Mac does not
   have it:

    ```
    uv venv --seed --python 3.12
    ```

8. Switch the environment on:

    ```
    source .venv/bin/activate
    ```

    The prompt now starts with `(detail)`.

9. Install Detail and everything it needs. It downloads about 2 GB and can take several
   minutes:

    ```
    uv pip install -e ".[yolo,torch,gui,analysis,sam3]"
    ```

10. Check that it worked:

    ```
    detail --help
    ```

    A list of Detail commands prints.

??? warning "If this doesn't work"
    - **`xcrun: error: invalid active developer path`** when you run `git`: the command line
      developer tools are missing, often after a macOS update. Run `xcode-select --install`,
      click **Install**, then go back to step 2. This needs administrator rights.
    - **`zsh: command not found: uv`** after step 4: run `source $HOME/.local/bin/env`, or close
      every Terminal window and open a new one.
    - **`destination path ... already exists`** in step 5: Detail was
      downloaded before. Go on to step 6.
    - **The prompt does not start with `(detail)`** after step 8: you are not in the `detail`
      folder. Run `cd ~/detail`, then step 8 again.

??? info "If you see lines starting with `objc[`"
    On a Mac, each Detail command can first print two lines like
    `objc[1234]: Class AVFFrameReceiver is implemented in both ...`. Two of Detail's video
    libraries each include a copy of the same camera-input code. Detail reads video files, not
    cameras, so you can ignore these lines.

??? info "If you use Homebrew"
    `brew install uv` installs uv too, in place of step 3. Installing Homebrew itself needs
    administrator rights, which is why the steps use uv's own installer. If `uv --version`
    already prints a version number before step 3, skip step 3: a second copy only makes the
    installer warn that its commands are shadowed.

The install extras:

| Extra | Provides |
|-------|----------|
| `yolo` | YOLO training + trained/imported-model inference (CPU/MPS/CUDA) |
| `torch` | DINOv3 embedding (gated) |
| `gui` | desktop app |
| `analysis` | scikit-learn, for behavior clustering and its scores; SciPy is installed by default |
| `sam3` | the packages SAM3 needs besides its own source ([below](#sam3-backend)); on a Mac it installs, but SAM 3 cannot run |
| `keypoints_export` | the DeepLabCut H5, SLEAP and NWB keypoint exports (h5py, pandas, PyTables, pynwb, ndx-pose); the CSV exports need nothing extra |
| `dev` | pytest + black (contributors) |

These docs are also served locally. Run `mkdocs serve` and open
`http://127.0.0.1:8000` for the rendered site. The doc toolchain installs with the
package (no extra needed).

The app's **Configuration** page is the same setup as a checklist: it reads the live state of
this computer, writes the install commands with your own paths filled in, and re-checks without
a restart ([GUI guide](gui.md#configuration)). Reinstalling PyTorch is the exception: restart
Detail afterwards, because a running app keeps the PyTorch it started with. `detail doctor` is
the same checks in the terminal.

## GPU and CUDA

On a computer with an NVIDIA GPU only. A Mac skips this section.

Update the [NVIDIA driver](https://www.nvidia.com/download/index.aspx) before you
install a CUDA build of torch. The driver caps which CUDA build can run, so an old
driver limits you to an old PyTorch.

Check whether torch already sees your GPU:

```
python -c "import torch; print(torch.cuda.is_available())"
```

If it prints `True`, nothing to do. If `False` and you have an NVIDIA GPU, find
the newest CUDA your driver supports. It is `CUDA Version` in the header of the
output below (`CUDA UMD Version` on newer drivers):

```
nvidia-smi
```

Install the newest PyTorch build at or below that version. A build's tag is the
version without the dot, but PyTorch publishes only some versions: CUDA 13.2
gives `cu132`, and CUDA 12.7 gives `cu126` because there is no `cu127`. The
**GPU / CUDA** page in the app works this out for you, or check the
[PyTorch selector](https://pytorch.org/get-started/locally/). Replace `cu126`
with your tag:

```
uv pip install --reinstall-package torch --reinstall-package torchvision torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

If Detail is open, restart it afterwards. A running app keeps the PyTorch it
started with.

## SAM3 backend

On a computer with an NVIDIA GPU only. A Mac skips this section.

The baseline install already includes SAM3's runtime dependencies (the `sam3`
extra). SAM3 itself isn't on PyPI, so install it from source.

!!! warning "SAM3 requires an NVIDIA GPU"
    SAM3 runs on CUDA only; there is no CPU or Apple-silicon path. On other
    hardware you can still run a trained or imported YOLO detector (the `yolo`
    extra) on CPU/MPS. Complete the
    [GPU and CUDA](#gpu-and-cuda) step before this one, so `timm` doesn't leave
    you on a torch build that mismatches your driver. If CUDA breaks, see
    [Troubleshooting: CUDA after SAM3](#troubleshooting-cuda-after-sam3).

Clone SAM3 as a sibling directory and install it from source:

```
git clone https://github.com/facebookresearch/sam3 ../sam3
uv pip install -e ../sam3 --no-deps
```

On Windows, also run `uv pip install triton-windows`, because Triton has no Windows wheel on
PyPI. The app's **SAM 3 backend** screen gives the full Windows sequence.

`--no-deps` keeps SAM3's `numpy<2` pin from downgrading numpy 2. SAM3's loader
imports the legacy `pkg_resources`, so cap setuptools:

```
uv pip install "setuptools<81"
```

Verify the backend:

```
python -c "import sam3.model_builder; print('sam3 OK')"
detail model check sam3
```

SAM3 weights are gated. Set up [Hugging Face access](#hugging-face-access).

## Hugging Face access

DINOv3 and SAM 3 use gated weights from Hugging Face. You need a free
[Hugging Face account](https://huggingface.co/join) and a token that can read
gated repos. If you have already signed in with Hugging Face's own command line tool
(`hf auth login`), Detail uses that token, and you can skip step 3.

1. Create a token in your
   [Hugging Face token settings](https://huggingface.co/settings/tokens):
   choose **Fine-grained**, then enable *"Read access to contents of all public
   gated repos you can access"* (without it the download returns HTTP 403).

2. Request access on each gated model's page. Open it while signed in and click
   **Agree and access repository** (or fill in the access-request form). Approval
   is usually instant. One request covers a whole family: every DINOv3 size sits
   behind the same agreement, so the link below is the only DINOv3 one you need.
   A Mac needs only DINOv3.

    - [DINOv3](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)
    - [SAM3](https://huggingface.co/facebook/sam3)

3. Make the token available to Detail. Replace `hf_...` with your token:

    ```
    detail hf-token hf_...
    ```

    Or set it for the current Terminal window only with `export DETAIL_HF_TOKEN=hf_...`, or
    put it in `~/.config/detail/credentials.yaml`.

4. Check access. The check reads the local copy first and only goes online when the model
   is not downloaded yet:

    ```
    detail model check dinov3_vit
    ```

    On a computer with an NVIDIA GPU, check SAM 3 too: `detail model check sam3`.

    Each check prints `reason=not_installed` until you download the model, then `reason=ok`.
    `no_token` / `no_access` / `bad_token` / `offline` indicate which step to revisit, and
    `missing_dependency` means a Python package the model needs is not installed (the
    `torch` extra, or the [SAM3 backend](#sam3-backend)); the message and action URL point
    to the exact fix. On a Mac, `sam3` always prints `missing_dependency`, because SAM 3
    cannot run there.

5. Download the DINOv3 weights:

    ```
    detail model install dinov3_vit
    ```

    The check in step 4 now prints `reason=ok`. The same checks are available from Python via
    `Experiment.check_model_access(<id>)`.

!!! note "Each model size is a separate download"
    Each DINOv3 size is its own set of weights. `detail model install dinov3_vit`
    fetches the default size (`vit_large`), which is what an embedding run uses
    when you don't pick a model, and what the keypoint method `dinov3_match` uses.
    For another size, name it: `detail model install dinov3_vit --variant
    vit_base`. In the GUI, the **Model manager** lists one row per size under
    **Hugging Face**; select the size you plan to run and click **Install**
    (one access request covers them all). A run checks the exact size it
    was configured with, so picking `vit_base` in a run while only
    `vit_large` is installed fails with "is not downloaded".

!!! note "Disk space for video previews"
    Each computer keeps small copies of your videos for clip montages to play from, in `~/.cache/detail/previews/`: tens of megabytes per hour of video, and roughly twice that on Windows and Linux, where the bundled video library cannot write H.264. They are built in the background after an import, are never part of an experiment, and can be cleared any time from Configuration or with `detail cache clear --previews`. Building them takes a while, once per computer, so clear them only when you need the space. Updating Detail keeps them; an update that needs to rebuild them says so first.
    To keep them elsewhere, set `DETAIL_PREVIEW_DIR` or add `preview_cache:` under
    `storage: default:` in `~/.config/detail/storage.yaml`.

## Run

Launch the desktop app:

```
detail-gui
```

The Detail window opens on a list of your experiments, stored under
`~/Documents/DetailExperiments` by default.

Or use the command line:

```
detail --help
```

## Launch it again later

1. Open Terminal.

2. Go to the Detail folder:

    ```
    cd ~/detail
    ```

3. Switch the environment on:

    ```
    source .venv/bin/activate
    ```

4. Launch Detail:

    ```
    detail-gui
    ```

If you downloaded Detail somewhere other than `~/detail`, use that folder in step 2.

## Update Detail

1. Open Terminal.

2. Go to the Detail folder:

    ```
    cd ~/detail
    ```

3. Switch the environment on:

    ```
    source .venv/bin/activate
    ```

4. Download the latest version:

    ```
    git pull
    ```

5. Install it, so any new dependencies arrive too:

    ```
    uv pip install -e ".[yolo,torch,gui,analysis,sam3]"
    ```

## Troubleshooting: CUDA after SAM3

SAM3 doesn't pin `torch` directly but pulls `timm`, which can drag in a newer
torch wheel than your NVIDIA driver supports. Symptom: a `UserWarning: CUDA
initialization: The NVIDIA driver on your system is too old`, and
`torch.cuda.is_available()` is `False`.

Diagnose:

```
nvidia-smi
python -c "import torch; print(torch.__version__, torch.version.cuda)"
```

If torch's `+cuXXX` build is newer than the `CUDA Version` (or `CUDA UMD Version`) in
`nvidia-smi`'s header, update the [NVIDIA driver](https://www.nvidia.com/download/index.aspx).
If you can't, reinstall torch for your driver's CUDA as in
[GPU and CUDA](#gpu-and-cuda), then restart Detail.

## Next

- **[Create an experiment and add recordings](user-guides/single-animal/create-an-experiment.md)**:
  chapter 1 of the [user guides](user-guides/index.md), the step-by-step path from videos to
  analyzed behavior. On a Mac, read [What runs on a Mac](#what-runs-on-a-mac) before chapter 3.
- **[Concepts](concepts.md)**: the pipeline and vocabulary.
- **[GUI guide](gui.md)** · **[CLI guide](cli.md)**: drive each surface.
