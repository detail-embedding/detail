# Install

<a id="choose-your-install-page"></a>

<div class="grid cards choices" markdown>

-   **[Windows](install-windows.md)**

    ---

    Windows 10 or 11, with an NVIDIA GPU.

-   **[macOS](../getting-started.md)**

    ---

    A Mac with an M-series chip. (Runs everything except SAM 3.)

-   **[Linux](install-linux.md)**

    ---

    Ubuntu 22.04 or newer, with an NVIDIA GPU.

</div>

<div class="fit" markdown>

**For a complete install, you will need:**

- An NVIDIA GPU with 8 GB of memory or more
- 16 GB of RAM, and 25 GB of free disk space
- Permission to install software on your computer (administrator rights on Windows, `sudo` on
  Linux, an administrator account on a Mac), for a step or two: each install page says which
- A Hugging Face account (step 0 of your install page shows how to make one)
- Your favorite beverage and an hour to spare

</div>

!!! info ""
    You can use all Detail functionality on a Mac with Apple silicon except SAM 3 detection. You can import
    distilled YOLO models created in Detail on another machine and run them on a Mac.

## Does my computer have an NVIDIA GPU?

SAM 3, the detection model Detail uses for segmenting animals, needs a graphics card (GPU) made
by NVIDIA, because it is built on NVIDIA's CUDA software. Intel, AMD, and Apple's GPUs cannot
run it.

=== "Windows"

    Press ++ctrl+shift+esc++ to open Task Manager. Click **More details** if you see it, then
    the **Performance** tab. Each **GPU** entry on the left names its maker. You need one that
    says **NVIDIA**. Microsoft's guide: [How to check your
    GPU](https://www.microsoft.com/en-us/windows/learning-center/how-to-check-gpu).

    To see how much memory it has, click the NVIDIA GPU: **Dedicated GPU memory** is the number
    to compare with [the table below](#hardware-and-disk-space).

=== "Linux"

    Open a terminal and run:

    ```
    lspci | grep -i nvidia
    ```

    A line that names an NVIDIA device means you have one. Ubuntu's guide: [Install NVIDIA
    drivers](https://ubuntu.com/server/docs/how-to/graphics/install-nvidia-drivers/).

    To see how much memory it has, run `nvidia-smi` once the driver is installed: it is the
    second number under **Memory-Usage**. Compare it with [the table below](#hardware-and-disk-space).

## Hardware and disk space

Like all of us, Detail needs a little room. Here's what we recommend for Windows and Linux (a
Mac needs about 4 GB of disk space, plus the models: see [Installing on macOS](../getting-started.md)):

| | Minimum | Recommended |
|---|---|---|
| NVIDIA GPU | 8 GB of GPU memory, such as a GeForce RTX 2070 SUPER or RTX 3060 | 16 GB of GPU memory or more, such as a GeForce RTX 4080 or RTX 4090 |
| Memory (RAM) | 16 GB | 32 GB or more |
| Processor | 4 cores | 8 cores or more |
| Free disk space for the installation | 25 GB | 50 GB, on an SSD |
| Operating system | Windows 10 or 11 (64-bit), or Ubuntu 22.04 or newer | the same |

The installation takes about 12 GB once it is done. The rest of the free space in the table
is room for the installer's temporary downloads and for the files your runs make. Your
recordings need space of their own on top of this.

GPU memory matters most: a model that does not fit in it stops with an "out of memory" error,
or on Windows slows to a crawl. More GPU memory lets Detail process more frames at once, which
is faster. Settings such as the **Batch size** for training a model start at values that fit an
8 GB GPU; [Detect and track](../how-to/detect-and-track.md#batch-size-and-your-gpu) says how to
raise them on a larger one. RAM matters when you analyze many long recordings together.

| Part of the installation | Size |
|---|---|
| Detail itself | 0.3 GB |
| The Python environment, including PyTorch with GPU support | 7 GB |
| SAM 3, the detection model | 3.5 GB |
| DINOv3, the embedding model | 1.2 GB |
| Keypoint and tracking models | under 0.5 GB |
