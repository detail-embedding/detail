---
hide:
  - navigation
---

# Detail

Detail finds and follows an animal in video from a text prompt such as "rat", then sorts its
behavior into clusters or finds a behavior from a few examples, with no hand-labelled training
data.

**Detail fits if** you film animals of any species, from above or from the side, and have a
Windows or Linux computer with an NVIDIA GPU. A Mac with Apple silicon runs everything except
SAM 3, the model that first finds the animal: train the fast detector on an NVIDIA computer,
then bring it to the Mac with **Export** and **Restore from zip**.

[Install](user-guides/index.md#choose-your-install-page){ .md-button .md-button--primary }
[Guide](user-guides/index.md#the-path-at-a-glance){ .md-button }
[How to](how-to/index.md){ .md-button }
[Cite Detail](https://github.com/detail-embedding/detail#citing-detail){ .md-button }
[Report a problem](https://github.com/detail-embedding/detail/issues){ .md-button }

![SAM 3 segments a crab, a rat and a fish from a text prompt; keypoints marked on one frame are placed on others by patch matching; each frame becomes an egocentric pose image and a pose embedding, where rearing, spinning and hunching fall in separate regions.](assets/readme/method.png)

!!! note "Under active development"
    Please report bugs and issues on the
    [issues page](https://github.com/detail-embedding/detail/issues).

## What you can do in the app

From installing the models to finding behaviors, every step is in the desktop app. No
programming is needed after the install.

![The Detail desktop app in twelve steps: set up, create an experiment, distill a mask model and a keypoint model, embed each frame, then find behaviors by clustering or from examples.](assets/readme/gui.png)

## How it works

1. **Segment** the animal from a text prompt such as "rat" (SAM 3).
2. **Track** it across frames.
3. **Detect keypoints** by patch matching from as little as one marked frame (DINOv3).
4. **Embed** each frame's aligned pose image (DINOv3).
5. **Analyze**: group behaviors without labels, or find one from examples, then compare
   groups and export.

![The Detail pipeline: masks, keypoints, tracking, embedding, then behavior clustering and behavior query.](assets/readme/pipeline.png)

[Concepts](concepts.md) explains each step and the words Detail uses for them.

## More

- **Manual: [GUI](gui.md) · [CLI](cli.md) · [Tools](tools.md)**: what every screen and command does.
- **[Reference](reference/api.md)**: the Python API, CLI commands and every parameter.
- **[Known issues](known-issues.md)**: current limits, and the workaround for each.
