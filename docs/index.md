---
hide:
  - navigation
  - toc
---

# Detail { .visually-hidden }

<div class="grid cards steps" markdown>

-   ![A rat outlined in blue, found from the word "rat".](assets/home/1-segment.png)

    **1. Segment** the animal from a text prompt such as "rat" (SAM 3).

-   ![A rat's outline with its path across the floor drawn behind it.](assets/home/2-track.png)

    **2. Track** it across frames.

-   ![A rat with three keypoints, head, body and tail base, joined by lines.](assets/home/3-keypoints.png)

    **3. Detect keypoints** from as little as one marked frame (DINOv3).

-   ![A cloud of grey points, one per frame, with groups of similar poses picked out in colour.](assets/home/4-embed.png)

    **4. Embed** each frame's aligned pose image (DINOv3).

-   ![Three rows of rat poses, one row per behavior.](assets/home/5-analyze.png)

    **5. Analyze**: group behaviors without labels, or find one from examples.

</div>

Welcome! Detail is a species- and setting-agnostic tool for automated detection, tracking, and
behavior analysis.
{ .lead }

<div class="fit" markdown>

**Detail is the tool for you if you:**

- have videos of animals
- want to detect, track, or study animal behavior
- have an NVIDIA GPU

</div>

[Install Detail](user-guides/index.md#choose-your-install-page){ .md-button }

!!! info ""
    Detail supports Windows, macOS and Linux, but key detection functionality requires an
    NVIDIA GPU.

## Getting help

Having issues installing or using Detail, or have a feature request? Submit a
[GitHub issue](https://github.com/detail-embedding/detail/issues).

## Support Detail

Loving Detail or using it in your work? Give us a ⭐ on
[GitHub](https://github.com/detail-embedding/detail) and
[cite us](https://github.com/detail-embedding/detail#citing-detail).

## News

- **Preprint is live:** [Detail: species-agnostic, generalizable animal behavior analysis using
  foundation model embeddings](https://doi.org/10.64898/2026.11.24.769032)

!!! note "Under active development"
