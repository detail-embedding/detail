---
hide:
  - navigation
  - toc
---

# Detail { .visually-hidden }

<div class="grid cards steps" markdown>

-   ![A rat outlined in blue, found from the word "rat".](assets/home/1-segment.png)

    [**1. Segment**](how-to/detect-and-track.md){ .card-link } the animal from a text prompt such as "rat" (SAM 3).

-   ![A rat's outline with its path across the floor drawn behind it.](assets/home/2-track.png)

    [**2. Track**](how-to/detect-and-track.md#track-the-animal){ .card-link } it across frames.

-   ![A rat with three keypoints, head, body and tail base, joined by lines.](assets/home/3-keypoints.png)

    [**3. Detect keypoints**](how-to/keypoints.md){ .card-link } from as little as one marked frame (DINOv3).

-   ![A cloud of gray points, one per frame, with groups of similar poses picked out in color.](assets/home/4-embed.png)

    [**4. Embed**](how-to/embedding.md){ .card-link } each frame's aligned pose image (DINOv3).

-   ![Three rows of rat poses, one row per behavior.](assets/home/5-analyze.png)

    [**5. Analyze**](how-to/index.md){ .card-link }: group behaviors without labels, or find one from examples.

</div>

<div class="home-intro" markdown>

Welcome! Detail is a species- and setting-agnostic tool for automated detection, tracking, and
behavior analysis.
{ .lead }

<div class="fit fit-line" markdown>

**Detail is the tool for you if you:**

- have videos of animals
- want to detect, track, or study animal behavior
- have an NVIDIA GPU

</div>

<div class="cta" markdown>

[Install Detail](user-guides/index.md){ .md-button .md-button--primary }
[See what it does →](how-to/index.md){ .md-button }

</div>

</div>

!!! info ""
    Detail supports Windows, macOS and Linux, but key detection functionality requires an
    NVIDIA GPU.

## Getting help

Detail is under active development. [Update Detail](user-guides/launch-and-update.md#update-detail)
for the latest features, and submit issues and feature requests on our
[issues page](https://github.com/detail-embedding/detail/issues).

## Support Detail

Loving Detail or using it in your work? Give us a ⭐ on
[GitHub](https://github.com/detail-embedding/detail) and
[cite us](https://github.com/detail-embedding/detail#citing-detail).

## News

- **Preprint is live:** [Detail: species-agnostic, generalizable animal behavior analysis using
  foundation model embeddings](https://doi.org/10.64898/2026.11.24.769032)
