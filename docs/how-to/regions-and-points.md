# Mark regions and points

**Use this when** you want to measure where the animal goes, such as its time near a lever or
in a corner. Regions and points do not change what Detail detects.<br>
**Where:** a recording › **Edit scene geometry…** › **+ Regions of interest** or **+ Points of interest**

1. Open the recording: **Recordings** in the list on the left, then double-click its row.
2. Click **Edit scene geometry…**.
3. For a zone, click **+ Regions of interest**, then click its corners on the frame.
4. For one spot, such as a lever or a food port, click **+ Points of interest**, then the spot.
5. Type a name in **Name**. Results use it, so name it for what it is.
6. Click **Save**.

![The editor with a region named Right wall drawn as a green strip along the right side of the floor, and the active window controls below the name.](../assets/user-guides/single-animal/set-up/editor-region.png)

??? info "What the new controls do"
    Regions and points can count for only part of the video, such as the minutes a lever was
    out.

    1. **Active for whole video**: ticked, the region or point counts for the whole video.
       Untick it to choose a start and an end.
    2. **Set active start (this frame)**: the region or point starts counting at the frame
       shown.
    3. **Set active end (this frame)**: the region or point stops counting at the frame
       shown.

**Check:** the recording's page lists each region and point by name under **Scene geometry**,
and the geometry preview draws them.

??? info "Where they are used"
    [Location export](../user-guides/single-animal/location-export.md) measures the animal
    against them: on every frame, whether the animal is inside each region and how far it is
    from each point. Name them the same in every recording, so results from different
    recordings can be put together. The editor's other
    controls are described in [Draw the field of view](field-of-view.md), under *What
    everything in the editor does*.

??? info "Copying them to other recordings"
    A region or point that counts for the whole video copies with [Copy a setup to other
    recordings](copy-setup.md). One limited to part of the video does not copy, because its
    frame numbers mean something else in another video.

**Next:** [Copy the setup to other recordings](copy-setup.md), or [Add a
stream](add-a-stream.md).
