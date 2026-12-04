# Copy a setup to other recordings

**Use this when** several recordings come from the same camera, in the same place, and you
have set up one of them.<br>
**Where:** a recording › **Edit scene geometry…** › **Copy to other recordings…**

1. Open the recording you set up, and click **Edit scene geometry…**.
2. Click **Copy to other recordings…**.
3. Under **Copy**, tick what to copy.
4. Under **To**, tick the recordings to copy to.
5. Click **Copy to**.

![The Copy to other recordings dialog for box1: the field of view and distance calibration ticked under Copy, box2 and box3 ticked under To, and the Copy to 2 button.](../assets/user-guides/single-animal/set-up/copy-dialog.png)

??? info "What everything on this screen does"
    1. **Copy**: this recording's definitions. Tick each one to copy.
    2. **All other recordings**: ticks every other recording as a place to copy to. It says
       how many there are.
    3. **Uncheck all**: unticks every recording.
    4. **To**: the recordings to copy to, each with its video file. Tick each one to copy to.
    5. **Copy to**: copies to the ticked recordings. It says how many.
    6. **Cancel**: closes without copying anything.

**Check:** open each recording you copied to. Its page lists the copied definitions under
**Scene geometry**, and the geometry preview draws them where they should be. A copied setup is
a starting point: move a shape that sits wrong.

!!! note "Different cameras or boxes"
    Don't copy. The arena sits in a different place in each picture, so set up one recording
    of each camera on its own: [Draw the field of view](field-of-view.md) and
    [Calibrate distance](calibrate-distance.md).

??? info "What copying does not do"
    - It never replaces anything. A recording that already has a field of view or a
      calibration keeps its own, and its row says so before you copy. To change one, delete
      it on that recording first.
    - A calibration copies only to recordings whose videos are the same shape (width to
      height), because another shape means another camera. Those recordings are greyed out,
      with the reason, when the calibration is ticked.
    - A region limited to part of the video does not copy, because its frame numbers mean
      something else in another video.

**Next:** [Add a stream](add-a-stream.md), if you recorded data beside the video. Otherwise,
[Detect and track](../user-guides/single-animal/detect-and-track.md).
