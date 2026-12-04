# Draw the field of view

**Use this when** a recording is new, before you detect and track: Detail ignores anything it
finds outside the field of view.<br>
**Where:** a recording › **Edit scene geometry…** › **+ Field of view**

1. Open the recording: **Recordings** in the list on the left, then double-click its row.
2. Click **Edit scene geometry…**. The editor opens on the recording's first frame.
3. Click **+ Field of view**.
4. Click each corner of the area the animal can reach, going around it in order.
5. To move a corner, drag it. To remove one, right-click it.
6. Click **Save**.

![The editor with a field of view drawn as an orange rectangle around the box floor, the field of view selected in the definitions list, and Save highlighted.](../assets/user-guides/single-animal/set-up/editor-field-of-view.png)

**Check:** the recording's page lists the field of view under **Scene geometry**, and the
geometry preview draws it on the frame.

??? info "Where to put the corners"
    Draw it generously. Detail keeps only what it finds inside it, so an animal that climbs
    or rears past its edge is lost for that time. Include a little of each wall, so the
    animal is still inside when it rears up against one. For a rectangular arena, that is
    four clicks.

??? info "The name, a moving camera, and changing it later"
    - Detail names it **field of view 1**. [Detect and
      track](../user-guides/single-animal/detect-and-track.md) picks it by that name. You can
      type another in **Name**.
    - Every frame uses the same field of view. If the camera moves during the recording, go
      to a frame where the arena has moved, drag the corners to where it is now, and click
      **Set keyframe here**. Detail moves the shape smoothly between keyframes.
    - Once a tracking run has used a field of view, it is locked: the run recorded it. To
      change it, delete that run first.

??? info "What everything in the editor does"
    ![The Scene geometry editor with nothing drawn yet: the zoom buttons, the video frame, the four add buttons and the definitions list on the right, the frame controls, keyframe and point buttons, the name field, the copy, import and export buttons, and Save and Close. Every control has a numbered marker.](../assets/user-guides/single-animal/set-up/editor-empty.png)

    1. **Zoom out**: shows more of the frame. You can also scroll over the frame to zoom.
    2. **Zoom in**: shows the frame bigger, to place a point precisely. Drag with the right
       mouse button to move around a zoomed frame.
    3. **Fit**: shows the whole frame again.
    4. **The frame**: where you draw. With a definition selected, click to add a point, drag
       a point to move it, and right-click a point to remove it. With nothing selected it
       shows every definition, each in its own colour.
    5. **+ Field of view**: starts a field of view.
    6. **+ Distance calibration**: starts a distance calibration.
    7. **+ Regions of interest**: starts a region, a zone you will measure the animal
       against.
    8. **+ Points of interest**: starts a point, a single spot you will measure the animal
       against.
    9. **Definitions**: everything defined so far, grouped by kind. Click one to edit it.
       Its tick box shows or hides it on the frame.
    10. **Delete**: deletes the selected definition.
    11. **The slider**: moves through the video, to find a frame to draw on.
    12. **Play**: plays the video.
    13. **Speed**: how fast **Play** plays.
    14. **Prev frame**: steps one frame back.
    15. **Next frame**: steps one frame forward.
    16. **Frame number**: the frame shown. Type a number and press ++enter++ to go there.
    17. **Set keyframe here**: for a camera that moves during the recording. Makes this frame
        a keyframe, so you can place the selected shape where it is on this frame.
    18. **Delete keyframe**: removes this frame's keyframe.
    19. **Undo point**: removes the last point you added.
    20. **Clear points**: removes every point of the selected definition, to start it again.
    21. **Name**: the selected definition's name. Analysis results use it, so name regions
        and points for what they are.
    22. **Copy to other recordings…**: copies this recording's setup to others. See [Copy a
        setup to other recordings](copy-setup.md). Greyed out, with the reason, until
        something is saved, and in an experiment with no other recordings.
    23. **Import from…**: brings in a setup from another recording, or from a file made by
        **Export as CSV…**.
    24. **Export as CSV…**: saves this recording's whole setup to one file, to share or
        reuse. Greyed out until something is defined.
    25. **Save**: saves every change. The editor stays open. **Save** lights up after any
        change and is greyed out when there is nothing to save.
    26. **Close**: closes the editor. It asks first if there are changes you have not saved.

??? info "What everything on the recording's page does"
    ![The recording page for box1: its name, recording information, the video file, the Scene geometry section with nothing set yet and the geometry preview, then streams, run history and Delete recording. Numbered markers sit on every control, and Edit scene geometry is highlighted.](../assets/user-guides/single-animal/set-up/recording-page.png)

    1. **Name**: the recording's name. Change it here, then click **Save name**.
    2. **Save name**: saves a changed name.
    3. **Recording information**: one box per column of [Recording
       information](../user-guides/single-animal/create-an-experiment.md#3-fill-in-recording-information).
       Change a value here, then click **Save metadata**.
    4. **Add column**: adds a Recording information column. It appears on every recording.
    5. **Save metadata**: saves the values in the boxes above.
    6. **Add video part**: adds another video file to this recording, for a session saved as
       several files. The parts play in order, as one video.
    7. **Locate video**: for a video referenced in place that has moved, points the
       recording at its new location. For a copied video that is not on this computer, as
       after importing an experiment without its video, copies the original file back in.
       It is greyed out while the video is where it should be.
    8. **Move up**: moves the selected video part earlier. It locks once anything has run
       on the recording.
    9. **Move down**: moves the selected video part later. It locks the same way.
    10. **Video parts**: each video file in the recording and where it is. **(referenced)**
        means it is used in place rather than copied.
    11. **Geometry preview**: the first frame with every scene geometry definition drawn on
        it. Click it to see it full size.
    12. **Edit scene geometry…**: opens the editor.
    13. **Add stream**: adds data recorded alongside the video and lines it up with it. See
        [Add a stream](add-a-stream.md).
    14. **Delete recording**: deletes this recording and its results, after asking.

    The page also lists each scene geometry kind with what is set (**none yet** at first),
    and, under **Run history**, every run made on this recording. The **Notes** button at the
    top of the window opens a notes box for this recording.

**Next:** [Calibrate distance](calibrate-distance.md).
