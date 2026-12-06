# Configure a recording

Draw the field of view, add a distance calibration, mark regions and points of interest, and
copy them to other recordings from the same camera.
{ .lead }

<div class="step-strip" markdown>

1. [Draw the field of view](#draw-the-field-of-view)
2. [Calibrate distance](#calibrate-distance)
3. [Mark regions and points](#mark-regions-and-points)
4. [Copy a setup to other recordings](#copy-a-setup-to-other-recordings)

</div>

Also here: [data recorded alongside the video](#add-a-stream)
{ .step-also }

## Draw the field of view

**Use this when** a recording is new, before you detect and track: Detail ignores anything it
finds outside the field of view, such as a hand above the box, a reflection, or a second cage at
the edge of the picture.<br>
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

### Where to put the corners

Draw it generously. Detail keeps only what it finds inside it, so an animal that climbs or
rears past its edge is lost for that time. Include a little of each wall, so the animal is
still inside when it rears up against one. For a rectangular arena, that is four clicks.

### Its name

Detail names it **field of view 1**. [Track the
animal](detect-and-track.md#track-the-animal) picks it by that name. You can type
another in **Name**.

### If the camera moves

Every frame uses the same field of view. If the camera moves during the recording, go to a
frame where the arena has moved, drag the corners to where it is now, and click **Set keyframe
here**. Detail moves the shape smoothly between keyframes.

### After tracking

Once a tracking run has used a field of view, it is locked: the run recorded it. To change it,
delete that run first.

### The Scene geometry editor

![The Scene geometry editor with nothing drawn yet: the zoom buttons, the video frame, the four add buttons and the definitions list on the right, the frame controls, keyframe and point buttons, the name field, the copy, import and export buttons, and Save and Close. Every control has a numbered marker.](../assets/user-guides/single-animal/set-up/editor-empty.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Zoom out** | Shows more of the frame. You can also scroll over the frame to zoom. |
| 2 | **Zoom in** | Shows the frame bigger, to place a point precisely. Drag with the right mouse button to move around a zoomed frame. |
| 3 | **Fit** | Shows the whole frame again. |
| 4 | **The frame** | Where you draw. With a definition selected, click to add a point, drag a point to move it, and right-click a point to remove it. With nothing selected it shows every definition, each in its own color. |
| 5 | **+ Field of view** | Starts a field of view. |
| 6 | **+ Distance calibration** | Starts a distance calibration. |
| 7 | **+ Regions of interest** | Starts a region, a zone you will measure the animal against. |
| 8 | **+ Points of interest** | Starts a point, a single spot you will measure the animal against. |
| 9 | **Definitions** | Everything defined so far, grouped by kind. Click one to edit it. Its tick box shows or hides it on the frame. |
| 10 | **Delete** | Deletes the selected definition. |
| 11 | **The slider** | Moves through the video, to find a frame to draw on. |
| 12 | **Play** | Plays the video. |
| 13 | **Speed** | How fast **Play** plays. |
| 14 | **Prev frame** | Steps one frame back. |
| 15 | **Next frame** | Steps one frame forward. |
| 16 | **Frame number** | The frame shown. Type a number and press ++enter++ to go there. |
| 17 | **Set keyframe here** | For a camera that moves during the recording. Makes this frame a keyframe, so you can place the selected shape where it is on this frame. |
| 18 | **Delete keyframe** | Removes this frame's keyframe. |
| 19 | **Undo point** | Removes the last point you added. |
| 20 | **Clear points** | Removes every point of the selected definition, to start it again. |
| 21 | **Name** | The selected definition's name. Analysis results use it, so name regions and points for what they are. |
| 22 | **Copy to other recordings…** | Copies this recording's setup to others. See [Copy a setup to other recordings](#copy-a-setup-to-other-recordings). Grayed out, with the reason, until something is saved, and in an experiment with no other recordings. |
| 23 | **Import from…** | Brings in a setup from another recording, or from a file made by **Export as CSV…**. |
| 24 | **Export as CSV…** | Saves this recording's whole setup to one file, to share or reuse. Grayed out until something is defined. |
| 25 | **Save** | Saves every change. The editor stays open. **Save** lights up after any change and is grayed out when there is nothing to save. |
| 26 | **Close** | Closes the editor. It asks first if there are changes you have not saved. |

### The recording's page

![The recording page for box1: its name, recording information, the video file, the Scene geometry section with nothing set yet and the geometry preview, then streams, run history and Delete recording. Numbered markers sit on every control, and Edit scene geometry is highlighted.](../assets/user-guides/single-animal/set-up/recording-page.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Name** | The recording's name. Change it here, then click **Save name**. |
| 2 | **Save name** | Saves a changed name. |
| 3 | **Recording information** | One box per column of [Recording information](build-an-experiment.md#fill-in-recording-information). Change a value here, then click **Save metadata**. |
| 4 | **Add column** | Adds a Recording information column. It appears on every recording. |
| 5 | **Save metadata** | Saves the values in the boxes above. |
| 6 | **Add video part** | Adds another video file to this recording, for a session saved as several files. The parts play in order, as one video. |
| 7 | **Locate video** | For a video referenced in place that has moved, points the recording at its new location. For a copied video that is not on this computer, as after importing an experiment without its video, copies the original file back in. It is grayed out while the video is where it should be. |
| 8 | **Move up** | Moves the selected video part earlier. It locks once anything has run on the recording. |
| 9 | **Move down** | Moves the selected video part later. It locks the same way. |
| 10 | **Video parts** | Each video file in the recording and where it is. **(referenced)** means it is used in place rather than copied. |
| 11 | **Geometry preview** | The first frame with every scene geometry definition drawn on it. Click it to see it full size. |
| 12 | **Edit scene geometry…** | Opens the editor. |
| 13 | **Add stream** | Adds data recorded alongside the video and lines it up with it. See [Add a stream](#add-a-stream). |
| 14 | **Delete recording** | Deletes this recording and its results, after asking. |

The page also lists each scene geometry kind with what is set (**none yet** at first), and,
under **Run history**, every run made on this recording. The **Notes** button at the top of the
window opens a notes box for this recording.

## Calibrate distance

**Use this when** you want speeds and distances in millimeters instead of pixels.<br>
**Where:** a recording › **Edit scene geometry…** › **+ Distance calibration**

You need two points in the picture whose real distance apart you know, both on the floor.

1. Open the recording: **Recordings** in the list on the left, then double-click its row.
2. Click **Edit scene geometry…**, then **+ Distance calibration**.
3. Click the two points. In the pictures, the left and right walls at floor level, which are
   200 mm apart.
4. Type the distance in **Known distance**, and choose **mm** or **cm**.
5. Click **Save**.

![The editor with a distance calibration drawn as a blue line from the left wall to the right wall, Known distance set to 200 mm, and Save highlighted.](../assets/user-guides/single-animal/set-up/editor-calibration.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Known distance** | The real distance between the two points you clicked. |
| 2 | **Unit** | **mm** or **cm**, for the number in **Known distance**. |

**Check:** the recording's page shows the calibration, in px/mm, under **Scene geometry**. The
**Field of view** and **Distance calibration** tick boxes on
[Recording information](build-an-experiment.md#fill-in-recording-information) fill in too, so you
can see at a glance which recordings are still to configure.

![The recording page after setup: Field of view (1), a distance calibration of 2.65 px/mm from a 200 mm reference, and the geometry preview showing the orange field of view and the blue calibration line.](../assets/user-guides/single-animal/set-up/recording-page-done.png)

### Choosing the two points

Use the longest distance you know, measured on the floor. A click a few pixels off matters
less over a long distance. From above, things higher up look bigger, so a distance measured at
the top of the walls makes the floor's measurements wrong.

### Without a calibration

The calibration is optional. Without it, everything Detail measures is in pixels, which cannot
be compared between cameras.

### Calibration on other recordings

[Copy a setup to other recordings](#copy-a-setup-to-other-recordings) copies the calibration only to recordings
whose videos are the same shape (width to height).

## Mark regions and points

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

| # | Control | What it does |
|---|---|---|
| 1 | **Active for whole video** | Ticked, the region or point counts for the whole video. Untick it to choose a start and an end. |
| 2 | **Set active start (this frame)** | The region or point starts counting at the frame shown. |
| 3 | **Set active end (this frame)** | The region or point stops counting at the frame shown. |

**Check:** the recording's page lists each region and point by name under **Scene geometry**,
and the geometry preview draws them.

### Part of the video only

A region or point can count for only part of the video, such as the minutes a lever was out.
Untick **Active for whole video**, then go to the first frame and click **Set active start
(this frame)**, and to the last and click **Set active end (this frame)**.

### Where they are used

[Location export](location-export.md#export-locations) measures the animal against
them: on every frame, whether the animal is inside each region and how far it is from each
point. Name them the same in every recording, so results from different recordings can be put
together. The editor's other controls are listed in [Draw the field of
view](#the-scene-geometry-editor).

### Regions and points on other recordings

A region or point that counts for the whole video copies with [Copy a setup to other
recordings](#copy-a-setup-to-other-recordings). One limited to part of the video does not copy, because its frame
numbers mean something else in another video.

## Copy a setup to other recordings

**Use this when** several recordings come from the same camera, in the same place, and you
have configured one of them.<br>
**Where:** a recording › **Edit scene geometry…** › **Copy to other recordings…**

1. Open the recording you configured, and click **Edit scene geometry…**.
2. Click **Copy to other recordings…**.
3. Under **Copy**, tick what to copy.
4. Under **To**, every other recording starts ticked. Untick any you don't want to copy to.
5. Click **Copy to**.

![The Copy to other recordings dialog for box1: the field of view and distance calibration ticked under Copy, box2 and box3 ticked under To, and the Copy to 2 button.](../assets/user-guides/single-animal/set-up/copy-dialog.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Copy** | This recording's definitions. Tick each one to copy. |
| 2 | **All other recordings** | Ticks every other recording as a place to copy to. It says how many there are. |
| 3 | **Uncheck all** | Unticks every recording. |
| 4 | **To** | The recordings to copy to, each with its video file. Tick each one to copy to. |
| 5 | **Copy to** | Copies to the ticked recordings. It says how many. |
| 6 | **Cancel** | Closes without copying anything. |

**Check:** open each recording you copied to. Its page lists the copied definitions under
**Scene geometry**, and the geometry preview draws them where they should be. A copied setup is
a starting point: move a shape that sits wrong.

!!! note "Different cameras or boxes"
    Don't copy. The arena sits in a different place in each picture, so configure one
    recording of each camera on its own: [Draw the field of view](#draw-the-field-of-view) and
    [Calibrate distance](#calibrate-distance).

### What copying leaves alone

- It never replaces anything. A recording that already has a field of view or a calibration
  keeps its own, and its row says so before you copy. To change one, delete it on that
  recording first.
- A calibration copies only to recordings whose videos are the same shape (width to height),
  because another shape means another camera. Those recordings are grayed out, with the
  reason, when the calibration is ticked.
- A region limited to part of the video does not copy, because its frame numbers mean
  something else in another video.

Recorded data beside the video? [Add a stream](#add-a-stream). Otherwise, go on to [Detect
and track](detect-and-track.md).

## Add a stream

**Use this when** something other than the camera recorded data during the session (an operant
box's events, a sensor log, behavior you scored by hand) and you want it lined up with the
video.<br>
**Where:** a recording › **Streams** › **Add stream**

!!! note "The stream files in the pictures are made up"
    `box1_events.csv`, a light switched on and off every 30 seconds with a tone between, from a
    controller whose clock started 2.5 seconds after box1's video, and `box1_sensor.csv`, a
    temperature and light log, were made up for these pictures. They are not real data.

1. Open the recording: **Recordings** in the list on the left, then double-click its row.
2. Under **Streams**, click **Add stream**.
3. Click **Browse** and choose the file. Detail reads it and picks the **Importer**.
4. Type a **Name** for the stream, such as `box_events`.
5. In **Alignment (s)**, type how many seconds after the video the stream's clock started.
   Not sure? [Line it up by eye](#line-the-stream-up-with-the-video) instead.
6. Click **Import stream**.

![The Add stream dialog with box1_events.csv chosen and read as Events CSV, the name box_events, Labels are grayed out, an alignment of 0.0 seconds with the Sync to video button, and Import stream. Numbered markers sit on every control.](../assets/user-guides/single-animal/set-up/add-stream.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Data file** | The file to bring in. |
| 2 | **Browse** | Chooses the file. |
| 3 | **Importer** | What kind of file it is (see *Which importer*, below). Detail picks it from the file; change it if it picked wrong. |
| 4 | **Reuse a mapping** | Fills the form with a mapping you saved from an earlier import, for the next recording's file of the same kind. |
| 5 | **Save as…** | Saves this form's mapping under a name, for **Reuse a mapping**. The name becomes the stream's name on every recording you use it on, so it takes letters, numbers, `_` and `-`, and no spaces. |
| 6 | **Name** | The stream's name on this recording. |
| 7 | **Labels are** | For behavior labels only, whether a person scored them (**Ground truth**) or a method produced them (**Predicted**). **From the file** uses what the file says, and ground truth if it says nothing. Grayed out for other streams. |
| 8 | **Alignment (s)** | Seconds to add to the stream's times to put them on the video's time. Positive when the stream started after the video. |
| 9 | **Sync to video…** | Opens the video to find the alignment by eye (below). |
| 10 | **Import stream** | Brings the stream in. It is grayed out, with the reason under the form, until the form is complete. |
| 11 | **Cancel** | Closes the dialog without adding anything. |

### Line the stream up with the video

A device's clock starts when the device starts, which is rarely the moment the camera did. Pick
an event in the stream that you can see in the video, and Detail works out the difference.

1. In the **Add stream** dialog, click **Sync to video…**. The **Sync stream to video** window opens.
2. In **Anchor event**, choose an event you can see on the video. It starts on the stream's first row.
3. Go to the frame where that event happens, with the slider, **Prev frame** and **Next frame**.
4. Check the `Offset =` line under **Anchor event**, then click **Set offset**.

The window closes, and the number is in **Alignment (s)**. You can zoom the picture with the
mouse wheel, to read a small light or lever.

![The Sync stream to video window on box1 at frame 75 of 8999, 2.5 seconds in, with the anchor event session_start at 0.00 seconds and the line Offset = frame t_ns − anchor t_ns = 2.500s, and Set offset. Numbered markers sit on every control.](../assets/user-guides/single-animal/set-up/sync-stream.png)

| # | Control | What it does |
|---|---|---|
| 1 | **The slider** | Moves through the video. The time is at its left. |
| 2 | **Play** | Plays the video, to find roughly where the event is. |
| 3 | **Speed** | How fast **Play** plays. |
| 4 | **Prev frame** | Steps one frame back. |
| 5 | **Next frame** | Steps one frame forward. |
| 6 | **Frame number** | The frame shown. Type a number and press ++enter++ to go there. |
| 7 | **Anchor event** | The stream's event to line up with the frame shown, with its time on the stream's own clock. |
| 8 | **Set offset** | Keeps the alignment worked out from the frame and the anchor, and closes. |
| 9 | **Cancel** | Closes without changing the alignment. |

**Check:** on the recording's page, the stream is listed under **Streams**. Choose its row,
click **Preview**, and go to a frame where an event happens: the **now** line under the video
lists it. If the events sit early or late on the video, change the alignment with **Sync to
video**.

### Which importer

- **Events CSV**: your own log of events: a time column named `seconds`, `frame` or `t_ns`,
  and a `label` column (and, if you have one, a number `code` column).
- **Time-series CSV (sensor data)**: readings taken over and over, such as temperature or a
  photometry signal, one column per reading. A file with its own column names is covered
  [below](#a-csv-with-its-own-column-names).
- **MED-PC (Med Associates)**: an operant box's data file (`.txt`). The dialog then asks for
  **MED-PC program (.MPC)** too: the program the box ran, which names each event code. If the
  file holds several boxes, a **Session** list asks which one this recording is. The importer
  reads programs that log event codes in `E` and their times in seconds in `T`.
- **Behavior labels (interval CSV)**: behavior you scored by hand, one row per bout:
  `start_frame`, `end_frame` and `label`.
- **Behavior labels (BORIS tabular events export)**: the same, from BORIS's **Export events**
  table. If the export holds several observations or animals, **Observation** and **Subject**
  lists ask which one this recording is.

Behavior labels are counted in video frames or video seconds, so they are on the video's time
already: **Alignment** and **Sync to video…** are grayed out for them, and for an Events or
Time-series CSV whose time column is a frame index. To bring in behavior labels for many
recordings at once, use **Import behavior labels** on the **Recordings** page.

### A CSV with its own column names

A sensor log or another program's export usually has its own column names, such as `Time (s)`.
Detail does not recognize one, so it sets it up as **Time-series CSV (sensor data)** and shows
the file's own columns, for you to say what each one is:

1. **Time column:** the column that holds the time.
2. **Time is:** what that time counts. **auto**, the default, works it out from the time
   column's name, and refuses the import if the name does not say. **frame** is the video's
   frame number, counting from 0, so the stream is on the video's time already. **seconds** or
   **t_ns** count seconds, or nanoseconds, since the stream's own start. **utc** is a date and
   time on the clock (such as `2026-09-04T14:00:38Z`), where the first row is the start.
3. Tick each column to bring in. Each becomes a **channel** of one stream, with the name in
   **Channel**, which you can change.
4. Then **Name**, **Alignment** and **Import stream**, as above.

![The Add stream dialog for box1_sensor.csv, set up as Time-series CSV (sensor data): Time column Time (s), Time is seconds, and the columns Temperature (C) and Light (lux) ticked, as channels Temperature_C and Light_lux. Numbered markers sit on every control.](../assets/user-guides/single-animal/set-up/add-stream-mapping.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Data file** | The file to bring in. |
| 2 | **Browse** | Chooses the file. |
| 3 | **Importer** | Here **Time-series CSV (sensor data)**, which Detail chose because no importer recognized the file. |
| 4 | **Reuse a mapping** | Fills the time column, what it holds and the ticked columns from a mapping you saved, for the next recording's file. It says so if the file is missing a column the mapping names; choose another file and the mapping is applied to that one too, or choose another mapping. |
| 5 | **Save as…** | Saves this mapping under a name, for **Reuse a mapping**. |
| 6 | **Time column** | The column that holds the time. |
| 7 | **Time is** | What the time column counts. |
| 8 | **The columns** | Every other column, with its first value. Tick a column to bring it in; **Channel** is its name in Detail, letters, numbers, `-` and `_` only. |
| 9 | **Name** | The stream's name on this recording. |
| 10 | **Labels are** | For behavior labels only. Grayed out here. |
| 11 | **Alignment (s)** | Seconds to add to the stream's times to put them on the video's time. |
| 12 | **Sync to video…** | Finds the alignment by eye, as above. |
| 13 | **Import stream** | Brings the stream in. |
| 14 | **Cancel** | Closes the dialog without adding anything. |

### Many recordings with the same kind of file

Set up the first recording's file, click **Save as…** and name the mapping, then import. On
each next recording, choose its file, pick the mapping in **Reuse a mapping**, and check the
alignment: each recording's device started at its own moment.

### The Streams list

![The Streams section of box1's page after the import: one stream, box_events, of type event, with 15 rows and an offset of 2.500 seconds, and the Add stream, Preview, Sync to video, Edit offset and Delete stream buttons. Numbered markers sit on each.](../assets/user-guides/single-animal/set-up/recording-streams.png)

| # | Control | What it does |
|---|---|---|
| 1 | **The streams table** | One row per stream: its **Name**, its **Type** (here **event**), how many **Rows** it has, and its **Offset (s)**, the alignment. **Rows** fills in a moment after the page opens, and says **missing** if the stream's file is gone. Click a row to choose it for the buttons. |
| 2 | **Add stream** | Adds another stream. |
| 3 | **Preview** | Shows the stream against the video. |
| 4 | **Sync to video** | Opens the same window as in the dialog, to change the alignment. |
| 5 | **Edit offset** | Type the alignment in seconds instead. |
| 6 | **Delete stream** | Deletes the stream and its files, after asking. It cannot be undone. |

### The Preview window

The video is at the top and the stream is under it, already moved by the alignment. The first
line under the video gives the stream's type, its number of rows and its alignment. The
second, **now**, lists the events within half a second of the frame shown.

![The Preview stream 'box_events' window on box1 at frame 975, 32.5 seconds in: the video, the line event · 15 rows · offset +2.500s, the line now (±0.5s): 32.50s light_on, and the timeline with lanes session_start, light_on, tone, light_off and session_end. Numbered markers sit on every control.](../assets/user-guides/single-animal/set-up/stream-preview.png)

| # | Control | What it does |
|---|---|---|
| 1 | **The slider** | Moves through the video. The black line on the timeline moves with it. |
| 2 | **Play** | Plays the video. |
| 3 | **Speed** | How fast **Play** plays. |
| 4 | **Prev frame** | Steps one frame back. |
| 5 | **Next frame** | Steps one frame forward. |
| 6 | **Frame number** | The frame shown. Type a number and press ++enter++ to go there. |
| 7 | **The timeline** | One lane per kind of event (for a sensor stream, one lane of readings), the whole stream from left to right. The shaded band is where the video is. Click it to go to that time. |
| 8 | **Close** | Closes the window. |

### What Detail does with a stream

No analysis reads a stream yet: today a stream is kept with the recording and shown against
the video in **Preview**.

When the streams are in, go on to [Detect and
track](detect-and-track.md).
