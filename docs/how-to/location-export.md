# Export location data

Export tracking and keypoint data, including whether the animal is inside each region and its
distance from each region and point of interest. View plots within the tool as well.
{ .lead }

<div class="step-strip" markdown>

1. [Export locations](#export-locations)
2. [Open the location files](#open-the-location-files)
3. [Plot paths, speed and body shape](#plot-paths-speed-and-body-shape)

</div>

## Export locations

**Use this when** you want where the animal is on every frame as spreadsheet files: its
position, its size, how long and wide its body is, whether it is inside each region you drew,
and how far it is from each point.<br>
**Where:** **Analysis** › **New analysis** › **Location export**

It needs only a tracking run. It does not need keypoints or an embedding, so it can come as soon
as tracking is done. Every row carries its time, so the files line up with other data you
recorded, such as lever presses or drug infusions.

1. Click **Analysis** in the list on the left, then **New analysis**.
2. In **Module**, choose **Location export**.
3. Click **Select all**, or tick the recordings to export.
4. Under **Tracking run**, check that the tracking you want is ticked. With one tracking, it
   is ticked for you.
5. Leave **Rows per second** at **every frame**, or set a number (see [Rows per second](#rows-per-second)).
6. Click **Run**.

**Check:** the run's page opens. When its **Status** says **complete**, it has a **Files ›**
card and a **Plots ›** card under **Results**: [Open the location files](#open-the-location-files)
and [Plot paths, speed and body shape](#plot-paths-speed-and-body-shape).

### Regions and points

The export measures the animal against the **regions** and **points** drawn on each recording
([Mark regions and points](set-up-a-recording.md#mark-regions-and-points)). Without any, it
still writes the animal's position and size, but no region or point rows.

- **A region** for any zone where the time spent matters: a wall, a corner, the center of an
  open field, the side of a place-preference box.
- **A point** for anything the animal goes to: a lever, a port, a food hopper, an object.
- **Only what you will analyze.** Every region and point adds a row per frame to its file. You
  can add more later and run the export again; nothing else needs re-running.

Name them the same in every recording: the files use the name, so results from different
recordings can be put together.

### Rows per second

Left at **every frame**, the export writes a row for every frame the animal was tracked on. Set
it to a number, such as 5, and it writes about that many rows a second: the tracked frame
nearest each tick of a clock. Nothing is filled in between, so a stretch where the animal was
lost has no rows.

A few rows a second is enough for distance traveled, speed and body shape, and the export
finishes many times sooner. On a 30-minute video at 1920 x 1080, 5 rows a second took about
half a minute on a desktop computer.

### Which tracking run is ticked

When nothing was ticked before, the list ticks the tracking that covers the most of the ticked
recordings. If you tracked the same recordings twice, with different settings, check it ticked
the one you want. Tick more than one only when different recordings were tracked in different
ways; ticking two that both cover one recording is refused.

### The body points

With keypoints, the export can also write where each body point is. Before you click **Run**,
set **Keypoint track run** to the keypoint tracking of the same tracking run. Each recording's
folder then has a fourth file, `keypoints.csv` ([its columns](#keypointscsv-the-body-points)).
Leave it at **(none)** for no body points.

A keypoint tracking made from another tracking run is refused when you click **Run**, naming
the recording: its animals are not this export's.

To get the body points without a location export, export them from the keypoint track run
instead: open it (**Processing pipeline** › the keypoint track run), click **Export…** at the
top right, and tick **Keypoints**. [Take keypoints to DeepLabCut, SLEAP or
NWB](keypoints.md#take-keypoints-to-deeplabcut-sleap-or-nwb)
shows the dialog.

### The Launch an analysis run dialog

![The Launch an analysis run dialog for Location export: module Location export, all three recordings ticked, the tracking run list with one tracking ticked, highlighted, the keypoint track run at (none), and rows per second at every frame. Numbered markers sit on every control.](../assets/user-guides/single-animal/location-export/launch-location-export.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Module** | What to run, here **Location export**. |
| 2 | **Start from** | Fills the form from a previous run's settings. |
| 3 | **Recordings** | The recordings to export. |
| 4 | **Select all** | Ticks every recording. |
| 5 | **Clear** | Unticks them. |
| 6 | **Tracking run** | Which tracking to read the animal's position from, with how many of the ticked recordings have it. Tick more than one only when different recordings were tracked in different ways. |
| 7 | **Keypoint track run** | The body points to write as well ([The body points](#the-body-points)). **(none)** writes none. |
| 8 | **Rows per second** | How many rows a second to write. **every frame** writes one for every tracked frame ([Rows per second](#rows-per-second)). |
| 9 | **Run** | Starts the export. |
| 10 | **Cancel** | Closes the dialog without starting anything. |
| 11 | **?** | A short explanation of the setting beside it. |

## Open the location files

**Use this when** a location export is complete and you want its spreadsheet files, to open in
a spreadsheet, R or Python.<br>
**Where:** **Analysis** › the location export run › **Files ›**

1. Click **Analysis** in the list on the left, then double-click the location export run's row.
2. Click **Files ›** to list the files the run wrote, by recording.
3. Click the run's id in the line at the top to go back to the run's page.
4. Click **Open output folder**. It holds one folder per recording, named by the recording's id.

**Check:** each recording's folder has `tracks.csv`, `roi_relations.csv` and
`point_relations.csv`, with a row for nearly every frame, and the `_mm` columns are filled in.

### What every file has

Every file has one row per frame, numbered by `frame_idx`, timed by `t_ns` (nanoseconds from the
start of the video), and `object_id`, the tracked animal (0 with one animal).

Positions, sizes and distances come in up to three units, at the end of each name:

- `_norm`: a fraction of the video frame's width and height, from 0 to 1.
- `_px`: pixels.
- `_mm` (and `_mm2` for areas): millimeters, from the recording's [distance
  calibration](set-up-a-recording.md#calibrate-distance). Blank for a recording with no
  calibration.

### `tracks.csv`: where the animal is

| Column | What it is |
|---|---|
| `bbox_x1`, `bbox_y1`, `bbox_x2`, `bbox_y2` | The corners of the box around the animal. |
| `bbox_cx`, `bbox_cy` | The center of that box. |
| `mask_cx`, `mask_cy` | The center of the animal's outline, which follows the body more closely than the box. |
| `bbox_area`, `mask_area` | The size of the box and of the outline. |
| `body_cx`, `body_cy` | The center of the body: the same as `mask_cx`, `mask_cy`. |
| `body_area` | The size of the body: the same as `mask_area`. |
| `body_length`, `body_width` | How long and how wide the outline is: the long and short axes of the ellipse with the same spread (MATLAB's `MajorAxisLength` and `MinorAxisLength`). Their ratio says how stretched out or balled up the animal is. |
| `body_angle_deg` | Which way the long axis points in the picture, from 0 to 180 degrees: 0 is left to right, 90 is up and down. It does not say which end is the head. |

`body_length` and `body_width` come in `_px` and `_mm` only.

The body is the whole outline. Nothing is cut out of it, so a rat's tail counts toward its
length and moves its center: 260 mm against 180 mm, on one rat seen from above. Every body
column is a standard measure of the outline that you can recompute in any other tool.

### `roi_relations.csv`: the animal and each region

One row per region per frame.

| Column | What it is |
|---|---|
| `roi_id`, `roi_name` | The region's id and name. A region keeps its id when you rename it, edit its shape or delete other regions, and a new region never takes a deleted one's id, so two runs can be joined on `roi_id`. |
| `centroid_in_roi` | 1 if the center of the animal's box is inside the region, 0 if not. |
| `mask_centroid_in_roi` | The same, for the center of its outline. |
| `bbox_frac_in_roi`, `mask_frac_in_roi` | How much of the box, or of the outline, is inside the region, from 0 to 1. |
| `bbox_fully_in_roi`, `mask_fully_in_roi` | 1 if all of it is inside. |
| `signed_dist` | How far the center of the box is from the region's edge: positive inside, negative outside. |

### `point_relations.csv`: the animal and each point

One row per point per frame.

| Column | What it is |
|---|---|
| `point_id`, `point_name` | The point's id and name. Point ids stay the same across edits, as region ids do. |
| `centroid_dist`, `mask_centroid_dist` | How far the center of the box, or of the outline, is from the point. |
| `point_in_bbox`, `point_in_mask` | 1 if the point is inside the box, or inside the outline itself. |

### `keypoints.csv`: the body points

Only when the export read a keypoint track run ([The body
points](#the-body-points)). One row per frame per body point, on the same
frames as `tracks.csv`.

| Column | What it is |
|---|---|
| `keypoint` | The body point, such as `head`. |
| `x`, `y` | Where it was, in `_norm`, `_px` and `_mm`. Blank on a frame it was not placed. |
| `score` | How sure the keypoint model was. |
| `visible` | 1 if the score was over the cutoff, 0 if not; a point under it keeps its place. |

### `locations.yaml`

The folder also holds `locations.yaml`, which records how the files were made: the tracking and
detection runs they came from, the rows per second, the step between frames, the mask and video
sizes, the pixels per mm when the recording is calibrated, and the regions and points measured.

### Using the files

Each row is one frame, so a mean of a 0-or-1 column is the share of time.

To line the files up with other data, join on `t_ns`: it is the same clock as every other Detail
time, counted from the start of the video. The recording's **Recording information** goes
alongside by its folder name.

### If the files look wrong

- **No `roi_relations.csv` rows:** the recording has no regions. [Draw
  them](set-up-a-recording.md#mark-regions-and-points) and run the export again.
- **The `_mm` columns are blank:** the recording has no distance calibration. [Add
  one](set-up-a-recording.md#calibrate-distance) and run the export again.
- **Far fewer rows than frames:** the tracking lost the animal for those frames, or **Rows per
  second** was set, which writes that many rows a second and no more.

### The run's page

![The Location export run's page: complete, with the Plots and Files cards, and the Open output folder, Delete analysis and Start new analysis buttons. Numbered markers sit on every control.](../assets/user-guides/single-animal/location-export/location-export-run.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Plots ›** | The animal's path, where it spent its time, its speed and its body ([Plot paths, speed and body shape](#plot-paths-speed-and-body-shape)). |
| 2 | **Files ›** | The files the run wrote. Click it to list them. |
| 3 | **Open output folder** | Opens the folder that holds them, to copy them or open them in a spreadsheet, R or Python. |
| 4 | **Delete analysis** | Deletes the run and its files, after asking. |
| 5 | **Start new analysis** | Opens **New analysis** again. |

The **Notes** button at the top of the window opens a notes box for the run.

### The Files list

![The Location export run's Results: the table of its files, tracks.csv, roi_relations.csv and point_relations.csv for each of the three recordings. Numbered markers sit on every control.](../assets/user-guides/single-animal/location-export/location-export-files.png)

| # | Control | What it does |
|---|---|---|
| 1 | **The files** | Every file the run wrote, by recording, and what kind each is. |

## Plot paths, speed and body shape

**Use this when** you want to see a location export: the path the animal took, where it spent
its time, how fast it moved, or its body's shape over time, per recording or by group.<br>
**Where:** **Analysis** › the location export run › **Plots ›**

1. Click **Analysis** in the list on the left, then double-click the location export run's row.
2. Click **Plots ›**.
3. In **Plot**, choose what to draw (see [The plots](#the-plots)).
4. In **Position**, choose the point a path follows: **body**, **mask** or **bbox**.
5. In **Group by**, leave **(each recording)**, or choose a **Recording information** column.
6. To save the plot, click **Export image…**.

**Check:** the plot shows one panel per recording, or one per group. Every change to the
controls on the left redraws it, and scrolling on the picture zooms.

### The plots

| Plot | What it draws |
|---|---|
| **trace** | The path the animal took, light to dark as time goes on. |
| **heatmap** | Where it spent its time, darker for more. |
| **speed** | How fast it moved, over time. |
| **trace3d** | The path with time going up, so a place visited twice shows as two layers. |
| **body** | A measure of its body over time, chosen in **Body measure**: its length, its width, its area, how stretched out it is (**elongation**, length ÷ width), or the area of its whole outline. |
| **body_hist** | How often the body measured each value of that measure. |

### Position

The center of the **body**, of the whole outline (**mask**), or of its box (**bbox**). The body
is the whole outline, tail and all, so **body** and **mask** follow the same point.

When the export read a keypoint track run ([The body
points](#the-body-points)), **Position** lists the body points too: a path
follows the head, say, with a gap wherever the head was hidden. **Keypoints** draws several
points on one path, a color each.

### Body outlines

On a **trace**, **Body outline every (s)** draws the body's outline every so many seconds: an
ellipse as long and as wide as the body, turned along its long axis. It shows where the animal
was stretched out and where it was balled up.

### Speed

Speed is measured the way a [comparison](../gui.md#comparisons) between groups measures it:
on the body's path averaged over a second, and broken where tracking was lost or the position
jumped further than the animal could move. A jump is drawn as a break in the path, not as a
line across the arena.

### By group

Choose a **Recording information** column in **Group by**, such as one for the drug given, for
one panel or line per value. Each animal counts the same, however long it was tracked:

- On a **heatmap**, its time is shared out to 1 before the animals of a group are averaged.
- A **speed** or **body** line is the mean across animals, with a band for the standard error.
- A **trace** or **trace3d** has no average: paths of different animals cannot be averaged into
  one, so a group's panel draws every animal's path over the others. For where a group spent
  its time, use **heatmap**.

The title gives how many animals are in each group.

### Saving a plot

**Export image…** saves the plot as a picture (PNG), a drawing that stays sharp at any size (SVG
or PDF), or **Interactive HTML**: one page that opens in any web browser, with no internet
needed. On that page you can hover over a point to read it, zoom, and turn a 3-D plot with the
mouse; every 3-D panel turns together.

### If a plot doesn't work

- **"exported before the body was measured":** the run was made before the export measured the
  body. [Run the export](#export-locations) again for **body** plots and outlines; the other
  plots work on it as it is.
- **"N animals … location plots show one animal per recording":** the recording's tracking
  followed more than one animal. Plots draw one animal per recording.
- **"mm needs a distance calibration":** a ticked recording has no calibration. [Add
  one](set-up-a-recording.md#calibrate-distance) and run the export again, or set **Units**
  to **px**.
