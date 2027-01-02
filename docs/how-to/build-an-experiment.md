# Create an experiment

Start an experiment, add your videos as recordings, and fill in their Recording information.
{ .lead }

<div class="step-strip" markdown>

1. [Create a new experiment](#create-a-new-experiment)
2. [Add videos as recordings](#add-videos-as-recordings)
3. [Fill in Recording information](#fill-in-recording-information)

</div>

Also here: [add a recording in several files](#add-a-recording-in-several-files) ·
[add many recordings from a manifest](#add-many-recordings-from-a-manifest)
{ .step-also }

## Create a new experiment

**Use this when** you start a new study in Detail. An **experiment** holds your recordings and
every result Detail makes from them.<br>
**Where:** **Experiments** › **New experiment**

1. Click **Experiments** in the row of buttons along the top.
2. Click **New experiment**.
3. In **Name**, type a name you will recognize.
4. Optional: in **Description**, type a sentence about the study. It helps when you come back
   to it later.
5. Click **Create**.

![The New experiment dialog filled in: name Top-down demo, a description, and the Create button highlighted.](../assets/user-guides/single-animal/create/new-experiment.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Name** | What the experiment is called everywhere in Detail. Required. You can change it later on the Overview. |
| 2 | **Description** | A sentence about the study. Optional. |
| 3 | **Create** | Makes the experiment and opens it. |
| 4 | **Cancel** | Closes the dialog without making anything. |

**Check:** the experiment opens on its **Overview**, with its sections listed down the left
side.

### Where Detail keeps it

Detail keeps each experiment in its own folder, inside a folder named `DetailExperiments` in
your Documents folder. The **Folder** line on the Overview shows where.

### Folding the list on the left

The list on the left can be folded to a narrow strip, to give the page more room: drag its
edge to the left, or double-click the dotted handle beside it, or press ++ctrl+backslash++
(++cmd+backslash++ on a Mac). Do the same again to bring it back.

### The Experiments screen

The buttons along the top (1 to 9) are on every screen, so this is the only place they are
described.

![The Experiments screen with no experiments yet, and the New experiment button highlighted.](../assets/user-guides/single-animal/create/experiments-empty.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Experiments** | This screen. Every experiment shows as a card. Double-click a card to open it. |
| 2 | **Active processes** | Everything running now in any experiment, such as a detection run or a video import, and anything that failed. |
| 3 | **Configuration** | The setup checklist from [Configure Detail](../user-guides/configure.md). |
| 4 | **Model manager** | Every model on your computer: the downloaded ones, such as SAM 3 and DINOv3, and the ones you train. |
| 5 | **Keypoints manager** | The skeletons, the sets of body points [Orient with keypoints](keypoints.md) places on the animal. |
| 6 | **Quick tools** | Tools that need no experiment, such as trying SAM 3 on one video. |
| 7 | **Docs** | **Open full docs ↗** opens Detail's documentation, these pages included, in your browser. It works without the internet. |
| 8 | **Version History** | Which version of Detail you are running, what changed, and **Check for updates**. |
| 9 | **Info** | A short explanation of the screen you are on. |
| 10 | **New experiment** | Makes a new experiment (step 2). |
| 11 | **Import experiment** | Opens an experiment someone exported to a file (a `.tar` archive), for example to move it from another computer. A bar shows how far it has got, and **Cancel** stops it with nothing placed. Video kept outside the experiment is looked for where the other computer had it; any recording whose video is still not found is named at the end. |

### The Overview

Numbers 1 to 8 are the experiment's sections, in the list on the left. They are the same in
every experiment.

![The new experiment's Overview, with its sections in the list on the left and Recordings highlighted.](../assets/user-guides/single-animal/create/overview.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Overview** | This page. |
| 2 | **Recording information** | One row per recording, with what you know about each. See [Fill in Recording information](#fill-in-recording-information). |
| 3 | **Recordings** | Add recordings and open each one's page. See [Add videos as recordings](#add-videos-as-recordings). |
| 4 | **Datasets** | Frames with labels that Detail makes when it trains a model ([Detect and track](detect-and-track.md)). |
| 5 | **Models** | The models trained for this experiment, such as a fast detector ([Detect and track](detect-and-track.md)) and a keypoint model ([Orient with keypoints](keypoints.md)). |
| 6 | **Processing pipeline** | Start and follow detection, tracking and embedding runs. |
| 7 | **Analysis** | Behavior scan, clustering and the other analyses. |
| 8 | **Comparisons** | Compare behavior between groups of recordings, such as drug on against drug off. |
| 9 | **Notes** | Shows or hides a box for anything you want to remember about the screen you are on. It saves by itself. Every page opens with its notes folded away, and the button reads **Notes ●** when the page has a note. |
| 10 | **Export…** | Writes this screen's data to a file. On the Overview: the whole experiment as one file, or the Recording information table as a CSV. |
| 11 | **Name** | Change it here, then click **Save**. |
| 12 | **Description** | Change it here, then click **Save**. |
| 13 | **Export experiment…** | Packs the whole experiment into one archive file, to back it up or move it to another computer. You choose whether to include the videos. It runs in the background, with a bar and the time left, and stays listed under **Active processes** until it is done. |
| 14 | **Save** | Saves a changed name or description. |
| 15 | **Open →** | Opens that section. The text beside each one counts what is in it. |
| 16 | **Delete experiment** | Deletes the experiment and everything in its folder, after asking. It cannot be undone. Videos you referenced in place stay where they are. |

## Add videos as recordings

**Use this when** you have videos to bring into an experiment. Each video becomes one
recording.<br>
**Where:** an experiment › **Recordings** › **Add recordings**

**What you need:** your videos, one animal in each. A few minutes of video is enough to try
it. Common formats such as `.mp4` and `.avi` work. For a view from above, the whole floor of
the arena in the picture; for a side view, the whole animal in the picture, from the side.

1. Open the experiment, and click **Recordings** in the list on the left.
2. Click **Add recordings**.
3. Click **Add videos** and choose your video files. To choose several, hold ++ctrl++
   (++cmd++ on a Mac) and click each one.
4. Click **Open**. Each video becomes one row, named after its file.
5. Optional: double-click a name under **Recording name** to change it to something you will
   recognize. Each name must be different.
6. Leave **Reference the video in place** unticked, unless your videos are too large to copy
   (see [Copy or reference the video](#copy-or-reference-the-video)).
7. Click **Create**. The dialog closes and the videos import in the background.

![The Add recordings dialog with three rows, box1 to box3, each with its video file, and the Create button highlighted.](../assets/user-guides/single-animal/create/add-recordings.png)

| # | Control | What it does |
|---|---|---|
| 1 | **The table** | One row per recording. **Recording name** is yours to change; **Video file** is the video it imports. If the experiment already has [Recording information](#fill-in-recording-information) columns, each gets a column here too. Double-click a cell to type in it. |
| 2 | **Add videos** | Choose video files. Each becomes a row. |
| 3 | **Add empty recording** | A row with no video, for a recording whose video you add later. |
| 4 | **Remove selected** | Takes the selected rows out of the list. It deletes no files. |
| 5 | **Reference the video in place** | Use each video where it is instead of copying it (see [below](#copy-or-reference-the-video)). |
| 6 | **Create** | Makes the recordings and starts importing their videos. |
| 7 | **Cancel** | Closes the dialog without adding anything. |

**Check:** a bar at the bottom of the window shows which video is importing and how long is
left. When the import is done, each recording's **Status** says **ready**. Leave Detail open
until then: closing it stops the imports.

### Copy or reference the video

By default Detail **copies** each video into the experiment folder. The experiment then has
everything it needs, and you can move or delete the original. It needs as much free space as
the videos take.

**Reference the video in place** uses each video where it is, without a copy. Use it for large
libraries you cannot duplicate, such as hours of video on a network drive. The videos must then
stay where they are: if one moves, its recording says so, and **Locate video** on the
recording's page points it at the new place.

### Names and ids

A recording's **name** is yours to choose and change. Detail also gives each recording an
**id**, such as `recording_000`, which never changes. You can rename a recording later on its
own page.

### Previews

After the import, Detail also makes small copies of each video in the background, for the clip
previews in [Scan for behaviors](behavior-scan.md) and [Cluster behaviors](clustering.md). A second bar at
the bottom of the window, **Previews**, shows how far it has got. You can carry on while it
works.

### If adding recordings doesn't work

- **"These names are already used":** another recording in the experiment has that name.
  Change the name in that row.
- **"Video not found":** the file moved after you chose it. Remove the row with **Remove
  selected**, then add the video again.
- **A recording's status stays on importing:** the import is still going. The bar at the
  bottom of the window shows its progress. Large videos, and videos on a network drive, take
  longer.
- **A recording's status says cancelled or failed:** Detail, or the `detail` command importing
  it, was closed or shut down while it imported. An import cannot carry on where it stopped: double-click the recording to open its
  page, click **Delete recording** at the bottom, then add the video again with **Add
  recordings**. An import still going in another window or terminal is left alone.

### The Recordings page

![The Recordings page of the empty experiment, with the Add recordings button highlighted.](../assets/user-guides/single-animal/create/recordings-empty.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Add recordings** | Adds recordings from video files. This section. |
| 2 | **Import bundle** | Adds many recordings at once, with their information and extra data files, from a folder prepared for it. See [Add many recordings from a manifest](#add-many-recordings-from-a-manifest). |
| 3 | **Import behavior labels** | Brings in behavior you scored by hand, such as BORIS exports, for many recordings at once. |
| 4 | **Cancel imports** | Stops video imports that are still running. It is grayed out when nothing is importing. |

Once recordings are added, the page lists them:

![The Recordings page with box1, box2 and box3, each ready.](../assets/user-guides/single-animal/create/recordings-added.png)

| # | Control | What it does |
|---|---|---|
| 1 | **The recordings table** | One row per recording. **Status** says whether its video has finished importing (**ready**). **Source** is where the video came from. **Parts** is how many video files the recording has. **Streams** counts other data lined up with the video, such as operant-box events. **Field of view** and **Detections** fill in as you [configure](set-up-a-recording.md) and [track](detect-and-track.md) each recording. Double-click a row to open that recording's page. |

## Fill in Recording information

**Use this when** you want to record what you know about each recording, such as its box,
animal, dose or date, so you can group, filter or compare by it later.<br>
**Where:** an experiment › **Recording information** › **Edit**

1. Click **Recording information** in the list on the left. It is a table with one row per
   recording.
2. Click **Edit**.
3. Click **Add column**, type the column's name, and click **OK**. Do this once for each
   column.
4. Double-click each cell and type its value.
5. Click **Save**.

![The Recording information table while editing: the three recordings with columns box (1 to 3), drug (on, off, on), animal (17, 18, 19), date and session, with the Add column and Save buttons highlighted.](../assets/user-guides/single-animal/create/recording-information.png)

| # | Control | What it does |
|---|---|---|
| 1 | **The table** | Double-click a cell to change it. You can copy and paste cells, including from a spreadsheet. **recording_id** and **file** are filled in by Detail. Your columns follow. The tick-box columns after them fill in by themselves as you work on each recording. |
| 2 | **Save** | Saves every change you made since **Edit**. |
| 3 | **Cancel** | Throws away every change you made since **Edit**. |
| 4 | **Add column** | Adds a column. It asks for the name. |
| 5 | **Delete column** | Removes a column and its values. It asks which one. |

**Check:** after **Save**, the table shows your columns and values, and the **Edit** button is
back.

### Which columns to add

Give every piece of information about your recordings its own column, whatever you might want
to group, filter or compare by later. For example:

| Column | Example values |
|--------|----------------|
| `box` | which camera, box or rig filmed it: `1`, `2`, `3` |
| `animal` | `M17`, `M18` |
| `sex` | `male`, `female` |
| `drug` | `on`, `off` |
| `dose` | `0`, `10`, `30` |
| `date` | `2024-11-11` |
| `session` or `trial` | `1`, `2`, `3` |
| `group` | `control`, `treated` |

Information that is not in a column cannot be used to compare groups, so add it now even if you
are not sure you will need it.

### Many recordings

Copy the values from a spreadsheet and paste them into the table while editing, or use
**Import CSV**. **Export CSV** writes a table to fill in, with one row per recording.

### Changing it later

Click **Edit** again to add a column, fix a value or fill in one you skipped, then **Save**.

Each recording's own page has the same information: click the recording under **Recordings**
in the list on the left, and its **Recording information** section shows one box per column,
with **Add column** and **Save metadata**. A column added there appears on every recording,
empty on the others until you fill it in.

### What uses these columns

Detail uses them later: to compare groups, such as drug on against drug off, and to narrow
what you look at in [Cluster behaviors](clustering.md). The tick-box columns on the right fill in by
themselves as you work on each recording, so you can see at a glance how far each one has got.

### The table after saving

![The Recording information table after saving: the three recordings with their box, drug, animal, date and session, and the Edit button highlighted.](../assets/user-guides/single-animal/create/recording-information-view.png)

| # | Control | What it does |
|---|---|---|
| 1 | **The table** | One row per recording. Double-click a row to open that recording's page. |
| 2 | **Edit** | Lets you change the table. Nothing is saved until you click **Save**. |
| 3 | **Import CSV** | Fills in the table from a spreadsheet saved as CSV, matching rows by recording id, name or video file name. A column the table does not have yet is added. |
| 4 | **Export CSV** | Saves the table as a CSV, to fill in in a spreadsheet and import back. |

## Add a recording in several files

**Use this when** the camera saved one session as several video files, one after another. Keep
them as **one recording with several parts**, not as separate recordings: Detail then plays and
analyzes them as one video, on one clock.<br>
**Where:** a recording › **Add video part**

1. Add the session's **first** file as a recording ([Add videos as
   recordings](#add-videos-as-recordings)), and wait until its **Status** says **ready**.
2. Open the recording: **Recordings** in the list on the left, then double-click its row.
3. Click **Add video part**.
4. Click **Browse** and choose the next file.
5. Click **Add part**. Do steps 3 to 5 once for each remaining file, in the order they were
   filmed.

![A recording's page with two video parts listed under Video parts, and the Add video part button highlighted.](../assets/user-guides/single-animal/create/add-video-part.png)

**Check:** the recording's page lists every part under **Video parts**, in the order they were
filmed, and the heading counts them, such as **Video parts (2)**.

### If the parts are in the wrong order

Choose one and click **Move up** or **Move down**. Set the order before you go on. Once the
recording has a run, such as a detection run, the order is fixed, because the run's results are
tied to it.

### Parts must match

Every part of a recording must have the same picture size and the same frame rate, which is the
case for files one camera saved in one session. Detail refuses a part that differs, before it
copies anything. A frame rate within 1% counts as the same: a phone or webcam saves each file
at a slightly different average rate.

### The rest of the recording's page

The rest of the recording's page is described in [Configure a
recording](set-up-a-recording.md#the-recordings-page), under *The recording's page*.

## Add many recordings from a manifest

**Use this when** an experiment is too large to add one dialog at a time. You list every
recording in one text file, called a **manifest**, and import them together: their videos,
their Recording information, and their streams.<br>
**Where:** an experiment › **Recordings** › **Import bundle**

1. Put the videos in one folder. This folder is the **bundle**.
2. In the same folder, make a text file named:

    ```
    manifest.yaml
    ```

3. In it, list the recordings. This one makes two recordings, the first in two parts:

    ```yaml
    recordings:
      - id: cage_a
        video:
          - cage_a_morning.mp4
          - cage_a_afternoon.mp4
        metadata:
          animal: 17
          dose: 10
      - id: cage_b
        video: [cage_b.mp4]
        metadata:
          animal: 18
          dose: 0
    ```

4. In Detail, click **Recordings** in the list on the left, then **Import bundle**.
5. Choose the bundle folder.
6. Detail checks the whole manifest, then asks **Import 2 recording(s) from this bundle?**
   Click **Yes**. The videos import in the background, as with [Add
   recordings](#add-videos-as-recordings).

![The Recordings page with the Import bundle button highlighted.](../assets/user-guides/single-animal/create/import-bundle.png)

**Check:** every recording in the manifest is listed, and its **Status** says **ready** when
its import is done. Each `metadata` entry is a column on **Recording information**.

### What the manifest takes

The file names in the manifest are looked for inside the bundle folder. `metadata` takes any
names you like: each becomes a column of [Recording information](#fill-in-recording-information).
A recording can also list its streams ([Add a stream](set-up-a-recording.md#add-a-stream)).

Every field the manifest takes is in the [Manifest reference](../reference/manifest.md).
The same import can be run from a terminal: see [Bulk importing
recordings](../cli.md#bulk-importing-recordings).

### If the manifest import doesn't work

Detail checks the whole manifest before it creates anything. If it finds a problem it lists
every one in a window titled **Import bundle** and imports nothing, so you can fix the file and
try again. The usual problems:

- **A file is missing:** a name in the manifest does not match a file in the folder. Check the
  spelling, and upper and lower case.
- **An id is already used:** a recording in the experiment has that id or that name, or the
  manifest lists it twice. A recording's name starts as its id, so the two cannot be the same.
  Change the id in the manifest, or rename the recording that has the name. Ids that differ only
  in capitals, such as `cage_a` and `Cage_A`, count as the same.
- **A recording in the experiment can't be read:** the message names its `recording.yaml`. Its
  name is in that file, so Detail cannot tell whether an id is free. Repair or delete that
  recording first.
- **Parts disagree:** the parts of one recording have different picture sizes or frame rates,
  so they are not one session from one camera.
