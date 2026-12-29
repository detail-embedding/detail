# Scan for behaviors

Using pose embeddings, scan for behaviors of interest across your experiment from just a few
example clips. The matches you keep count as the behavior, for comparison or export.
{ .lead }

<div class="step-strip" markdown>

1. [Run a behavior scan](#run-a-behavior-scan)
2. [Mark example clips](#mark-example-clips)
3. [Choose the cutoff](#choose-the-cutoff)
4. [Audit a scan's matches](#audit-a-scans-matches)

</div>

Also here: [add non-examples](#add-non-examples) ·
[browse a scan's matches](#browse-a-scans-matches)
{ .step-also }

!!! note "The examples and cutoffs in the pictures are ours"
    The example clips in the pictures were picked by eye, and their cutoffs (0.5 for both
    behaviors) were chosen by looking at matches either side of the line. They show how the steps
    work. They have not been checked against careful scoring or audited, so the numbers shown are
    not findings about these mice.

## Run a behavior scan

**Use this when** you can name a behavior, such as rearing or grooming, and want to find it in
every video from a few example clips.<br>
**Where:** **Analysis** › **New analysis** › **Module:** **Behavior scan**

You need an embedding of the recordings first: [Run an embedding](embedding.md#run-an-embedding).

1. Click **Analysis** in the list on the left, then **New analysis**.
2. In **Module**, choose **Behavior scan**.
3. Tick the recordings to search, or click **Select all**.
4. In **Embed run**, choose the embedding to search.
5. Click **Mark examples…** and [mark each behavior's clips](#mark-example-clips).
6. Click **Run**.

![The Launch an analysis run dialog for a behavior scan: module Behavior scan, all three recordings ticked, the embed run run_005, subject 0, the Behaviors table with rearing (4 examples) and grooming (3 examples), and Mark examples highlighted. Numbered markers sit on every control.](../assets/user-guides/single-animal/behavior-scan/launch-behavior-scan.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Module** | What to run, here **Behavior scan**. |
| 2 | **Scrollbar** | Scrolls the dialog. |
| 3 | **Start from** | Fills the form from a previous run's settings, examples included. |
| 4 | **Recordings** | The recordings to search. They must all be in the embed run. |
| 5 | **Select all** | Ticks every recording. |
| 6 | **Clear** | Unticks them. |
| 7 | **Embed run** | Which embedding to search. |
| 8 | **Subject** | Which tracked animal to search. One animal is **0**. |
| 9 | **Behaviors** | Each behavior's name, how many example and non-example clips it has, how they spread over recordings and animals, and their total time. Empty until you mark examples. |
| 10 | **Mark examples…** | Opens the video to mark each behavior's clips ([Mark example clips](#mark-example-clips)). |
| 11 | **Min match length** | The shortest match to return, in seconds. **off** returns every length. |
| 12 | **Smoothing** | How much the score is smoothed over time before matches are formed, as a share of the example clips' length. Higher joins brief matches into one. |
| 13 | **Extent fraction** | Where a match ends: it grows out from its best frame while the score stays above this share of the best. Lower gives longer matches. |
| 14 | **Max duration** | The longest match, as a multiple of the example clips' length. |
| 15 | **Advanced Settings** | Opens more settings ([below](#advanced-settings)). |
| 16 | **Run** | Starts the scan. |
| 17 | **Cancel** | Closes the dialog without starting anything. |
| 18 | **?** | A short explanation of the setting beside it. |

A line under the table, when there is one, is advice, not an error: for example, that
a clip is under 2 seconds, since longer clips give a steadier result.

**Check:** the run's page opens, with **Calibrate ›**, **Audit ›**, **Browse ›** and
**Measures ›** under **Results**. Its **Status** stays **open**: a behavior scan is finished
only when you say so, after [choosing the cutoffs](#choose-the-cutoff).

### How a behavior scan works

A **behavior scan** finds a behavior you can already name in every video. You show it a few
**example clips** of each behavior. It then looks through every frame of every recording for
stretches whose embedding is like your examples, and gives each a **confidence** from 0 to 1.
You choose a **cutoff**: matches above it count as the behavior. Detail then counts bouts,
time spent and so on, per recording.

No model is trained. A scan takes seconds, and changing the cutoff afterwards costs nothing:
the scan is not run again.

### Advanced Settings

![The behavior scan dialog's Advanced Settings: method soft_knn, neighbours 20, temperature 0.07, and trajectory split gap auto. Numbered markers sit on each setting.](../assets/user-guides/single-animal/behavior-scan/launch-behavior-scan-advanced.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Method** | How frames are scored. **soft_knn** compares each frame with its 20 closest frames among your examples and a random sample of the rest. Leave it. |
| 2 | **Neighbours (k)** | How many of those closest frames vote on each frame's score. |
| 3 | **Temperature** | Lower lets the very closest frames count for more. |
| 4 | **Trajectory split gap** | A break in tracking longer than this splits a recording into separate stretches, and an example clip has to sit inside one. **auto** is about 4 frames. |

### The Analysis page

![The experiment's Analysis page with three analysis runs listed, and the New analysis button highlighted. Numbered markers sit on every control.](../assets/user-guides/single-animal/behavior-scan/analysis-page.png)

| # | Control | What it does |
|---|---|---|
| 1 | **New analysis** | Starts a behavior scan, a clustering, or another analysis. |
| 2 | **The runs** | Every analysis in the experiment, with its module, recordings and status. Double-click a row, or click **›**, to open it. A behavior scan's status stays **open** while you are still choosing its cutoffs. |

### The run's page

![The behavior scan's page: an_02, module query, status open, the three recordings, and under Results the four cards Calibrate, Audit, Browse and Measures, then Open output folder, Delete analysis and Start new analysis. Numbered markers sit on every control.](../assets/user-guides/single-animal/behavior-scan/scan-run.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Calibrate ›** | Choose each behavior's cutoff ([Choose the cutoff](#choose-the-cutoff)). It says how many behaviors the scan has. |
| 2 | **Audit ›** | Measure how often a kept match is really the behavior ([Audit a scan's matches](#audit-a-scans-matches)). |
| 3 | **Browse ›** | Look through every kept match ([Browse a scan's matches](#browse-a-scans-matches)). |
| 4 | **Measures ›** | Bouts, rate and time, per recording ([Read the measures](compare-groups.md#read-the-measures)). |
| 5 | **Open output folder** | Opens the folder that holds the run's files. |
| 6 | **Delete analysis** | Deletes the run and its files, after asking. |
| 7 | **Start new analysis** | Opens **New analysis** again. |

Click a card to open it: it fills the window. At its top, **Behavior** picks the behavior to
work on, and under it are the four views as tabs, to switch between them. To go back to the
run's page, click its id in the line at the top of the window.

## Mark example clips

**Use this when** you start a behavior scan and need to show it what each behavior looks
like.<br>
**Where:** **Analysis** › **New analysis** › **Behavior scan** › **Mark examples…**

1. In the **Launch an analysis run** dialog, click **Mark examples…**. The **Mark examples**
   window opens on the first recording.
2. Under the video, type the behavior's name, such as `rearing`, and press ++enter++ (or click
   **Add behavior**). The box then says **Annotating:** and the name. Until a behavior has a
   name, **Mark start** and **Mark end** are grayed.
3. Find a clear example in the video: play it, or drag the slider.
4. At the first frame of the behavior, click **Mark start**. At the last, click **Mark end**.
5. Mark two or three more, from **other recordings** if you can: choose them in
   **Recording** at the top left.
6. Click **Add** on the right for the next behavior, and do the same.
7. When every behavior has a tick in **Examples**, click **Use these clips**.

**Check:** each clip appears in the list on the right, and as a colored mark on the slider.
After **Use these clips**, the dialog's **Behaviors** table lists each behavior with its
clips. **Use these clips** stays grayed until at least one behavior has an example, and the
line above it says what is missing.

### Choosing examples

The scan can only find what your clips show it, so the clips you choose matter more than any
setting. An **example** is a clip of the behavior. The scan scores every other frame by how
much it looks like your example frames, so:

- **Three or more per behavior, each 2 seconds or longer.** One works, but more and longer
  clips steady the result. The **Examples** column shows a bar that turns into a tick at
  three.
- **From several recordings, animals and groups.** Clips all from one animal teach the scan
  that animal as much as the behavior. Choose a column such as **drug** in **Balance samples
  across**, and the line under it names what is missing, such as no example from one group.
- **The behavior and nothing else.** Mark start where the behavior starts and end where it
  ends: the frames either side, the animal walking up to the wall, say, teach the scan
  something else.
- **The whole range of the behavior.** A rear against the wall and a rear in the open, a
  short groom and a long one. Clips that are all alike find only that one version.

To make the scan stricter, also mark clips of what the behavior is not:
[Add non-examples](#add-non-examples).

### The Mark examples window

![The Mark examples window: box3 with the mouse outlined, the slider with the clips marked on it, the behaviors rearing with 4 examples and grooming with 3, each ticked, and the list of the seven clips with their times and recordings. Numbered markers sit on every control.](../assets/user-guides/single-animal/behavior-scan/mark-examples.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Recording** | Which recording to show, and how many clips it has already. |
| 2 | **Track** | Which tracked animal. One animal is track **0**. |
| 3 | **Behaviors** | The behaviors, with a bar toward three examples that turns into a tick at three, and how many recordings and animals they come from. Click one to mark clips for it. |
| 4 | **Add** | Adds a behavior. |
| 5 | **Rename** | Renames the chosen behavior. |
| 6 | **Remove** | Removes the chosen behavior and its clips. |
| 7 | **Balance samples across** | Pick a Recording information column, such as **drug**, and the line under it names the first gap: for example, every clip from one recording, or none from one value of the column. |
| 8 | **Clips** | Every clip you have marked, with its behavior, kind, time and recording. Click one to go to it. |
| 9 | **The slider** | Moves through the video. Marked clips are drawn on it in their behavior's color. The **tracked** strip under it shades where the animal was tracked. |
| 10 | **Play** | Plays the video. |
| 11 | **Speed** | How fast **Play** plays. |
| 12 | **Prev frame** | Steps one frame back. |
| 13 | **Next frame** | Steps one frame forward. |
| 14 | **Masks** | Tints the tracked animal's outline on the video. Untick it to play faster. |
| 15 | **Frame number** | The frame shown. Type a number and press ++enter++ to go there. |
| 16 | **example** | The next clip marked is an example of the behavior. |
| 17 | **non-example** | The next clip marked is something that is **not** the behavior but looks like it. Optional; it makes the scan stricter ([Add non-examples](#add-non-examples)). |
| 18 | **Mark start** | The clip starts at this frame. A tick on the slider marks the start until you mark the end. |
| 19 | **Mark end** | The clip ends at this frame. |
| 20 | **Delete clip** | Removes the chosen clip. The ++delete++ key does the same. |
| 21 | **Use these clips** | Closes the window and fills the **Behaviors** table. Grayed until at least one behavior has an example. |
| 22 | **Cancel** | Closes the window and forgets every change made in it. |

## Add non-examples

**Use this when** a behavior scan keeps matches that look like the behavior but are not, or
you expect it to confuse two behaviors.<br>
**Where:** **Analysis** › **New analysis** › **Behavior scan** › **Mark examples…** ›
**non-example**

A **non-example** is a clip of something that is **not** the behavior but looks like it: the
mistakes you expect the scan to make.

1. Click **Analysis**, then **New analysis**, and choose **Behavior scan** in **Module**.
2. To build on an earlier scan, choose it in **Start from**. Its examples come with it.
3. Click **Mark examples…**, then click the behavior under **Behaviors**.
4. Under the video, choose **non-example**.
5. At the first frame of a look-alike, click **Mark start**. At the last, click **Mark end**.
   Mark a few.
6. Click **Use these clips**.
7. Click **Run** to scan again.

**Check:** a non-example is drawn as an outline on the slider rather than filled, and the
dialog's **Behaviors** table counts it beside the examples.

### How non-examples work

The scan compares every frame with your examples and with a random sample of the rest of
the video. Non-examples are added to that sample, labeled as not the behavior, so the scan
learns where the line between the two lies.

### Choosing non-examples

Choose them for exactly the confusions that matter:

- **The look-alike behavior.** From above, a mouse rearing and a mouse grooming are both a
  small, round outline. Mark grooming clips as non-examples of rearing, and rearing clips as
  non-examples of grooming.
- **The near miss.** The animal pausing at the wall without rearing; sitting still without
  grooming.
- **After a first scan,** the wrong matches you find in
  [Browse](#browse-a-scans-matches). Mark a few of them as non-examples and run the scan
  again: that is the quickest way to make it stricter where it was wrong.

Non-examples are optional, and a few well-chosen ones do more than many random ones. A side
camera tells some look-alikes apart with no non-examples at all (see [Work with a side-view
or isometric recording](keypoints.md#work-with-a-side-view-or-isometric-recording)).

## Choose the cutoff

**Use this when** a behavior scan has run, and before you read its measures: the cutoff
decides which matches count as the behavior.<br>
**Where:** **Analysis** › the scan's run › **Calibrate**

Every match is in a grid, most confident first. The grid opens paused, on each match's
first picture: press **Play** to play them all at once. The cutoff is a dashed line
across the grid, labeled with how many are kept and dropped: the clips above it are kept,
the ones below it dropped. Scroll past the line and a bar over the grid says the clips in view
are dropped, with **↑ Back to the cutoff**. The first clips are usually your own examples,
which the scan finds too; they are tagged *your example*.

1. Open the scan: on **Analysis**, double-click its row, then click **Calibrate ›**. Choose
   the behavior under **Behavior**.
2. Watch the last clips before the line, the least confident ones kept. Are they the
   behavior?
3. Watch the first clips after it, the most confident ones dropped. Are they?
4. If the kept clips near the line are wrong, move the cutoff up: drag the line on the
   curve, move the slider, or **click the clip** you want to be the last one kept. If the
   dropped clips are right, move it down. The grid and every count follow as you move it.
5. Click **Keep clips from … up**. Moving the cutoff only shows what it would keep; this
   button saves it.
6. Do the same for each behavior, chosen under **Behavior**.

**Check:** the amber **⚠ Not saved** band above the curve is gone, and the line reads
**✓** with the behavior's name and its saved cutoff. Until you save, Audit, Browse and
Measures say so too, and still use the saved cutoff.

### Why you choose it

The scan does not decide what is the behavior. It gives every stretch of every video a
**confidence**, from 0 to 1, of how much it looks like your examples, and it keeps them all.
The **cutoff** is where you draw the line: matches above it count as the behavior, and
everything reported after it, bouts, time and rate, is counted from them.

There is no right cutoff that Detail could choose for you. A confidence says how alike two
stretches look, not whether the animal is doing the behavior, and how alike is alike enough
depends on the behavior, the camera and your examples. Too low a cutoff counts things that
are not the behavior; too high, and real bouts are missed. Only you can tell which, by
watching the clips either side of the line: the matches where the scan is least sure, and
putting the line where they stop being the behavior.

Moving the cutoff costs nothing: the scan is not run again, so you can try several. One
cutoff applies to every recording in the scan, which is what keeps them comparable, so
choose it before reading the measures, and report it with them: it is part of the result.

### Where the kept matches fall

**Browse** draws an ethogram of where in each video the kept matches fall, and **Measures**
draws where in the box each one happened. A cutoff that keeps a behavior only in the first
minute of every video, or only in one corner of one box, is worth a second look.

### If it doesn't work

- **No cutoff keeps the behavior without also keeping something else:** the examples are
  too like the other behavior. [Add non-examples](#add-non-examples) of what is being
  wrongly kept, and run the scan again.
- **One recording keeps far fewer matches than the rest:** its lighting or camera may
  differ. Mark an example from that recording and run again.

### The Calibrate view

![The Calibrate view for rearing: the line saying the cutoff 0.5 is saved and keeps 59 of 360 clips; the curve of clips kept at each cutoff, with 0.5 marked; the cutoff slider and the clips kept per recording; and under them the grid of clips, most confident first, each outlined, the first few tagged your example. Numbered markers sit on every control.](../assets/user-guides/single-animal/behavior-scan/calibrate.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Behavior** | Which behavior's cutoff to choose. Each behavior has its own. |
| 2 | **Keep clips from … up** | Saves the cutoff on screen. Grayed out while the shown cutoff is the saved one. |
| 3 | **Cutoff** | The cutoff, to type in. Beside it, how many matches it keeps. |
| 4 | **Cutoff slider** | Moves the cutoff. The curve's line, the grid's dashed line and the counts follow. |
| 5 | **Show ▾** | What the clips show. |
| 6 | **Size** | How big the clips are. |
| 7 | **Export ▾** | Saves the clips: as one video, as a GIF, as one file per clip, or as a list. |
| 8 | **Scrollbar** | Scrolls the grid. Scrolled past the dashed line, a bar over the grid says the clips in view are dropped, with **↑ Back to the cutoff**. |
| 9 | **Finish** | Says you are done with the run ([Finish a behavior scan or clustering](compare-groups.md#finish-a-behavior-scan-or-clustering)). It can be reopened. Grayed out until every behavior has a cutoff. |
| 10 | **Reopen** | Opens a finished run again, to change a cutoff. Grayed out while the run is open. |

The line at the top says whether the cutoff is saved, and how many clips it keeps. The curve
shows how many matches would be kept at every cutoff: left is loose, right is strict. **Kept
per recording** beside it shows how many each recording keeps. Click a clip in the grid to
move the cutoff to it, or double-click one to open it in its own window.

Where in each box the kept matches happened (**Locations**), and how they compare with the
rest of the recording (**Interpretation**), are in the **Measures** view.

## Browse a scan's matches

**Use this when** a behavior has a cutoff and you want to look through every match it
keeps.<br>
**Where:** **Analysis** › the scan's run › **Browse**

**Browse** shows every match each behavior's cutoff keeps: an ethogram across the top, one
row per recording, each behavior in its own color and pattern, keyed by the swatch beside its
name under **Behaviors**, and below it the list of matches by recording and time, beside a
player that opens on the first one.

1. Open the scan: on **Analysis**, double-click its row, then click **Browse ›**.
2. To narrow the ethogram and the list, untick behaviors, recordings or a metadata group on
   the left.
3. Click a mark on the ethogram, or a row in the list, to play it.
4. Read the list in order, playing each match.

**Check:** the player plays the match you clicked. A mistake the scan makes again and again,
such as a mouse leaning on one wall counted as rearing, stands out in a list. Mark a few as
[non-examples](#add-non-examples) and run the scan again.

### The Browse view

![The Browse view for rearing at cutoff 0.5: 113 kept matches of both behaviors; the behaviors, recordings and metadata filters on the left; the ethogram of the three recordings across the top; the list of matches with behavior, recording, start, duration and confidence; and the player beside it on the first one. Numbered markers sit on every control.](../assets/user-guides/single-animal/behavior-scan/browse.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Behavior** | Which behavior's cutoff is shown. |
| 2 | **Clear filters** | Ticks every behavior, recording and group again. |
| 3 | **Ethogram** | Folds the ethogram away or opens it again: one row per recording, each kept match marked in its behavior's color. Click a mark to play it; scroll over it to zoom. |
| 4 | **Behaviors** | Each behavior, with its matches and time. Untick one to leave it out. |
| 5 | **Search recordings** | Narrows the recordings below to those whose name has the text. |
| 6 | **Recordings** | Untick a recording to leave it out. |
| 7 | **The matches** | Every kept match, with its behavior, recording, start, duration and confidence. Click a heading to sort by it; click a row to play it. |
| 8 | **Metadata** | Shows one group of recordings, such as one drug, or **Any group**. |
| 9 | **The slider** | Moves through the match playing. |
| 10 | **Play** | Plays the match. |
| 11 | **Speed** | How fast **Play** plays. |
| 12 | **Prev frame** | Steps one frame back. |
| 13 | **Next frame** | Steps one frame forward. |
| 14 | **Export video…** | Saves the match as a video file. |
| 15 | **Context** | Plays a few seconds either side too. **off** plays the match alone. |
| 16 | **Masks** | Tints the animal's outline. |
| 17 | **Frame number** | The frame shown. |
| 18 | **Export … selected** | Saves the matches selected in the list. |
| 19 | **Export all …** | Saves every match in the list. |
| 20 | **Finish** | Says you are done with the run ([Finish a behavior scan or clustering](compare-groups.md#finish-a-behavior-scan-or-clustering)). It can be reopened. Grayed out until every behavior has a cutoff. |
| 21 | **Reopen** | Opens a finished run again, to change a cutoff. Grayed out while the run is open. |

## Audit a scan's matches

**Use this when** a behavior has a cutoff and you want a number for how often its kept
matches are really the behavior: the **precision**.<br>
**Where:** **Analysis** › the scan's run › **Audit**

You watch **every match the cutoff keeps**, one recording at a time, and take out the ones
that are not the behavior. Audit needs a cutoff: until a behavior has one, Audit shows only
that it has no cutoff yet, and a **Go to Calibrate** button.

1. Open the scan: on **Analysis**, double-click its row, then click **Audit ›**.
2. Click a recording in the list on the left. Its matches are side by side, in a random
   order and **without** their confidence. Press **Play** to play them.
3. **Click a match that is not the behavior** to take it out. Drag across several, or hold
   ++shift++, to take out a run of them. ++ctrl+z++ undoes.
4. When you have scrolled to the last match, click **✓ Finish review**.
5. Do the same for each recording.

**Check:** each reviewed recording shows its precision, such as **88% · 7 of 8 are rearing ·
1 removed**. The behavior's precision appears above the list once every recording is
reviewed.

### Why audit

The cutoff you chose by eye is a judgment. The review is what turns it into a figure you can
report: "of the matches kept, 88% were rearing", counted over every match rather than
estimated from a sample. It does not say how many rearing bouts the scan **missed**; that
needs the behavior scored by hand through the whole video.

### What taking a match out changes

A match you take out leaves the behavior's matches: **Browse**, the measures and every export
leave it out. Raise the cutoff afterwards and the review still stands; lower it and the new
matches are not reviewed yet, so the recording says how far down it was reviewed until you
review it again.

### The Audit view

![The Audit view for rearing before any review: no recordings reviewed yet at the cutoff 0.50, each recording listed with its clips and not reviewed, and the grid empty until a recording is chosen. Numbered markers sit on every control.](../assets/user-guides/single-animal/behavior-scan/audit.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Behavior** | Which behavior to review. |
| 2 | **Recordings** | Every recording, with how many clips the cutoff keeps in it and whether it is reviewed, with its precision once it is. Click one to open its clips. |
| 3 | **✓ Finish review** | Says you have watched every clip of the open recording. Grayed out until you have scrolled to the last one. |
| 4 | **Undo (⌘Z)** | Puts back the last clip you took out. On Windows and Linux the key is ++ctrl+z++. |
| 5 | **Show ▾** | What the clips show. |
| 6 | **Export ▾** | Saves the clips: as one video, as a GIF, as one file per clip, or as a list. |
| 7 | **Size** | How big the clips are. |
| 8 | **Finish** | Says you are done with the run ([Finish a behavior scan or clustering](compare-groups.md#finish-a-behavior-scan-or-clustering)). |
| 9 | **Reopen** | Opens a finished run again. |

The line above the list says how many recordings are reviewed, and at which cutoff.

