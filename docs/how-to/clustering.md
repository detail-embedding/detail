# Cluster behaviors

Using pose embeddings, automatically generate clusters of behaviors in your experiment. Label
and audit the clusters that capture your behaviors of interest. Use your labeled behaviors for
comparison or export.
{ .lead }

<div class="step-strip" markdown>

1. [Run a behavior clustering](#run-a-behavior-clustering)
2. [Look through the cluster tree](#look-through-the-cluster-tree)
3. [Label clusters](#label-clusters)
4. [Audit a label](#audit-a-label)

</div>

Also here: [narrow clusters with filters](#narrow-clusters-with-filters) ·
[watch a cluster's clips](#watch-a-clusters-clips) ·
[save a cluster's clips](#save-a-clusters-clips) ·
[browse labeled bouts](#browse-labeled-bouts)
{ .step-also }

!!! note "The labels in the pictures are ours"
    The two labels in the pictures, **walking** and **staying in place**, were put on by looking
    at each cluster's clips quickly. They show how the steps work. They have not been checked
    against careful scoring or audited, so the numbers shown are not findings about these mice.

## Run a behavior clustering

**Use this when** you want Detail to find behaviors you have not named yet, grouped from the
embedding, so you can label the ones you recognize.<br>
**Where:** **Analysis** › **New analysis** › **Module:** **Behavior clustering**

You need an embedding of the recordings first: [Run an embedding](embedding.md#run-an-embedding).

1. Click **Analysis** in the list on the left, then **New analysis**.
2. In **Module**, choose **Behavior clustering**.
3. Tick the recordings to cluster together, or click **Select all**.
4. Under **Embedding run**, check that the embedding is ticked. With one embedding, it is
   ticked for you.
5. Leave **Method** at **codebook_viterbi**, the default, and its settings as they are. See
   [Which method](#which-method) for when to choose **dtw_finch** instead.
6. Click **Run**.

**Check:** the run's page opens, with **Interpret ›**, **Audit ›**, **Browse ›** and
**Measures ›** under **Results**. When its **Status** says **open**, it is ready to label.

### How clustering works

A [behavior scan](behavior-scan.md) finds behaviors you can already name.
**Clustering** finds the ones you have not named yet. Detail groups similar poses from the
embedding into prototype behaviors, labels every frame with one, and joins consecutive frames
with the same label into **bouts**. It builds the groups into a **tree**: the whole run at the
top, splitting into smaller and smaller groups, each a candidate behavior.
[Behavior clustering](../concepts.md#behavior-clustering) in Core concepts gives the steps.

You then look through the tree, watch each group's clips, and **label** the groups that are a
behavior you recognize. The labels are what the rest of Detail counts: how often, for how
long, in which recordings.

### Which method

| | **codebook_viterbi** (default) | **dtw_finch** |
|---|---|---|
| How | Groups a sample of each recording's frames into a codebook of poses, then labels every frame against it and joins the frames into bouts. | Cuts each recording into bouts where the posture changes, compares every pair of bouts, and groups them into a tree. |
| Time it takes | Grows in proportion to the video you cluster. | Grows with the square of the number of bouts, so a large study can take a long time. |
| Bout boundaries | Less exact: the right behavior, with a fuzzier start and end. | Slightly more exact. |
| Use it for | Most studies. | A short study where exact starts and ends matter most. |

Both find behaviors about equally well.

### The Launch an analysis run dialog

The picture shows the **dtw_finch** method and its settings. With **codebook_viterbi**, the
default, the form shows its own settings instead:

| Setting | What it does |
|---|---|
| **Window** | How much time, in seconds, is averaged into each frame's pose before grouping, which smooths out jitter. |
| **Share of each recording** | The percent of each recording's frames the codebook is built from, evenly spaced. Every recording is sampled at the same density. |
| **Codewords** | How many prototype behaviors the sample is grouped into. It sets the run's time: halving it takes roughly a quarter of the time. Lower it first if a run is slow. |
| **Minimum run** | The shortest bout, in seconds. Shorter runs of one label are dropped. |
| **Max tracking gap** (Advanced Settings) | A gap in the tracking longer than this ends a bout. |
| **Seed** (Advanced Settings) | The same seed on the same recordings gives the same result. |

![The Launch an analysis run dialog for a behavior clustering: module Behavior clustering, all three recordings ticked, the embedding ticked, track 0, the method dtw_finch with its detector, minimum bout length, DTW band and window. Numbered markers sit on every control.](../assets/user-guides/single-animal/clustering/launch-temporal_clustering.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Module** | What to run, here **Behavior clustering**. |
| 2 | **Start from** | Fills the form from a previous run's settings. |
| 3 | **Recordings** | The recordings to cluster together. Their bouts are grouped into one tree, so the same behavior gets the same group in every recording. |
| 4 | **Select all** | Ticks every recording. |
| 5 | **Clear** | Unticks them. |
| 6 | **Embedding run** | Which embedding to read, with how many of the ticked recordings it covers. |
| 7 | **Track** | Which tracked animal. One animal is **0**. |
| 8 | **Method** | How bouts are found and grouped: **codebook_viterbi** (the default) or **dtw_finch** ([Which method](#which-method)). The rows below are **dtw_finch**'s settings. |
| 9 | **Detector** | How the cuts between bouts are found. **binseg** is the default. |
| 10 | **Min bout length** | The shortest bout, in seconds. |
| 11 | **DTW band** | How far, in seconds, two bouts may be stretched against each other in time when they are compared, so a quick and a slow version of one movement still match. |
| 12 | **Window** | How much time, in seconds, is pooled into each step of a bout. |
| 13 | **Advanced Settings** | Opens more settings ([below](#advanced-settings)). |
| 14 | **Run** | Starts the clustering. |
| 15 | **Cancel** | Closes the dialog without starting anything. |
| 16 | **?** | A short explanation of the setting beside it. |

### Advanced Settings

These are **dtw_finch**'s advanced settings. Settings 1 to 9 are how each recording is cut into
bouts. Leave them as they are.

![The behavior clustering dialog's Advanced Settings: window pooling, window stride, binseg penalty, peak percentile, novelty window, abd smoothing, abd spacing, minimum cut spacing and maximum tracking gap under Segmentation, and Max bouts under Clustering. Numbered markers sit on each setting.](../assets/user-guides/single-animal/clustering/launch-temporal_clustering-advanced.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Window pooling** | How the frames in each window are combined. |
| 2 | **Window stride** | How many windows to step at a time. |
| 3 | **binseg penalty** | How readily a cut is made. Higher makes fewer, longer bouts. |
| 4 | **Peak percentile** | How sharp a change must be to count as a cut. |
| 5 | **Novelty window** | How much time either side of a moment is compared to find a change. |
| 6 | **abd smoothing** | How much the change signal is smoothed first. |
| 7 | **abd spacing** | How close two changes may be and still both count. |
| 8 | **Min cut spacing** | The closest two cuts may be, in seconds. |
| 9 | **Max tracking gap** | A gap in the tracking longer than this ends a bout. |
| 10 | **Max bouts** | The most bouts to compare. Comparing every pair of bouts takes time that grows with the square of their number, so a run on many long recordings can set this to bound it. The run then says what it left out. |

### The run's page

![The behavior clustering's page: an_03, with the four cards Interpret, Audit, Browse and Measures under Results, then Open output folder, Delete analysis and Start new analysis. Numbered markers sit on every control.](../assets/user-guides/single-animal/clustering/clustering-run.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Interpret ›** | The tree and its clips, where you label ([Look through the cluster tree](#look-through-the-cluster-tree)). It says how many labels the run has. |
| 2 | **Audit ›** | Watch every clip of a label and take out the wrong ones ([Audit a label](#audit-a-label)). |
| 3 | **Browse ›** | Every labeled bout, by recording ([Browse labeled bouts](#browse-labeled-bouts)). |
| 4 | **Measures ›** | Bouts, rate and time per label and recording ([Read the measures](compare-groups.md#read-the-measures)). |
| 5 | **Open output folder** | Opens the folder that holds the run's files. |
| 6 | **Delete analysis** | Deletes the run and its files, after asking. |
| 7 | **Start new analysis** | Opens **New analysis** again. |

Click a card to open it: it fills the window, with the four views as tabs along its top. To go
back to the run's page, click its id in the line at the top of the window.

## Look through the cluster tree

**Use this when** a behavior clustering has run, and you want to find the clusters that are
one behavior before you label them.<br>
**Where:** **Analysis** › the clustering's run › **Interpret**

**The tree** reads from the top down. The top block, **all**, is every bout. Each block below
splits its parent into two or more clusters, each marked with its number and its share of the
run's time. A wide block is a common behavior; a narrow one a rare one. **The montage** under
it shows the chosen cluster's clips side by side, the most typical first. It opens paused:
press **Play** to play them all at once, and hover over a clip to pause the others. It holds up
to 1,000 clips; **Show ▾** › **Clips shown** changes that.

1. Open the clustering: on **Analysis**, double-click its row, then click **Interpret ›**.
2. Start at the top. Click each block in the second row and watch its clips: is it one
   behavior, or a mix?
3. A mix splits further down. Click its children until each one looks like one behavior.
4. Stop going down when the children look the same as their parent: splitting further only
   divides one behavior in two.

**Check:** the label bar under the tree names the chosen cluster, with its clips, its total
time, and its share of the run, and the montage shows its clips. When a cluster is one
behavior, [label it](#label-clusters).

### Clips and bouts

Each clip is one bout: a stretch of video where the animal's posture changed in one way, from
a fraction of a second to a minute. The cluster's **time** is the sum of its bouts. A cluster
can hold few clips but much time, when its bouts are long.

### The Interpret view

The tree is at the top, the clips of the chosen cluster below it, and the
[filters](#narrow-clusters-with-filters) on the left.

![The Interpret view with cluster #20 chosen: the filters on the left, the tree at the top with #20 outlined, and under it the cluster's label bar, saying Behavior #20, not labeled, 38 clips, 2.2 min, 27.0% of the run, and its clips playing in a grid. Numbered markers sit on every control.](../assets/user-guides/single-animal/clustering/interpret.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Find behaviors** | Type a cluster's number, such as `20`, or a label, to go to it in the tree. |
| 2 | **Find** | Goes to it. ++enter++ does the same. |
| 3 | **−** | Zooms the tree out. |
| 4 | **+** | Zooms the tree in, to tell small clusters apart. Scrolling over the tree does the same. |
| 5 | **Whole tree** | Shows the whole tree again. |
| 6 | **The tree** | Every cluster, as a block under its parent. Click a block to choose it; right-click it for **Label…**, **Remove label**, **Open in window** and **Zoom to this**. Drag the dotted handle under the tree to give it more or less height. |
| 7 | **Most typical ▾** | The order of the clips: **Most typical** first, **Least typical** first, or **Random**. The least typical ones show where a cluster's edges are. |
| 8 | **Show ▾** | What the clips show: the video, the animal's outline, a trail of where the outline has been, the keypoints, **As recorded** or **Aligned** (head up from above; from the side, flipped to face right as the embedding saw them), and how much footage either side. |
| 9 | **Export ▾** | Saves the clips ([Save a cluster's clips](#save-a-clusters-clips)). |
| 10 | **Size** | How big the clips are. |
| 11 | **Label this behavior** | Type a label for the chosen cluster ([Label clusters](#label-clusters)). |
| 12 | **Label** | Puts the label typed beside it on the cluster. ++enter++ does the same. |
| 13 | **Remove** | Takes the chosen cluster's label off. |
| 14 | **Labels ▾** | The labels you have used, to put one on with a click, and to rename or merge labels. |
| 15 | **Undo (⌘Z)** | Undoes the last label change. On Windows and Linux the key is ++ctrl+z++. |
| 16 | **Open in window** | Opens the chosen cluster in a window of its own ([Watch a cluster's clips](#watch-a-clusters-clips)). |
| 17 | **Scrollbar** | Scrolls the clips. |
| 18 | **Finish** | Says you are done labeling. Grayed out, with the reason beside it, until a behavior is labeled. It can be reopened ([Finish a behavior scan or clustering](compare-groups.md#finish-a-behavior-scan-or-clustering)). |
| 19 | **Reopen** | Opens a finished run again, to change its labels. Grayed out while the run is open. |

## Narrow clusters with filters

**Use this when** you want to see which clusters come from one group of recordings, one part
of the session, or one part of the arena.<br>
**Where:** **Analysis** › the clustering's run › **Interpret** › **Filters**

The **Filters** on the left pick out some of the clips. Filters never hide anything: the tree
shades each block by how many of its clips match, and the montage draws the clips that do not
match in gray.

1. Open the clustering: on **Analysis**, double-click its row, then click **Interpret ›**.
2. In **Filters** on the left, click a section's name to open it.
3. Tick the values to keep, drag a box on **Location**, or drag the handles of **Time in
   session**.
4. Click blocks in the tree and compare **selected** with **run** beside the **Clips that
   match** bar.
5. To clear every filter, click **Reset all**.

In the picture, the **drug** section is open with **on** ticked, to see which clusters come
from drug-on recordings.

![The Interpret view with the drug filter set to on: the filters on the left highlighted, saying 92 of 122 clips match, with the drug section open and on ticked; the tree's blocks shaded by how many of their clips match; and the montage with the clips from drug-off recordings drawn in gray.](../assets/user-guides/single-animal/clustering/filters.png)

**Check:** **Clips that match** counts the clips the filters let through, of all of them; the
tree's blocks are shaded by how many of their clips match; and the clips that do not match are
gray.

### What the filters are

- **Clips that match**: how many clips the filters let through, of all of them. Beside the
  bar, **selected** is the chosen cluster's share that matches and **run** the whole run's;
  a cluster much above or below the run is one the filter picks out. **Reset all** clears
  every filter.
- **Location**: a map of where the animal was, over the whole field of view. Drag a box on
  it to keep clips from that part of the arena.
- **Time in session**: drag its two handles to keep clips from part of each recording,
  such as the first minute.
- **Video**: tick the recordings to keep.
- **One line per Recording information column**, such as **drug**: tick the values to keep.
  Columns with one value only are grayed out.

Click a section's name to open or fold it. The filter dock itself folds to a narrow strip
when you drag its edge to the left.

## Watch a cluster's clips

**Use this when** you want to look at one cluster closely, in a window of its own, or one clip
at full size.<br>
**Where:** **Analysis** › the clustering's run › **Interpret** › **Open in window**

1. Open the clustering: on **Analysis**, double-click its row, then click **Interpret ›**.
2. Click the cluster's block in the tree.
3. Click **Open in window**. The window holds the same label bar and clips as the Interpret
   view, for that cluster only.
4. Double-click a clip, in the window or on the Interpret view, to open it at full size in the
   **clip window**.
5. Click **◀ previous** and **next ▶** to step through the cluster's clips in the montage's
   order.

**Check:** the cluster window is numbered, and the same number marks its block in the tree.
Several can be open at once. The clip window plays the clip from the original video.

### The cluster window

![A cluster window for Behavior #20: the label bar with Most typical, Show, Size and Export, the label field with Label, Remove, Labels and Undo, and the grid of the cluster's clips. Numbered markers sit on every control.](../assets/user-guides/single-animal/clustering/cluster-window.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Most typical ▾** | The order of the clips. |
| 2 | **Show ▾** | What the clips show. |
| 3 | **Export ▾** | Saves the clips ([Save a cluster's clips](#save-a-clusters-clips)). |
| 4 | **Size** | How big the clips are. |
| 5 | **Label this behavior** | Type a label for this cluster ([Label clusters](#label-clusters)). |
| 6 | **Label** | Puts the label on. |
| 7 | **Remove** | Takes the label off. |
| 8 | **Labels ▾** | The labels you have used. |
| 9 | **Undo (⌘Z)** | Undoes the last label change. |
| 10 | **Scrollbar** | Scrolls the clips. |
| 11 | **Close** | Closes the window. |

### The clip window

The line at the top says which clip this is: its recording, its length, where it starts, and
its place in the order.

![The clip window: clip 1 of 38 of cluster #20, a mouse in box2 with its outline drawn, with the advanced view showing the outline and keypoints on their own beside it and the speed, area, length, bend and turning traces under the video. Numbered markers sit on every control.](../assets/user-guides/single-animal/clustering/clip-window.png)

| # | Control | What it does |
|---|---|---|
| 1 | **◀ previous** | The clip before, in the montage's order. |
| 2 | **next ▶** | The clip after. |
| 3 | **Advanced view** | Shows the outline and the keypoints on their own beside the video, and traces of the animal's speed, size, length, bend and turning under it. |
| 4 | **Blind mode** | Hides which cluster and recording the clip is from, to judge it without knowing. |
| 5 | **As recorded** | **As recorded** plays the video as filmed; **Aligned** turns it so the head points up. A side view (an embedding aligned by **mirror**) is flipped to face right instead, as the embedding saw it, and never turned. |
| 6 | **Export ▾** | Saves what you see as a video or a GIF, or this frame as a picture. |
| 7 | **The slider** | Moves through the clip. |
| 8 | **Pause** | Pauses or plays the clip. |
| 9 | **Speed** | How fast it plays. |
| 10 | **Prev frame** | Steps one frame back. |
| 11 | **Next frame** | Steps one frame forward. |
| 12 | **Context** | Plays a few seconds before and after the clip too. |
| 13 | **Masks** | Draws the animal's outline. |
| 14 | **Trail points** | Which keypoints leave a trail. |
| 15 | **Frame number** | The frame shown, of the whole video. |
| 16 | **Keypoints** | Draws the keypoints. |
| 17 | **Trail** | Draws a trail of where the keypoints have been. |
| 18 | **Mask trail** | Draws a trail of where the outline has been. |
| 19 | **Align pose** | Turns the keypoints the way the embedding saw them. |
| 20 | **Loop clip** | Plays the clip again from the start when it ends. |
| 21 | **Close** | Closes the window. |

## Save a cluster's clips

**Use this when** you want a cluster's clips as a video, a GIF, one file per clip, or a list,
to show or to check outside Detail.<br>
**Where:** **Analysis** › the clustering's run › **Interpret** › **Export ▾**

1. Open the clustering: on **Analysis**, double-click its row, then click **Interpret ›**.
2. Click the cluster's block in the tree, or open it with **Open in window**.
3. In **Show ▾**, choose what the clips show. The export draws them the same way.
4. Click **Export ▾**.
5. Choose what to save (below), then where to save it.

**Check:** the line over the grid says what was written.

### What Export saves

- **Video of N clips…**: one video of all the clips side by side, as the grid shows them.
- **GIF of N clips…**: the same, as one GIF.
- **One file per clip…**: a GIF of each clip, into a folder.
- **CSV list of clips…**: a spreadsheet with one row per clip: its recording, start and end.
- **Pick clips to export…**: click the clips you want, in the order you want them; a bar
  over the grid counts them, with **Pick all**, **Clear**, **Export N ▾** to save them and
  **Quit**.

To save one clip, use **Export ▾** in the [clip window](#the-clip-window).
To save labeled bouts, use [Browse](#browse-labeled-bouts).

## Label clusters

**Use this when** a cluster is one behavior you recognize. The labels are what the rest of
Detail counts: how often, for how long, in which recordings.<br>
**Where:** **Analysis** › the clustering's run › **Interpret** › **Label this behavior**

1. Open the clustering: on **Analysis**, double-click its row, then click **Interpret ›**.
2. Choose the cluster in the tree.
3. Type the behavior's name in **Label this behavior**, such as `walking`.
4. Press ++enter++, or click **Label**.

![The Interpret view after labeling: cluster #20 labeled walking, in pink, and cluster #3 staying in place, in green; the key above the tree lists walking 2m12s and staying in place 1m28s; the label bar for #20 is highlighted.](../assets/user-guides/single-animal/clustering/labelled.png)

**Check:** the block in the tree takes the label's color, and the key above the tree lists
every label with its total time. The label goes on at once; there is no Save button.

### Other ways to label

- **Right-click a block** and choose **Label…**. Or double-click a block to type its label
  where it is.
- **Labels ▾** lists the labels you have used. Click one to put it on the chosen cluster, or
  press its number, ++1++ to ++9++. It also renames a label everywhere, or merges two into
  one.
- **A label covers everything under it.** Labeling a block labels all its children too,
  unless a child has a label of its own. Two clusters that are the same behavior get the
  same label.
- **Labels can nest**: a label typed as `climb › left` is a kind of `climb`.
- **Undo** (++ctrl+z++) takes back the last change.

### What not to label

Leave a cluster unlabelled when its clips are a mix, or when you cannot say what the animal is
doing. An unlabelled cluster is counted as nothing, which is honest; a wrong label is counted
as that behavior. You do not need to label the whole tree: label only the behaviors you want
to measure.

## Audit a label

**Use this when** you have labeled clusters and want to check each label against every clip,
and take out the ones that are not the behavior.<br>
**Where:** **Analysis** › the clustering's run › **Audit**

A label is a judgment about a cluster, made from its most typical clips. **Audit** checks it
against every clip.

1. Open the clustering: on **Analysis**, double-click its row, then click **Audit ›**.
2. Click a cluster in the list. All of its clips are on the right, the **least typical
   first**: the ones most likely to be wrong are at the top.
3. Press **Play** and watch them, scrolling down. **Click a clip that is not the behavior** to take it out of
   the label. Drag across several, or hold ++shift++, to take out a run of them. Right-click
   a clip to move it to another label instead.
4. When you have scrolled to the last clip, click **✓ Finish review**.
5. Do the same for each cluster of each label.

**Check:** the review says how many clips stayed: the label's **precision**, the share of its
clips that are really the behavior. A label's figure appears once all its clusters are
reviewed.

### Act on what the review found

Back on the **Interpret** view, a reviewed cluster's label bar shows what the review found,
with **Act on it ▾**: move the taken-out clips to another label, remove them from the label,
or look at the cluster's two halves, when the review found the cluster is two behaviors.

### Why audit

The precision is what lets you report a label's counts: "of the bouts labeled walking, 95%
were walking". It does not say how many walking bouts were left in unlabelled clusters; that
needs the behavior scored by hand through the whole video.

### The Audit view

![The Audit view: the labels staying in place and walking on the left, each with its cluster, the count of clips and how far the review has got; on the right, cluster #20 of walking with every clip in a grid, least typical first, the Finish review button grayed out, and Undo, Show, Size and Export. Numbered markers sit on every control.](../assets/user-guides/single-animal/clustering/audit.png)

| # | Control | What it does |
|---|---|---|
| 1 | **The labels** | Each label with its clusters. Each cluster says how many clips it has, and whether it has been reviewed and how many clips were taken out. Click a cluster to review it. Right-click one to open it on the Interpret view. |
| 2 | **✓ Finish review** | Says you have looked at every clip of the cluster. Grayed out until the last clip has been on screen, and while any clip shows *no preview*: a clip you could not see cannot be counted, so build the previews first. |
| 3 | **Undo (⌘Z)** | Puts back the last clip you took out (++ctrl+z++). |
| 4 | **Show ▾** | What the clips show. |
| 5 | **Export ▾** | Saves the clips ([Save a cluster's clips](#save-a-clusters-clips)). |
| 6 | **Size** | How big the clips are. |
| 7 | **Scrollbar** | Scrolls the clips. |

## Browse labeled bouts

**Use this when** you have labeled clusters and want to see every labeled bout, by
recording and time, and where in each video each label falls.<br>
**Where:** **Analysis** › the clustering's run › **Browse**

**Browse** lists every labeled bout, by recording and time, with an ethogram of each
recording: where in the video each label falls.

1. Open the clustering: on **Analysis**, double-click its row, then click **Browse ›**.
2. To leave a label or a recording out, untick it on the left.
3. Click a bout on the ethogram, or a row in the list, to play it.
4. To save bouts as clips, click **Export selected** or **Export all**.

**Check:** the player plays the bout you clicked, and the list shows what its review found.

### The Browse view

![The Browse view: 53 labeled bouts; on the left the labels with their bouts and time, the recordings and a metadata filter; on the right the ethogram of box1, box2 and box3 in the labels' colors and patterns, the list of bouts with behavior, recording, start, duration and audit, and the player playing a walking bout. Numbered markers sit on every control.](../assets/user-guides/single-animal/clustering/browse.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Clear filters** | Ticks every label and recording again. |
| 2 | **Ethogram** | Folds the ethogram away or opens it. Each row is a recording, colored and patterned by label along the video; the swatch beside each label is the key. Click a bout to play it. Scroll over it to zoom. |
| 3 | **Labels** | Each label with its bouts and time. Untick a label to leave it out. |
| 4 | **Search recordings** | Shows only recordings whose name contains what you type. |
| 5 | **Recordings** | Untick a recording to leave it out. |
| 6 | **The bouts** | Every labeled bout, with its behavior, recording, start, duration, and what its review found. Click a heading to sort; click a row to play it. |
| 7 | **Metadata** | Keeps only the recordings in one group, such as drug on. |
| 8 | **The slider** | Moves through the bout playing. |
| 9 | **Play** | Plays the bout. |
| 10 | **Speed** | How fast it plays. |
| 11 | **Prev frame** | Steps one frame back. |
| 12 | **Next frame** | Steps one frame forward. |
| 13 | **Export video…** | Saves the bout as a video file. |
| 14 | **Context** | Plays a few seconds either side too. |
| 15 | **Masks** | Draws the animal's outline. |
| 16 | **Frame number** | The frame shown. |
| 17 | **Export selected** | Saves the selected bouts as clips. |
| 18 | **Export all** | Saves every bout shown as clips. It says how many. |
