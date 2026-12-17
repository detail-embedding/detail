# Compare groups

Using behaviors from a behavior scan, labels from a clustering, or movement from a location
export, compare behavioral differences between groups of recordings with tables and figures.
{ .lead }

<div class="step-strip" markdown>

1. [Read the measures](#read-the-measures)
2. [Run a comparison](#run-a-comparison)
3. [Read a comparison](#read-a-comparison)

</div>

Also here: [screen clusters for differences](#screen-clusters-for-differences) ·
[export a comparison](#export-a-comparison) ·
[finish a behavior scan or clustering](#finish-a-behavior-scan-or-clustering)
{ .step-also }

## Read the measures

**Use this when** a behavior scan has its cutoffs, or a clustering has its labels, and you
want the numbers: bouts, rate and time, per recording.<br>
**Where:** **Analysis** › the run › **Measures**

1. Open the run: on **Analysis**, double-click its row, then click **Measures ›**.
2. Click a column's heading to sort by it.
3. Read each row: one recording, one behavior or label, one measure, with its value, its unit
   and how many bouts it comes from (**n**).

**Check:** the table has rows for every recording and every behavior or label, for each
measure.

### What it measures

For each recording and behavior (a scan) or label (a clustering): the number of bouts, the
rate, the total time, the share of time, the bout lengths, the time to the first bout, and the
gap between bouts. A clustering adds the transitions between labels.

### Save the results for your own analysis

The **Export…** button at the top of the window saves every kept match or labeled bout with
its times (**Behavior instances**), the ethograms, the per-frame behavior labels, or the
clips, for your own analysis in a spreadsheet, R or Python.

### If a scan's numbers look too large

Two behaviors that look alike from above can each take much more of the time than the animal
really spends, with many of the same stretches counted as both. Raising both cutoffs,
[adding non-examples](behavior-scan.md#add-non-examples), and
[auditing](behavior-scan.md#audit-a-scans-matches) are how you bring them down to what is true.
A side camera tells them apart far better.

### A behavior scan's Measures view

![The behavior scan's Measures view: the table of measures by recording, subject, label, measure, value, unit and n; the locations of each kept rearing match, one square per recording, with a note that all of one recording's fall in the top third; the player beside them; and the Interpretation section with Measure this run. Numbered markers sit on every control.](../assets/user-guides/single-animal/behavior-scan/measures.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Behavior** | Which behavior the locations and the interpretation below are for. |
| 2 | **The measures** | One row per recording, behavior and measure, with its value, unit and how many bouts it comes from (**n**). Click a heading to sort. |
| 3 | **Locations** | Folds away or opens one square per recording, with a dot where each kept match happened. Click a dot to play it beside them. |
| 4 | **The slider** | Moves through the match playing. |
| 5 | **Play** | Plays the match. |
| 6 | **Speed** | How fast **Play** plays. |
| 7 | **Prev frame** | Steps one frame back. |
| 8 | **Next frame** | Steps one frame forward. |
| 9 | **Export video…** | Saves the match as a video file. |
| 10 | **Context** | Plays a few seconds either side too. **off** plays the match alone. |
| 11 | **Masks** | Tints the animal's outline. |
| 12 | **Frame number** | The frame shown. |
| 13 | **Interpretation** | Folds away or opens the measures of the kept matches, such as how fast the animal moved during them. |
| 14 | **Measure this run** | Works those measures out. It reads every match's tracking, which can take a minute on a long run. |
| 15 | **Finish** | Says you are done with the run ([Finish a behavior scan or clustering](#finish-a-behavior-scan-or-clustering)). It can be reopened. Grayed out until every behavior has a cutoff. |
| 16 | **Reopen** | Opens a finished run again, to change a cutoff. Grayed out while the run is open. |

### A clustering's Measures view

![The Measures view: a table of recording, subject, label, measure, value, unit and n, with bouts, rate, total time, share of time, bout lengths, time to first bout, gap between bouts and transitions, for walking and staying in place in each recording. Numbered markers sit on every control.](../assets/user-guides/single-animal/clustering/measures.png)

| # | Control | What it does |
|---|---|---|
| 1 | **The measures** | One row per recording, label and measure, with its value, unit and how many bouts it comes from (**n**). Click a heading to sort. |

## Run a comparison

**Use this when** you want to know whether a behavior scan's, a clustering's or a location export's
measures differ between groups of recordings, such as drug on against drug off.<br>
**Where:** **Comparisons** › **New comparison**

You need two things first: a column of
[Recording information](build-an-experiment.md#fill-in-recording-information) that splits the
recordings into groups, and a behavior scan with its [cutoffs](behavior-scan.md#choose-the-cutoff)
a clustering with its [labels](clustering.md#label-clusters), or a
[location export](location-export.md).

1. Click **Comparisons** in the list on the left, then **New comparison**.
2. In **Result to compare**, choose the behavior scan, clustering or location export.
3. Leave **Measure** on **Labelled behaviors**.
4. Under **Compare across**, tick the column that splits the recordings into groups, such as
   `drug`.
5. If **One observation is** appears, keep **Average within these first:** with the column that
   names your animals ticked, or choose **Count every recording separately**.
6. Read the **Design** line and the groups under it, before anything runs.
7. Click **Run**. A bar shows its progress, and **Cancel** becomes **Stop**.

**Check:** the comparison's page opens on its **Overview** tab, and the **Comparisons** page
lists it with the run it came from, the column it compared across, what one observation is, and
how many groups.

### One observation

When one animal contributed several recordings, averaging each animal first and counting every
recording separately give different answers, so the form asks. It names the column it takes to
identify your animals, with averaging within it chosen. Name that column like an animal
(`animal`, `AnimalID`, `Mouse ID` and the like) and the guess can use it: a column with one value
on every recording is taken for the animal only when named like one, and a session or date that
holds several of those animals is not taken at all. Change the column if it guessed wrong.
When no animal contributed more than one recording there is nothing to decide, and the form says
so instead of asking.

### The design line

You choose the column; the design follows from it, and the **Design** line says which before
you run:

- **between** animals, when the column is the same for all of an animal's recordings (sex);
- **paired** within each animal, when it changes between them (vehicle against drug);
- a **trend** within each animal, over a numeric column with three or more values (dose);
- a **profile** within each animal, over three or more named values (session), each behavior
  scored by the pair of values it differs most between.

With one column ticked, **Contrast these two (optional)** lists its values. Tick two to contrast
just those, read as the second against the first; on a numeric column that replaces the trend.
A recording with no value in the column (blank, or *NA*) is not a group of its own: it is left
out, and the summary under the choices says which.

Under the **Design** line, the form lists the groups your choice produces and how many
recordings each holds. A group holding a single recording is flagged: it has no spread. Some
cohorts cannot have a floor at all, and the form can tell from the recordings alone: one animal
holding both values of a paired contrast, one animal in every group, a single group. With
labeled behaviors the summary then warns *No floor will be computed*, and the comparison runs,
reported as measured.

### The run it reads is frozen

A comparison reads a [snapshot](compare-groups.md#snapshots) of the run. Left on **Current
artifact**, **Read snapshot** pins whatever the run holds now, so the comparison's numbers stay
the same after the run is reopened and its cutoffs or labels change. The run's page then lists
the snapshot, with the comparison that used it.

### If Run is grayed

The line above **Run** says what is missing:

- *Nothing to compare yet*: no run has a behavior result or a location export yet.
- *Pick at least one column to compare across.*
- *Say what one observation is*, or *Pick the columns to average within, or count every
  recording separately.*
- *Tick exactly two values to contrast, or none.*
- A column ticked both under **Compare across** and under **Average within these first:**
  *would both define the groups and be averaged through*. Untick it in one of them.

### The New comparison form

Every setting is described on [Comparison settings](../modules/comparison.md). To run a
comparison from a terminal, see [`comparison`](../cli.md#comparison).

| Control | What it does |
|---|---|
| **Result to compare** | The run to measure: one with a behavior result, or a location export. Each is listed with its module, how many recordings it covers, and when it was made. It opens on the newest. |
| **Measure** | **Labelled behaviors**: the run's behaviors or labels. **Every cluster (named or not)**: a clustering's whole tree ([Screen clusters for differences](#screen-clusters-for-differences)). **Movement and body shape**: a location export's distance, speed and body size. A choice the run cannot answer is grayed, with the reason. |
| **Compare across** | Each column of Recording information, with its values and how many recordings hold each, counted over the recordings the run covers. Then **subject** and **window_id**, whose groups come from the result itself and are sized when it runs. A column holding one value cannot make groups, and is grayed saying so. |
| **One observation is** | Shown only when an animal has more than one recording: **Count every recording separately**, or **Average within these first:** and the columns to average within. |
| **Contrast these two (optional)** | With one column ticked, its values. Tick two to contrast just those. |
| **Design** | What will run, then the groups and how many recordings each holds. |
| **Advanced Settings** | Opens the rest. It counts what it holds and how many you changed. |
| **Recordings (all if none)** | Select recordings to compare only those. A recording the run does not cover is grayed, marked *not in* the run. |
| **Read snapshot** | Which frozen copy of the run's result to measure. **Current artifact** pins what the run holds now. |
| **Measures (all if none)** | Which [measures](../measures.md) to compute. A measure the run cannot answer is grayed, with why. |
| **Windows** | Measure the whole recording, fixed tiles, equal fractions of each recording, or a sliding window. **window_id** then becomes a column to compare across, which is how early against late is compared. |
| **Windows start at** | Where windows are counted from. **recording_start** is the recording's first video frame, so a window covers the same minutes of every recording. **subject_start** is each subject's first analysed frame: use it when the video started before the animal was in place. A comparison saved before this choice existed was counted from each subject's first frame. |
| **Difference ranking** | How the floor is built and what the ranking scores: **Floor draws**, **Seed**, **Rank on**, **Presence (s)**, **Pseudo-count (s)**, **Minimum units (share)**, **Candidate floor (s)** and **Suppress nested nodes**. |
| **Locations** | How a location export is read, for **Movement and body shape** only. |
| **Run** | Starts the comparison. |
| **Cancel** | Closes the form. While it runs, **Stop** ends it. |
| **?** | A short explanation of the setting beside it. |

## Read a comparison

**Use this when** a comparison has run and you want to see which measures differ between the
groups, and by how much.<br>
**Where:** **Comparisons** › a comparison

1. Click **Comparisons** in the list on the left, then double-click the comparison's row.
2. Read the lines at the top: the groups, how many recordings and animals, and the design.
3. On **Overview**, read **Largest changes**: the floor line, then the table of the largest
   changes, with their figures.
4. Click **Measures** for every measure, in the same order in every comparison.
5. Click **Figures** for one figure per measure. Double-click one to open it full size.

**Check:** the lines at the top name the groups and the design that ran, and **Overview** shows
**Largest changes**. When no floor could be computed, a line there says *No permutation floor:*
and why.

### The floor

Every comparison with something to rank (two or more groups, or a within-animal design) gets
the difference ranking, with the floor that says how big a difference chance would produce
under its design. For a between design the floor shuffles the group labels across animals; for
a within design it flips each animal's own direction or shuffles its levels. The floor line
says how the floor was made and what the ranking scores by.

For a within-animal design the table is the ranking itself: each row's effect, how many animals
went that way, how many had the behavior at all, whether it clears the floor, its p values, and
a one-line reading. Under the floor line, a paragraph for a Methods section says which test
ran, ready to copy.

Statistics stop at description: the only p values are the floor's own (family-wise, the row's
own, and a false-discovery q over them), with no model behind them. `stats.csv` beside the
comparison, one row per observation, is what a mixed model in R or statsmodels takes as input.

When a label it scores was written from a [cluster screen](#screen-clusters-for-differences)
over the same column, the header says so, so the effect does not read as an independent
finding.

### The figures

The figures draw themselves when you open the **Figures** tab. They are drawn on white, for
print; tick **Dark background (for slides)** and click **Redraw figures** for a dark version.

- **One figure per measurement**: bars across groups when there is one window, a curve across
  windows when there are several.
- **A bar** is the group's mean with its s.e.m. Every animal (or recording, when that is what
  one observation is) is a dot on it, and when the same animal appears in more than one group,
  a line joins its dots.
- **The P value is on the plot**, as a bracket over the groups, only when the comparison found
  a difference. *P_FWE* is a P that had to clear the floor shared by everything compared; *P*
  was tested on its own (movement and body shape).
- **Transitions** are not drawn: they are rows in the **Measures** tab and in `stats.csv`.

### The comparison's page

| Control | What it does |
|---|---|
| **The lines at the top** | The groups; the run it came from; how many recordings and animals; how many observations over how many groups; what one observation is; the design and why; what the ranking scores by; and any recordings left out. |
| **Inputs changed since this ran** | A warning line, shown when something the comparison read has changed since it ran. |
| **Notes** | What the comparison was for, or what you noticed in it ([Notes](../gui.md#notes)). |
| **Overview** | **Largest changes**: the floor line, the Methods paragraph, the largest changes and their figures. Or *No permutation floor:* and why. |
| **Measures** | The full table: every measure in a fixed order, so the same row sits in the same place in every comparison. |
| **Figures** | Every figure, as a grid. Double-click one to open it full size. |
| **Redraw figures** | Draws the figures again, on the **Figures** tab. |
| **Dark background (for slides)** | Draws the figures on a dark background. |
| **New comparison** | Opens the form filled in from this one, to group the same run another way. |
| **Export** | Writes the tables and figures to a folder ([Export a comparison](#export-a-comparison)). |
| **Delete comparison** | Deletes the comparison and everything it wrote, after asking. This cannot be undone. |

## Screen clusters for differences

**Use this when** you want to find which clusters of a clustering differ between groups, named
or not, before you watch and label them.<br>
**Where:** **Analysis** › the clustering's run › **Interpret** › **Differences** › **New
screen…**

1. Open the clustering: on **Analysis**, double-click its row, then click **Interpret ›**.
2. In the column left of the tree, click the **Differences** tab.
3. Click **New screen…**. The **New comparison** form opens, set to this run and **Every
   cluster (named or not)**.
4. Under **Compare across**, tick the column, and answer **One observation is** if it asks.
5. Click **Run**.
6. Back on **Differences**, the new screen is in the list, ticked. Hover a block for its numbers.

**Check:** the screen's line says what it kept, and the tree is colored by it: a cluster that
cleared the floor takes the color of its side, more or less, and everything inside the floor
stays gray. The clips of clusters that do not differ draw gray in the montage.

### What a screen ranks

A screen is a comparison with **Every cluster (named or not)** as its **Measure**. You can also
start one from **Comparisons** › **New comparison**, choosing that measure. Each cluster of the
tree with at least the **Candidate floor (s)** of time is ranked by how its share of time
differs, with its rate and mean bout length beside it. Nested slices of one behavior are
collapsed to the best of them, and each kept cluster has a one-line reason. Every cluster is
measured by the same fixed measures, over the whole recording, from the run as it is now, so
**Measures**, **Windows** and **Read snapshot** are fixed or grayed.

It is offered only for a clustering run. For any other run, **Every cluster (named or not)**
is grayed, with the reason; a clustering whose clusters must be rebuilt first says so.

### When a screen is refused

A screen without a floor keeps nothing, so the form refuses one before it runs: **Run** is
grayed, and the line above it says why and what would work, such as adding a second animal that
has both values, or measuring the labeled behaviors instead.

### Strictness

Under the ticked screen, the **Strictness** slider reads it looser or stricter than its own
floor. Slide right to see clusters that would need more animals to clear the floor; slide left
and only the surest stay. The line under the slider says the level and what is kept there.
Hover a block for its numbers. This changes the view, not the saved screen.

### A label written from a screen

A label you write while a screen is ticked remembers the screen and the strictness it was read
at. If you later compare that label across the same column, the comparison says the screen
chose the cluster it is scoring. A label written with no screen ticked, or on a cluster the
screen did not keep, records nothing. To label a cluster, see
[Label clusters](clustering.md#label-clusters).

### The Differences tab

The Filters tab beside it is described in
[Narrow clusters with filters](clustering.md#narrow-clusters-with-filters). The tab that is
open decides what the tree's color means.

| Control | What it does |
|---|---|
| **Differences** | The tab. Its name counts what is on in it, such as *Differences · 1*. |
| **The screens** | The screens saved over this run, each with what it kept. Tick one to color the tree by it; one at a time. A screen that cannot be read, or has no floor, is grayed, with why under the list. |
| **The scale** | While a screen is ticked: less (blue) through no difference (gray) to more (yellow), with the floor marked either side of the middle. The two ends differ in lightness as well as color. |
| **Strictness** | Reads the ticked screen looser or stricter than its floor ([Strictness](#strictness)). |
| **New screen…** | Opens the **New comparison** form set to this run and its clusters. |

## Export a comparison

**Use this when** you want a comparison's tables and figures in a folder of your choice, for a
paper or a talk.<br>
**Where:** **Comparisons** › a comparison › **Export**

1. Open the comparison: on **Comparisons**, double-click its row.
2. Click **Export**.
3. In **Destination**, type a folder, or click **Browse** to choose one.
4. Tick the figure formats: **PDF** for a manuscript, **SVG** for editing, **PNG** for a slide.
5. For a talk, tick **Dark background (for slides)**.
6. Click **Export**.

**Check:** the line under the tabs reads **Written to** and the folder.

### What Export writes

- `stats.csv`: one row per observation, with its groups attached, for a model of your own.
- `units.csv`: one row per animal and measurement, a column per group, the shape a spreadsheet
  or Prism takes.
- `unit_effects.csv`: each animal's own change.
- `significant.csv`: one row per result that cleared the floor, with the group means and
  s.e.m., the effect, the P it was judged by, n, and how many animals went that way.
  `ranking.csv` is the same for everything compared.
- `methods.txt`: a paragraph for a Methods section, written from the comparison itself.
- The per-measure tables, the contrast as LaTeX, Markdown and CSV, the figures, `summary.md`,
  and a manifest with a hash of every file.

The PDF has editable type, and the SVG opens in Illustrator as plain objects, each dot its own
path and each P value one text.

## Finish a behavior scan or clustering

**Use this when** every behavior's cutoff is chosen and checked, or every behavior you want
is labeled and audited.<br>
**Where:** **Analysis** › the run › **Finish**

1. Open the run: on **Analysis**, double-click its row, then click a card.
2. In a clustering, go to the **Interpret** view. In a behavior scan, any view has **Finish**.
3. Click **Finish**.

**Check:** **Reopen** is no longer grayed out, and a **Snapshots** table appears on the run's
page.

**Finish** stays grayed out in a behavior scan while a behavior has no cutoff, and the line
beside it names that behavior. In a clustering it stays grayed out, with the reason beside it,
until a behavior is labeled.

To change a cutoff or a label later, click **Reopen**.

### Snapshots

After you click **Finish**, export something, or use the run in a comparison, a **Snapshots**
table appears on the run's page. Each snapshot is a frozen copy of the run's results at the
moment a number left it. You can reopen a finished run and change its cutoffs or labels, and
a number you already reported still has the snapshot it came from.

Double-click a snapshot to see the run as it was then. The page shows a banner, **Viewing …
Read-only**, and every control that would change the run is grayed out. Click **Back to live
run** in the banner to return.

### If the results don't update

- **Every control is grayed out, under an amber banner:** you are looking at a snapshot.
  Click **Back to live run**.
- **The page says "These results are out of date":** the last change to the run, such as a
  new cutoff, stopped before it had finished rewriting the results, for example on a network
  drive or when the computer slept. Click **Rebuild results**, under that line. A bar shows
  its progress.
