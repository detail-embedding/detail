# Detail concepts

What each stage of Detail does, the words the app uses for it, and why it works the way it does.
{ .lead }

<div class="step-strip" markdown>

1. [Create an experiment](#create-an-experiment)
2. [Configure a recording](#configure-a-recording)
3. [Detect and track](#detect-and-track)
4. [Orient with keypoints](#orient-with-keypoints)
5. [Generate pose embeddings](#generate-pose-embeddings)
6. [Export location data](#export-location-data)
7. [Scan for behaviors](#scan-for-behaviors)
8. [Cluster behaviors](#cluster-behaviors)
9. [Compare groups](#compare-groups)

</div>

Also here: [how runs work](#how-runs-work) ·
[exporting](#export)
{ .step-also }

!!! note "Under active development"

    Multi-animal support is a high priority and under active development. Planned extensions
    also include video collected in natural environments, further analyses of the pose
    embedding space, and a supervised behavior classifier trained on pose embeddings.

## The pipeline at a glance

Detail's data processing pipeline transforms videos of animal behavior into rich mathematical
representations called **pose embeddings** that capture detailed information about pose and
behavior. The pipeline generates bounding boxes, segmentation masks, keypoint coordinates, and
movement tracks that can be analyzed directly within Detail or exported for external analysis.

To generate pose embeddings from a video, the pipeline executes the following steps:

1. **Segment** the subject from the background to create a segmentation mask.
2. **Track** the subject across video frames.
3. **Detect and track keypoints** to rotate the subject's mask into a consistent, egocentric
   alignment.
4. **Generate a pose embedding** from the aligned pose image that captures high-dimensional
   information about pose.

Analysis modules then operate directly on the pose embeddings, and comparisons test their
results across experimental conditions:

```
experiment
└── recording                 one animal in one session (video + streams + scene geometry)
    ├── detection           segment the subject in each frame (text prompt)    → det_01
    ├── tracking            track the subject across frames                    → track_01
    ├── keypoint detect     place named body points on each detection          → kd_01
    ├── keypoint track      give each pose to the tracked subject, smoothed    → kt_01
    ├── embedding           a pose embedding for every tracked frame           → emb_01
    ├── analysis            experiment-level: analyze a run across recordings  → an_01
    └── comparison          experiment-level: compare its measures by group    → cmp_01
```

## How runs work

Each data processing step (detection, tracking, embedding and the rest) produces a **run**.
Every run is immutable and saves the full settings it ran with, including all parameters,
model identifiers, and the upstream run it read from.

### Run

One execution of a stage over a recording (`det_01`, `track_01`, `emb_01`). Aborted or failed
runs can be re-run without repeating completed work. Long-running tasks like detection and
embedding run as background processes that persist when the app is closed and report live
progress and estimated run time. A run cannot be deleted while another step of the pipeline
depends on its data.

### Processing run

An experiment-level run of one processing stage across a selection of recordings (`run_001`). It
creates one per-recording run in each.

### Analysis run

An experiment-level run of an analysis module over a selection of recordings (`an_01`).

### Use every N frames

How many frames a run steps by: 4 uses frames 0, 4, 8, … The cost falls roughly in proportion.
It counts source frames at every stage, so a later stage can only go coarser, by a multiple of
what it received.

### Upstream selection

A processing run picks its input (which detection run to track, which tracking run to embed) by
the run's kind: its model, settings and upstream runs. Each recording then uses its own run of
that kind.

### Compute { #compute-target }

Compute is selected per run: `cpu`, `mps` (Apple Silicon), or `cuda`. SAM 3 requires an NVIDIA
GPU and CUDA. All other models (DINOv3 and YOLO) can run on Apple Silicon GPUs, CUDA, or a CPU
(not recommended). Detection and embedding also run in parallel on multi-GPU machines.

## Create an experiment

The steps are on [Create an experiment](how-to/build-an-experiment.md).

### Experiment

An experiment is the top-level data object in Detail. Each experiment is a self-contained project
made up of recordings, experimental metadata (such as animal ID, treatment type) stored in one
table, models trained within it, and all data generated during data processing and analysis.
All paths within an experiment are relative, so an experiment can be copied or moved to another
machine.

### Recording { #recording }

A recording is one animal in one session and holds its video, stream data (such as events, sensor
data), and scene geometry (such as field of view, regions of interest, points of interest, distance
calibration).

A recording has a **name**, which is yours and can change, and an **id** the tool assigns, which
never changes. Rename the recording to organize your data, never the video file.

### Video part { #video-part }

A recording's video can be one file or several. Detail supports continuous recordings split
across multiple files and recordings with variable frame rates. At import, a timestamp for every
frame is read from the video file's presentation timestamps and stored as int64 nanoseconds;
every output stays aligned to the original video frames through them.

Videos can be referenced in place and do not need to be copied into the experiment. Referenced
video files are fingerprinted, and moved or altered videos are automatically detected and refused
during data processing. Point Detail at a moved file with **Locate video** (`recording relink`).

### Recording information

Experimental metadata is stored in a single table with one row per recording and any number of
user-defined columns (such as animal ID, treatment). Metadata can be entered in the GUI or CLI, or
bulk imported from a CSV file, and is used to filter, group and compare results.

### Where experiments live (the managed workspace)

The app lists experiments under one folder, by default `~/Documents/DetailExperiments`. Change it,
and where model weights are kept, in `~/.config/detail/storage.yaml`:

```yaml
storage:
  default:
    root: /data/segexperiments
    model_cache: /data/detail/models   # optional; shared model-weight cache
```

The CLI takes `--experiment <dir>` instead, so an experiment can live anywhere; create it inside
this folder to see it in the app too.

## Configure a recording

The steps are on [Configure a recording](how-to/set-up-a-recording.md).

Users can define scene geometry in their videos to improve tracking results, provide descriptive
statistics of tracked animals (location, distance, velocity), and support external data
analysis. The field of view, regions of interest, and points of interest are defined in
normalized image coordinates and can be adjusted across a video using keyframes. Scene geometry
can be propagated between recordings or exported as a CSV file.

### Field of view { #field-of-view }

An optional polygon that **restricts tracking** to an area of the video. During tracking,
detections whose bounding box center is outside the field of view are excluded.

### Region of interest (ROI) and point of interest (POI) { #roi-poi }

Named regions (polygons) and points (a lever, a port) in the video. They do not change detection
or tracking: location export reports the location and calibrated distance of the subject
relative to each region and point.

### Distance calibration { #distance-calibration }

Distances are calibrated based on a user-defined distance between two points, so locations and
distances can be reported in millimeters. A calibration copies only onto a video of the same
aspect ratio.

### Stream

Data recorded alongside the video. Stream data can be imported from CSV time series and event
files, frame-indexed behavior annotations, MED-PC output, and BORIS annotations. Streams are
converted to int64 nanosecond timestamps, and streams timed in video frames or seconds are
converted to video timestamps. Streams with their own clock are aligned to videos with a constant
offset, which users can set by marking the video frame where a stream event occurs.

Streams can be exported alongside processed outputs. Analysis modules that directly integrate
stream data with behavior clusters are in development.

### Behavior labels

Manual behavior annotations of which behavior occurs over which frames, imported as a stream from
a plain interval CSV or a BORIS export. Each behavior is a **point** (an instant) or a **state**
(a duration). An imported file counts as ground truth; a method's own output imported back counts
as predicted, and is never read as ground truth.

## Detect and track

The steps are on [Detect and track](how-to/detect-and-track.md).

Detail makes foundation models such as SAM 3 and DINOv3 accessible for zero-shot segmentation and
keypoint tracking, so users can isolate animals and locate body parts without manually labeling
training data for each experiment.

### Detection run { #detection-run }

Detail uses a text-promptable segmentation model, SAM 3, to detect the subject of interest. Given
a text string such as "rat" or "fish", SAM 3 produces bounding boxes and pixel-level masks of
objects matching that string. Multi-class prompts (such as "mouse" and "cable") are supported to
remove detection artifacts from complex recording scenes.

Detection is run on every video frame by default. Detail saves the bounding box, mask, and confidence
score for all detections above the confidence threshold. Detail supports detection with SAM 3
using text prompts, or with YOLO segmentation models, either trained within Detail or imported.

### Confidence threshold { #confidence-threshold }

How sure the model is, 0 to 1; the default is 0.5. On a detection run it is a filter: a detection
below it is never saved, so changing it means another run. On a preview (the prompt test, Quick
segment) every detection is kept, and the threshold only changes what you see.

### Model and variant { #model-variant }

A stage names a model by id:

| Kind | Id | What it is |
|---|---|---|
| Built-in | `sam3` | Open-set: give it a text prompt. Some models come in sizes (*variants*) |
| Trained | `model_NNN` | Distilled or trained in your experiment |
| Imported | your id | Your own YOLO weights |

Trained and imported models are closed-set: they detect the classes they were trained on, with
no prompt.

### Dataset

A training set of frames and labels (`dataset_001`), labeled by a larger model such as SAM 3, or
built from the saved masks of an existing detection or tracking run.

### Trained model

Foundation models like SAM 3 are very accurate but computationally expensive and slow. **Model
distillation** trains a smaller, faster YOLO model on labels generated by the larger model. To
distill a detection model, SAM 3 generates detections for 1,000 frames by default, sampled
across the selected recordings, and a pretrained YOLO segmentation model (YOLO11s-seg) is
fine-tuned on them. Detail saves the weights from the epoch with the highest mAP50 on held-out
frames.

A distilled model (`model_001`) is used in its own experiment at once, and can be promoted to
every experiment on the machine or exported for a collaborator.

### Imported model

External YOLO weights (a `.pt`) registered on the machine, usable in every experiment: a
segmentation model or a keypoint model. A keypoint model also needs the skeleton its points
follow, which you give on import.

### Track

One subject's trajectory through a recording. Detail currently supports single-object tracking,
so the track is the same in every frame.

### Tracker

After detection, Detail tracks the subject across frames. Tracking acts as an error-filtering
step, removing spurious detections and unifying animal identity across frames. The default,
the **anchor tracker**, works on each frame independently:

1. If a field of view exists, remove all detections whose bounding box center is outside it.
2. Select the subject as the highest-confidence detection at or above the minimum confidence
   threshold (0.1). If no detection meets it, the frame has no subject.
3. Merge up to two secondary detections, in order of confidence, with a confidence of at least
   0.05 and an intersection over union (IoU) with the subject of at least 0.1.

A simple single-subject IoU tracker is also provided. See [Using the CLI](cli.md#tracking) for
when to use which.

## Orient with keypoints

The steps are on [Orient with keypoints](how-to/keypoints.md).

### Keypoints { #keypoints }

Keypoints in Detail exist to track the animal's orientation (such as the location of its head and
tail base) without the need to train a pose estimation model. Tracking orientation allows Detail
to rotate and align the segmented animal to create an egocentric pose image before generating
embeddings, so that analysis reflects changes in posture rather than orientation.

Keypoints are found in two runs:

- **Keypoint detect** places the points on every detected animal, with a method that learns from a
  few frames you mark (the **convolutional head**, the default, or **patch matching**) or a YOLO
  keypoint model, either distilled within Detail or imported. A YOLO model is given the
  entire video frame, and every pose with a confidence above 0.25 is saved.
- **Keypoint track** assigns each pose to the tracked subject, removes outlier detections, and
  smooths the keypoint trajectories. A pose is assigned when at least half of its keypoints fall
  inside the subject's mask, expanded by 5%; poses assigned to no subject are discarded. The
  trajectories are smoothed first with a Hampel filter and then with a Gaussian-weighted
  quadratic filter.

Two methods learn from an **example set**, a small number of video frames on which the user marks
the keypoints (three or more is recommended). For every detected animal, both crop the frame around
the animal and compute DINOv3 patch embeddings for the crop. DINOv3 itself is never changed.

- The **convolutional head** (`dinov3_conv_head`) trains three small networks to say where each
  keypoint is from the patch embeddings, and averages them. To learn more from a few frames, it
  also trains on changed copies of each: turned, scaled, shifted, brighter or darker, and mirrored
  with left and right swapped. It trains once per example set, and the trained networks are kept
  with the set, so later runs reuse them: about a minute on a GPU, tens of minutes on a CPU. Each
  point's score is a probability, from 0 to 1.
- **Patch matching** (`dinov3_match`) trains nothing. It places each keypoint at the patch most
  similar to the marked one, and chooses the final locations jointly using the skeleton, so
  distances between connected keypoints stay close to those in the example frames. Each point's
  score is a similarity.

Patch matching uses only the closest example at each point, so frames beyond the first few add
little. The convolutional head learns from all of them, and does better from about three frames up;
with one or two, patch matching may do better, and Detail says so without changing the choice.
A score cutoff chosen for one method does not suit the other. Each run records which trained
networks it used, and changing a mark asks for new ones and leaves the old ones to the runs that
used them.

A **skeleton** is the list of keypoints, the edges that join them, and the left and right pairs
among them. The default skeleton is three points along the midline (head, midpoint, and tail
base); Detail also comes with a two-point midline. Users can edit, create, or import other
skeletons in the **Keypoints manager**.

A **distilled keypoint model** is trained the same way as a detector. The teacher is a
method that learns from an example set, run on 1,000 sampled frames by default, or a finished keypoint detect run. Its raw
placements, not smoothed over time, are each assigned to the tracked subject the way keypoint
track assigns them, and join the example set's own marks as the training labels; a point scored
below the **score cut-off** is taught as not visible. A pretrained YOLO pose model (YOLO11s-pose)
is fine-tuned on them.

Keypoints can be exported as CSV, or in DeepLabCut, SLEAP or NWB formats; see
[Keypoints, for pose tools](cli.md#keypoints-for-pose-tools).

## Generate pose embeddings

The steps are on [Generate pose embeddings](how-to/embedding.md).

### Embedding run { #embedding-run }

Embedding is the final step in the data processing pipeline. Detail creates a **pose image** for
every frame in which the subject is tracked, and generates a pose embedding for that image using
DINOv3. Embedding requires a completed tracking run. The pose image is created as follows:

1. Overlay the masked pixels of the subject on a square canvas.
2. Set the canvas to the color most different from the subject's average color in the recording.
3. Egocentrically align the mask using a keypoint tracking run (recommended but optional).
4. Center the mask on the canvas at its true scale. The canvas is sized to the largest mask in
   the recording, so all masks within a recording keep their relative scale.
5. Resize all pose images to the model input size (224 pixels).

DINOv3 then embeds every pose image, and the model's class (CLS) token is saved as one
1,024-dimensional pose embedding per frame. Alignment uses a **heading**: the keypoints whose mean
is the front of the animal and those whose mean is the back. A frame with no heading is not
embedded, so an aligned run never mixes turned and unturned pictures.

### The pose embedding space

Every frame of a video is a point in the pose embedding space. The embeddings have several
properties that make them strong alternatives to keypoints: high dimensionality, invariance to
the animal's location, low sensitivity to its orientation, and high similarity for similar poses
across animals. They still carry some information about which animal and which recording a frame
came from.

### Where the subject was { #where-the-subject-was }

An embedding carries no position or orientation, so an embedding run also records, per frame,
the subject's position, mask area and box. A cluster confined to one corner of the arena is
invisible in the embedding and obvious on a map.

## Export location data

The steps are on [Export location data](how-to/location-export.md).

### Location export { #location-export }

Location export is an analysis that uses scene geometry. It exports position, body size, and
body angle in every tracked frame, along with the relative distance to each region and point of
interest, in normalized, pixel, and calibrated units. Body length and width are calculated as
four standard deviations of the mask along and across its long axis. With a keypoint track run,
it also exports where each keypoint was.

A finished export plots its own data: the animal's path, where it spent its time, its speed,
and its body's shape over time, per recording or grouped by a column of recording information.

## Scan for behaviors

The steps are on [Scan for behaviors](how-to/behavior-scan.md).

### Behavior scan { #query }

A behavior scan (behavior querying; `analysis query` on the CLI) finds instances of a specific
behavior across an experiment. The user selects one or more example clips of the behavior, and
their pose embeddings are used to search all selected recordings for similar behavior. Detail
computes a score for every frame, finds matches in periods of high similarity, and presents
them in order of confidence:

1. Detail samples 500 background frames from the searched recordings, excluding the example
   clips.
2. Each frame is scored by a soft k-nearest-neighbor vote among its 20 nearest example and
   background frames, giving a score between zero and one. Scores are smoothed over a length
   proportional to the median example clip.
3. Starting from the highest peak, each match grows outward while the score stays above half of
   its peak, up to four times the median example length. Each match's confidence is its peak
   score.

All matches are kept. The user chooses a confidence **cutoff** for each behavior after the
search, reviewing the matches that fall above and below it; changing it never searches again.
A cluster's clips from a behavior clustering, exported as a clip list, can be used as examples
with `detail analysis query --from-csv`; the app's scan does not read that file.

## Cluster behaviors

The steps are on [Cluster behaviors](how-to/clustering.md).

### Behavior clustering

Behavior clustering (temporal clustering) segments videos into short bouts of discrete behaviors
and clusters similar ones into a hierarchy. A **bout** is a short, continuous sequence of pose
embeddings from sequential frames.

1. Videos are split wherever the subject was not tracked.
2. Detail averages each frame's embedding over a 0.53 s window, so the smoothed embeddings carry
   temporal as well as pose information, and clusters a sample of them with k-means into 700
   **prototype behaviors**.
3. A hidden Markov model labels every frame with a prototype. Each run of consecutive frames with
   the same label is a bout; bouts shorter than 0.27 s are discarded.
4. Average-linkage clustering builds the tree, so a behavior can be labeled at any level: a
   high-level behavior such as "rearing", or sub-behaviors like "rearing on wall".

This is the default method, `codebook_viterbi`. A second method, `dtw_finch`, compares bouts
directly, so a slow and a fast performance of the same behavior can match.

The app makes it easy to browse and label clusters, view ethograms of labeled behaviors, and
filter behaviors by subject location and recording information.

### Auditing

Behavior scans and clusterings support auditing. Results are audited by reviewing every clip of
a labeled behavior: every clip of a labeled cluster, or every match above the chosen cutoff.
Clips the user removes count as incorrect and the rest as correct, giving an exact precision. In
a clustering, a label's precision is the average of its clusters' precisions, weighted by their
number of clips.

## Compare groups

The steps are on [Compare groups](how-to/compare-groups.md).

### Measure

Comparisons measure each behavior's share of time, rate (bouts per second), total time, and mean
bout duration in each recording. Every measure is taken over observed time, so a subject tracked
for half a recording is not counted as absent for the other half. Full list:
[Measures](measures.md).

### Comparison { #comparison }

Comparisons compare behavior, movement, and body shape across experimental metadata, such as
treatment, sex, or dose. Users choose how recordings are grouped, and Detail selects the matching
statistical design:

- A variable that is the same for all of an animal's recordings (such as sex) is compared
  **between** animals, by the log ratio of group means.
- A variable that changes within an animal is compared **within** each animal: by the mean log
  ratio for two levels, or the mean Spearman correlation for a numeric variable (such as dose).
  Within-animal effects are ranked by a moderated t-statistic, so behaviors that change
  consistently across animals rank highest.

Recordings are averaged within each animal by default; when an animal has several recordings,
you confirm what one observation is. P values come from permutation tests, with family-wise
error controlled across behaviors (200 permutations by default, or every sign flip for 10 or
fewer animals). Movement and body shape measures from a location export are each tested on their
own, with at least 10,000 permutations and a false discovery rate across measures.

Users can compare labeled behaviors, or every cluster of a clustering to find differences before
labeling. Results can be exported as figures with accompanying statistics.

### Snapshot { #snapshot }

To keep analysis results reproducible and not accidentally overwritten, a **snapshot**, a frozen
copy of the results, is taken automatically whenever data are used in an export or a comparison,
or when you press **Finish**. Read one back from the run's page.

## Export

Detail exports all data produced within the tool, from the GUI or the CLI: an entire experiment,
or any piece of data from the pipeline and the analyses. Exports include figures and plots, the
data used to create them, and the parameters of the run that produced them.

Masks and detections are exported in COCO format, tracks as CSV, and pose embeddings as NumPy
arrays. Keypoints can be exported as CSV or in DeepLabCut, SLEAP, or NWB formats. Analysis results
can be exported as video clips of each behavior bout, ethograms, and per-frame behavior labels
with timestamps, ready to be aligned with physiological or other time series data.

An entire experiment can be exported as a single archive, a **bundle**, for backup or to be
imported back into Detail by collaborators. Videos can be included but are not by default. See
[Getting your data out](cli.md#getting-your-data-out).
