# Glossary

Core terms used across the tool, one line each. A term with more to say links to its entry in
[Core concepts](concepts.md).

**Experiment**: the top-level workspace; holds recordings, runs, and configuration. See [Experiment](concepts.md#experiment).

**Recording**: one experimental unit, typically one subject in one session. See [Recording](concepts.md#recording).

**Video part**: a single video file within a recording; a recording's footage may span several parts. See [Video part](concepts.md#video-part).

**Referenced video**: a video part left where it is instead of copied into the recording (`add-video --reference`). The recording stores its location plus a content fingerprint, so a moved or changed file is detected rather than silently used. **Video root**: the machine-local folder a referenced part lives under, registered by alias so one relink fixes every recording pointing at it.

**Detection**: the stage that finds subject masks or boxes per frame (a model such as SAM 3 or a trained YOLO). See [Detection run](concepts.md#detection-run).

**Text prompt**: what a prompt-capable detection model, such as SAM 3, searches for: a word such as `mouse`. Ignored by closed-set local models, which detect the classes they were trained on.
{: #text-prompt }

**Class name**: the label stored on each detection, how it appears in the outputs. Often the same word as the text prompt.
{: #class-name }

**Tracking**: links per-frame detections into per-subject tracks over time. See [Tracker](concepts.md#tracker).

**Track**: one subject's trajectory (identified by a track id) through a recording. See [Track](concepts.md#track).

**Keypoints**: named body points (the nose, the tail base) placed on each animal in every frame. See [Keypoints](concepts.md#keypoints).

**Skeleton**: the list of keypoints, in the order the tool stores them, plus the edges that join them and the left/right pairs among them. Skeletons live in the machine's **Keypoints manager** library.

**Example set**: a skeleton plus a few frames with its points marked by hand, which the patch-matching keypoint method learns from.

**Score cutoff**: in a keypoint distill, the score a point the teacher placed needs to be taught to the student as visible; a point below it is taught as not visible. dinov3_match's default is 0.6; check or change it with **Test cut-off…**. See [Set the score cutoff](how-to/keypoints.md#set-the-score-cutoff).

**Heading**: which way the animal faces, the direction from its back to its front, made from keypoints you choose as the front and the back. An embedding uses it to turn every animal the same way. See [Define a heading](how-to/embedding.md#define-a-heading).

**Field of view**: an optional polygon that restricts tracking to an area of the video; detections whose bounding box center falls outside it are excluded. See [Field of view](concepts.md#field-of-view).

**ROI (region of interest)**: a labeled polygon in the frame; location export measures each subject's position relative to it (inside / outside, distance). See [ROI and POI](concepts.md#roi-poi).

**POI (point of interest)**: a labeled point in the frame; location export measures each subject's distance to it. See [ROI and POI](concepts.md#roi-poi).

**Embedding**: computes a feature vector per subject per frame (a model such as DINOv3) for similarity and analysis. See [Embedding run](concepts.md#embedding-run).

**Use every N frames**: how many frames a run steps by. 4 uses frames 0, 4, 8, … See [Use every N frames](concepts.md#use-every-n-frames).

**Analysis**: deriving results from tracks and embeddings, as an **experiment-level** run over a selection of recordings. See [Analysis run](concepts.md#analysis-run).

**Location export**: an analysis that writes each subject's per-frame position, body shape, and position relative to the recording's ROIs and POIs. See [Location export](concepts.md#location-export).

**Behavior scan**: an analysis that searches a cohort for behaviors you can name, from a few example clips each; the `query` module on the CLI and in run records. See [Behavior scan](concepts.md#query).

**Cutoff**: in a behavior scan, the confidence a match needs to become an instance, set per behavior after the search; higher is stricter. The search stores no cutoff, so changing it never searches again.

**Behavior clustering**: an analysis that finds a vocabulary of behaviors with no labels or examples, as a tree of clusters you then label. See [Behavior clustering](concepts.md#behavior-clustering).

**Band**: the **DTW band** of behavior clustering's `dtw_finch` method: the warp tolerance, in seconds, allowed when comparing two bouts; `0` is a rigid match. It is what lets a slow and a fast performance of the same behavior match.

**Measure**: a number taken over a behavior result per recording, subject, behavior and window: a count, total time, a rate, a mean bout duration. See [Measures](measures.md).

**Comparison**: measures of one behavior result read side by side across groups of recordings, with a permutation floor. See [Comparison](concepts.md#comparison).

**Snapshot**: a frozen copy of an analysis run's results, saved automatically whenever a number leaves the run (an export, a comparison, pressing Finish). See [Snapshot](concepts.md#snapshot).
{: #snapshot }

**Run**: one execution of a stage, recorded with its config and outputs. See [Run](concepts.md#run).

**Processing run**: an experiment-level batch that applies one processing stage with one config across a selection of recordings (id `run_NNN`). See [Processing run](concepts.md#processing-run).

**Analysis run**: an experiment-level analysis over a selection of recordings (id `an_NN`). See [Analysis run](concepts.md#analysis-run).

**Dataset**: a training set of frames and labels (`dataset_NNN`). See [Dataset](concepts.md#dataset).

**Distill**: one durable run that labels a frame sample with a slow, capable teacher and trains a fast YOLO model on it: a detector, or a keypoint student (`distill_NNN`).

**Trained model**: a closed-set model fit in an experiment (`model_NNN`), by `train run` or a distill. See [Trained model](concepts.md#trained-model).

**Imported model**: your own YOLO weights registered in the machine-global catalog. See [Imported model](concepts.md#imported-model).

**Stream**: a time-series aligned to video time (such as MED-PC operant data), keyed by `t_ns` so it joins the pipeline outputs. See [Stream](concepts.md#stream).

**Behavior labels**: human-scored ground truth of which behavior occurs over which frames, imported as a stream (from a plain interval CSV or a BORIS export). See [Behavior labels](concepts.md#behavior-labels).

**Job**: the executor unit (a subprocess) that carries out a run; distinct from the run record it writes.

**`t_ns`**: a timestamp in nanoseconds from the start of the first video part; the universal time reference.
