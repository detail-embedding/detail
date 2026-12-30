# Detect and track

Test a detection prompt, distill a fast detection model, and run detection and tracking for
your experiment.
{ .lead }

<div class="step-strip" markdown>

1. [Test a detection prompt](#test-a-detection-prompt)
2. [Distill a fast detector](#distill-a-fast-detector)
3. [Detect the animal on every frame](#detect-the-animal-on-every-frame)
4. [Track the animal](#track-the-animal)

</div>

Also here: [train again with a smaller batch](#train-again-with-a-smaller-batch) ·
[use a detector in other experiments](#use-a-detector-in-other-experiments) ·
[manage the queue](#manage-the-queue) ·
[save the tracks as files](#save-the-tracks-as-files)
{ .step-also }

!!! info ""
    SAM 3 needs an NVIDIA GPU, so testing a prompt and distilling a detector do not run on a
    Mac. See **What runs on a Mac** near the top of
    [Installing on macOS](../getting-started.md#what-runs-on-a-mac).

## Test a detection prompt

**Use this when** you are about to distill a detector, to check that SAM 3 finds your animal
from a few words.<br>
**Where:** an experiment › **Models** › **＋ Distill new model** › **Test prompts**

1. Click **Models** in the list on the left, then **＋ Distill new model**.
2. **Model type:** choose **Detector (boxes, masks)**.
3. Under **Classes**, type the name to give what it finds in the first box, and the words SAM 3
   should look for, the **text prompt**, in the second.
4. Click **Test prompts**.
5. In the window that opens, click **Run prompt test**.

SAM 3 looks for the prompt on a few frames of the first recording and shows what it found. The
first test in a window takes a minute, while SAM 3 loads. Later tests in the same window start
at once: SAM 3 stays loaded until you close the window. SAM 3 is the model you set up in
[Configure Detail](../user-guides/configure.md).

![The prompt test window: the recording box1, the prompt mouse, 6 sample frames, the confidence slider at 0.5 showing 6 of 1200 found, and the results, each frame with the mouse outlined. Numbered markers sit on every control.](../assets/user-guides/single-animal/detect/prompt-test.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Recording** | Which recording to take frames from. |
| 2 | **Candidate prompts** | The words to try, one set per line. Several lines are tested side by side, to compare them. |
| 3 | **Sample frames** | How many frames to try. |
| 4 | **Run prompt test** | Runs SAM 3 on the frames. The first test in a window takes a minute, while SAM 3 loads. Later ones don't. |
| 5 | **Detection confidence threshold** | Hides what SAM 3 found below this confidence, to see which cutoff leaves only the animal. Beside it, how many are shown. |
| 6 | **Threshold** | The same cutoff, to type in. |
| 7 | **Scrollbar** | Scrolls the results: each frame with what SAM 3 found outlined, and how many it found. |
| 8 | **Close** | Closes the window and frees the memory SAM 3 used. Nothing is saved. |

**Check:** on every frame, the animal is outlined, and nothing else is.

### If the prompt test doesn't work

- **The animal is missed on some frames:** try other words, each on its own line, such as
  `white mouse` or `rodent`, and run again to compare. Keep the window open while you try
  them, so SAM 3 loads once. Use the line that finds the animal on the most frames in
  **Text prompt**.
- **Something else is outlined too,** such as a reflection or a lever: raise the **Detection
  confidence threshold** (5) until only the animal is left. Use that value as the distill's
  **Confidence threshold** under **Advanced Settings**.

### If your animal wears a tether, cable or patch cord

A detector can learn the cable as a faint piece of the animal, and tracking then adds it to the
animal's outline. To prevent that, type this in **Negative prompt** under **Advanced
Settings**:

```text
cable
```

SAM 3 then labels the cable as something else, the detector learns it apart from the animal,
and it never reports it.

Click **Test prompts** again: a second column shows what `cable` finds. It should outline the
cable and no part of the animal, such as its tail. With SAM 3, `cable` finds a tether where
`tether` finds nothing.

## Distill a fast detector

**Use this when** you want a fast detector for your animal, taught by SAM 3.<br>
**Where:** an experiment › **Models** › **＋ Distill new model**

SAM 3 finds animals from a few words, but it is slow. So SAM 3 labels a few hundred frames, a
small fast model learns from them, and that fast model detects every frame. [Test the
prompt](#test-a-detection-prompt) first.

1. Click **Models** in the list on the left, then **＋ Distill new model**, unless the dialog
   is still open from testing the prompt.
2. **Model type:** choose **Detector (boxes, masks)**, and type a **Name** for the model.
3. **Recordings:** leave none selected to use every recording that has video.
4. **Frames to label:** set how many frames SAM 3 labels (see [Frames to
   label](#frames-to-label)).
5. **Classes:** type the class name and the text prompt you tested. Give each class its own
   name and prompt; a row left blank is ignored.
6. Click **▶ Advanced Settings**, and set **Batch size** for your GPU (see [Batch size and
   your GPU](#batch-size-and-your-gpu)). Leave the others as they are.
7. Click **Distill**.

The dialog closes and the distill's own page opens. It labels the frames first, then trains.

**Check:** the status says **complete**, and the line under the curve says the best mAP50 is
high, above about 0.9.

### What mAP50 means

mAP50 says how often the model's box matches the teacher's on the frames kept back from
training: 1.0 is always. Above about 0.9, the model finds the animal as well as SAM 3 did. The
curve rising quickly, then flattening, is normal. The model kept is the one from the best
epoch, not the last.

### Frames to label

Set **500** for a GPU in your own computer. It starts at 1000, which takes twice as long to
label for little gain on a few short videos.

### Batch size and your GPU

**Batch size** is how many frames the model trains on at once. A bigger batch trains faster
but needs more GPU memory. It starts at **32**, which needs a GPU of about 16 GB. On a smaller
GPU, lower it:

| GPU | Batch size |
|---|---|
| 8 GB | 8 |
| 12 GB | 16 |
| 16 GB | 32 (the default) |
| 24 GB or more | 48 |

These are for the default **Student** (`yolo11s-seg.pt`) and **Image size** (640). A larger
student or image size needs more memory for the same batch, so use a smaller batch with them.

#### Where these numbers come from

On an 8 GB GPU, a batch of 8 used about 4 GB of GPU memory, and a batch of 32 needed about
9.3 GB: about a quarter of a gigabyte more for each frame in the batch. The table keeps a third
or more of each GPU's memory spare, because your screen and other programs use some too.

With a few hundred labeled frames, a batch bigger than about 32 makes little difference,
because one pass through the frames is only a handful of batches.

### If the distill doesn't work

- **The best mAP50 stays low, under about 0.7:** the labels were poor. [Test the
  prompt](#test-a-detection-prompt) again, find a better one, and distill again.
- **Training is very slow, or stops with out of memory:** the batch is too big for your GPU.
  Stop the run with **Cancel distill**, then [train again with a smaller
  batch](#train-again-with-a-smaller-batch). The labeling does not need to run again.
- **The run stops with an error during labeling:** SAM 3 is not set up. See [Configure
  Detail](../user-guides/configure.md#5-install-the-sam-3-backend).
- **The distill stopped partway** (an error, or your computer slept): open it from **Models** ›
  **Distill runs** and click **Resume distill**. A finished labeling stage is kept, and a
  training that stopped carries on from its last checkpoint. One that stopped before its first
  checkpoint starts again, as a new model.

### The distill run's page

![The finished distill run's page: name mouse detector, status complete, its label and train stages, and the training curve rising to about 0.96 mAP50, with the best epoch marked. Numbered markers sit on every control.](../assets/user-guides/single-animal/detect/distill-run.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Training curve** | Folds the curve away or opens it again. The curve shows how well the model does on the held-back frames after each epoch; the circle marks the best. |
| 2 | **Open trained model →** | Opens the model's own page: its name, its classes, and how well it did. |
| 3 | **Delete distill run** | Deletes this run's record. The trained model stays. |

While the run is going, the page also shows a progress bar for each stage, **Cancel distill**,
and, once training starts, **Stop and keep**: it finishes the current epoch and keeps the best
model so far, for when the curve has flattened out. The **Notes** button at the top of the
window opens a notes box for the run.

### The Models page

![The experiment's Models page with no models yet, and the Distill new model button highlighted. Numbered markers sit on every control.](../assets/user-guides/single-animal/detect/models-empty.png)

| # | Control | What it does |
|---|---|---|
| 1 | **＋ Distill new model** | Makes a fast model, by labeling frames with a teacher and training on them. It makes keypoint models too ([Orient with keypoints](keypoints.md)). |
| 2 | **Train from dataset…** | Trains a model again from frames already labeled, for example with a smaller **Batch size** (see [Train again with a smaller batch](#train-again-with-a-smaller-batch)). Grayed out until a distill has labeled frames. |

### The Distill new model dialog

![The Distill new model dialog filled in for a mouse detector: model type Detector, the name mouse detector, the Top-down demo experiment, the three recordings, teacher sam3, 500 frames to label, student yolo11s-seg.pt, and one class named mouse with the prompt mouse. Numbered markers sit on every control, and Distill is highlighted.](../assets/user-guides/single-animal/detect/distill-dialog.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Model type** | **Detector** finds the animal and outlines it. **Keypoints** makes a keypoint model instead. |
| 2 | **Name** | The new model's name. |
| 3 | **Experiment** | Which experiment's recordings to learn from. |
| 4 | **Recordings** | The recordings to label frames from. Click to select some; none selected means every recording with video. A recording without video is grayed out, and the label says how many have video. |
| 5 | **Teacher** | The model that labels the frames. `sam3` is the one that finds an animal from words. |
| 6 | **Teacher size** | A size of the teacher, for a teacher that comes in sizes. SAM 3 has one, so this is grayed out. |
| 7 | **Frames to label** | How many frames the teacher labels, spread across all the recordings. The line under it says whether the dialog is ready to start. |
| 8 | **Student** | The fast model that learns from the labels. `yolo11s-seg.pt` is a small one that outlines as well as boxes. |
| 9 | **Advanced Settings** | Opens the rest of the settings, shown below. Their values work as they are, except **Batch size**. |
| 10 | **Class name** | The label stored on each animal found. |
| 11 | **Text prompt** | The words SAM 3 searches for. Often the same as the class name. |
| 12 | **−** | Removes this class. |
| 13 | **Add class** | Adds another class, for a second kind of thing to find. |
| 14 | **Test prompts** | Tries the prompt on a few frames, without starting anything. See [Test a detection prompt](#test-a-detection-prompt). |
| 15 | **Distill** | Starts the distill. |
| 16 | **Cancel** | Closes the dialog without starting anything. |
| 17 | **?** | A short explanation of the setting beside it. |

### Advanced Settings for the distill

![The Distill dialog scrolled to Advanced Settings: frame sampling, confidence threshold, validation split, background share, minimum contour area and negative prompt; the backend and the GPUs for labeling and for training, each on Any free GPU with a tick box for each of the computer's two GPUs; and the training parameters epochs, batch size 8, image size and patience, with Batch size highlighted. Numbered markers sit on every setting.](../assets/user-guides/single-animal/detect/distill-advanced.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Frame sampling** | How the frames to label are picked. **stratified** spreads them evenly through each video; **uniform** picks them at random. |
| 2 | **Confidence threshold** | How sure SAM 3 must be to keep what it found. |
| 3 | **Validation split** | The share of labeled frames kept back to test the trained model on, rather than trained on. |
| 4 | **Background share** | The largest share of frames where SAM 3 found nothing that are kept, so the model learns what an empty frame looks like. |
| 5 | **Min contour area** | Outlines smaller than this many pixels are dropped as noise. |
| 6 | **Negative prompt** | Something touching the animal that is not the animal, such as a tether's cable. Empty for none. See [If your animal wears a tether](#if-your-animal-wears-a-tether-cable-or-patch-cord). |
| 7 | **Label backend** | Where SAM 3 labels the frames: **cuda** is your computer's GPU. |
| 8 | **Label GPUs** | Which GPUs the labeling may use. **Any free GPU**, where it starts, takes whichever is free. Or tick one or more of your computer's GPUs, listed by the numbers `nvidia-smi` and `detail doctor` show. |
| 9 | **Train backend** | Where the fast model trains. |
| 10 | **Train GPUs** | Which GPUs the training may use. Tick the same ones as for labeling, or leave either on **Any free GPU**. |
| 11 | **Epochs** | How many times the training goes through all the labeled frames, at most. |
| 12 | **Batch size** | How many frames it trains on at once. See [Batch size and your GPU](#batch-size-and-your-gpu). |
| 13 | **Image size** | The size, in pixels, frames are shrunk to for training. |
| 14 | **Patience** | Stop early if the model has not improved for this many epochs. |
| 15 | **?** | A short explanation of the setting beside it. |

## Train again with a smaller batch

**Use this when** a distill's training is very slow or stops with out of memory, and you want to
train again from the frames it already labeled.<br>
**Where:** an experiment › **Models** › **Train from dataset…**

The batch is too big for your GPU. The labeling does not need to run again.

1. On the distill run's page, click **Cancel distill**, if it is still running.
2. Click **Models** in the list on the left, then **Train from dataset…**.
3. Type a **Name**, and choose the distill's labeled frames in **Dataset**.
4. Click **▶ Advanced Settings**, and set a smaller **Batch size** (see [Batch size and your
   GPU](#batch-size-and-your-gpu)).
5. Click **Train**.

**Check:** the new model is in the **Models** table, and when training is done its status says
**complete**.

### How to tell on Windows

On Windows a batch that does not fit does not stop with an error. Training slows to a crawl
instead, minutes per batch, because Windows moves the overflow into ordinary memory. Task
Manager's **Performance** tab shows it: the GPU's **Dedicated GPU memory** is full and **Shared
GPU memory** fills up.

## Use a detector in other experiments

**Use this when** another experiment is filmed on the same setup, and you want to use a
detector you trained without distilling again.<br>
**Where:** an experiment › **Models** › a model › **Promote to global**

A trained model belongs to the experiment it was trained in. Promoting it makes it usable in
every experiment on your computer.

1. Click **Models** in the list on the left, then double-click the model. (From a distill
   run's page, click **Open trained model →** instead.)
2. Click **Promote to global**.
3. Type a name for the global model, and click **OK**.

**Check:** the model is in the **Model** list when you [detect the animal on every
frame](#detect-the-animal-on-every-frame) in any experiment on your computer, and in the
Model manager's **Global models** table.

## Detect the animal on every frame

**Use this when** you have a detector and want the animal found on every frame of your
recordings, before you track it.<br>
**Where:** an experiment › **Processing pipeline** › **New run** › **1. Detection**

**Detection** finds the animal in every frame: a box around it and an outline of its body,
called a **mask**.

1. Click **Processing pipeline** in the list on the left, then **New run**.
2. **Module:** choose **1. Detection**.
3. Click **Select all** to tick every recording.
4. **Model:** choose your detector.
5. Leave the rest as it is, and click **Run**.

The run's page opens. The run joins the queue of your computer: when another run has the GPU,
the page says `waiting for a GPU`, and the run starts by itself when the GPU is free (see
[Manage the queue](#manage-the-queue)).

**Check:** every recording's **Status** says **complete**. Click each row and read the line
over the video: the animal should be found on nearly every frame. A recording with far fewer
than the others needs a look: click **›** on it to see its detections on the video.

### If detection doesn't work

- **A recording failed:** open the run, and the row says why. **Run details** has the full
  error. Fix the cause, then click **Retry N incomplete recordings** on the run's page. It runs
  only the recordings that did not finish, into the same run, and leaves the finished ones
  alone. Each one starts again from its beginning. This works the same for detection and
  tracking.
- **You closed Detail while a run was going:** the run carried on. Open the experiment again
  and the run's page shows where it stands.

### The Processing pipeline page

![The Processing pipeline page with a detection run and a tracking run in its table, and the New run button highlighted.](../assets/user-guides/single-animal/detect/pipeline.png)

| # | Control | What it does |
|---|---|---|
| 1 | **New run** | Starts a detection, tracking, keypoint or embedding run. |
| 2 | **The runs** | Every run in the experiment, with its module, how many recordings, its status and when it started. Double-click a row, or click **›**, to open the run. |

### The Launch a processing run dialog

![The Launch a processing run dialog for detection: module 1. Detection, all three recordings ticked, the model mouse detector, confidence threshold 0.5, use every 1 frame, and Run highlighted. Numbered markers sit on every control.](../assets/user-guides/single-animal/detect/launch-detection.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Module** | What to run. They are listed in order: detection, tracking, the keypoint steps, and embedding. |
| 2 | **Start from** | Fills the form from a previous run's settings, to run again with the same settings or a small change. **Defaults** is the usual settings. |
| 3 | **Recordings** | The recordings to run on. A recording a module cannot run on yet is grayed out. |
| 4 | **Select all** | Ticks every recording. |
| 5 | **Clear** | Unticks them. |
| 6 | **Model** | The detector. Your distilled model, or `sam3` to detect every frame with SAM 3 itself, which is much slower. |
| 7 | **Confidence threshold** | How sure the model must be to keep a detection. |
| 8 | **Use every** | Detect every frame (1), or every second frame (2), and so on. Every frame is best: later steps can use fewer, but never more. |
| 9 | **Test detection** | Tries the model on a few frames first, like **Test prompts**. |
| 10 | **Advanced Settings** | Opens 3 more settings, shown below. |
| 11 | **Run** | Adds the run to the queue, where it starts in its turn. Grayed out until a recording is ticked and the form is complete: point at it to see what is missing. |
| 12 | **Cancel** | Closes the dialog without starting anything. |
| 13 | **?** | A short explanation of the setting beside it. |

### Advanced Settings for detection

![The detection dialog's Advanced Settings: batch size 4, backend cuda, and GPUs on Any free GPU with a tick box for each of the computer's two GPUs. Numbered markers sit on each setting.](../assets/user-guides/single-animal/detect/launch-detection-advanced.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Batch size** | How many frames the model looks at at once. 4 fits an 8 GB GPU; it only changes the speed. |
| 2 | **Backend** | Where it runs: **cuda** on your computer's GPU. |
| 3 | **GPUs** | Which GPUs the run may use. **Any free GPU**, where it starts, takes whichever is free. On a computer with more than one, tick the ones this run may use. |

### The detection run's page

The line over the video counts what the run found in the chosen recording: how many
detections, on how many of its frames, and the most on one frame. The strip under the controls
shows how many were found along the whole recording.

![The detection run's page: run_001, detection, complete, with the run details and a results table of box1, box2 and box3, each complete. Under it, box1's video with the mouse outlined, a count of what was found, and the Run tracking button. Numbered markers sit on every control.](../assets/user-guides/single-animal/detect/detection-run.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Run details** | Opens the settings the run was made with, and where it ran. |
| 2 | **Results** | One row per recording, with its own id for this run and its status. Click a row to see its detections underneath; double-click it, or click **›**, to open that recording's detections on a page of their own. |
| 3 | **The slider** | Moves through the chosen recording's video. |
| 4 | **Play** | Plays the video with its detections drawn on. |
| 5 | **Speed** | How fast **Play** plays. |
| 6 | **Prev frame** | Steps one frame back. |
| 7 | **Next frame** | Steps one frame forward. |
| 8 | **Masks** | Draws each detection's outline. Untick it to see the boxes alone, and to play faster. |
| 9 | **Frame number** | The frame shown. Type a number and press ++enter++ to go there. |
| 10 | **Run tracking →** | Opens the launch dialog for tracking, with this run chosen. See [Track the animal](#track-the-animal). |
| 11 | **Delete run** | Deletes the run and its results, after asking. A run that a later run was made from cannot be deleted until that one is. |

While the run is going, **Cancel run** takes the place of **Delete run**: it stops the run, and
recordings already finished keep their results. While the run still waits in the queue, the page
has **Remove from queue** and **Pause** instead (see [A run's page while it
waits](#a-runs-page-while-it-waits)). If a recording failed or was canceled,
**Retry 1 incomplete recording** (or **Retry 2 …**) appears above **Delete run** (see [If detection
doesn't work](#if-detection-doesnt-work)).

### A recording's detections

The same player as on the run's page, on a page of its own.

![A recording's detection result: the video with the mouse outlined, a frame scrubber, and the strip of how many were found along the recording. Numbered markers sit on every control.](../assets/user-guides/single-animal/detect/detection-result.png)

| # | Control | What it does |
|---|---|---|
| 1 | **The slider** | Moves through the video. |
| 2 | **Play** | Plays the video with its detections drawn on. |
| 3 | **Speed** | How fast **Play** plays. |
| 4 | **Prev frame** | Steps one frame back. |
| 5 | **Next frame** | Steps one frame forward. |
| 6 | **Masks** | Draws each detection's outline. |
| 7 | **Frame number** | The frame shown. Type a number and press ++enter++ to go there. |

## Track the animal

**Use this when** a detection run is complete, to join its detections frame by frame into one
animal followed through each video.<br>
**Where:** a detection run's page › **Run tracking →**

Everything after this stage works from the tracking.

1. Open the detection run: **Processing pipeline** in the list on the left, then double-click
   its row.
2. Click **Run tracking →**. The launch dialog opens with **2. Tracking** and the detection run
   chosen.
3. Click **Select all**.
4. **Field of view:** choose the field of view you drew in [Draw the field of
   view](set-up-a-recording.md#draw-the-field-of-view). Left on **(whole frame)**, tracking
   ignores it.
5. Leave the rest as it is, and click **Run**.

Tracking takes seconds, on the processor rather than the GPU, so it does not wait for one. Its page looks like the detection
run's.

**Check:** every recording's status says **complete**. Click **›** on a recording: the animal
is outlined on every frame where it is inside the field of view.

### If tracking doesn't work

- **The animal is missing from stretches of the video:** it was outside the field of view, or
  the detector missed it there. Check the field of view covers everywhere the animal goes,
  including when it rears against a wall.
- **A recording failed, or you closed Detail while a run was going:** the same as for
  detection. See [If detection doesn't work](#if-detection-doesnt-work).

### The tracking dialog

![The Launch a processing run dialog for tracking: module 2. Tracking, all three recordings ticked, the detection run, the anchor_tracker, the field of view chosen and highlighted, and use every 1 frame. Numbered markers sit on every control.](../assets/user-guides/single-animal/detect/launch-tracking.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Module** | What to run, here **2. Tracking**. |
| 2 | **Start from** | Fills the form from a previous run's settings. |
| 3 | **Recordings** | The recordings to track. |
| 4 | **Select all** | Ticks every recording. |
| 5 | **Clear** | Unticks them. |
| 6 | **Detection run** | Which detection to track. It shows how many of the ticked recordings that run covers. |
| 7 | **Tracker** | How detections are joined into an animal. **anchor_tracker** follows one animal per video. |
| 8 | **Field of view** | Keep only what is inside this field of view, with how many of the ticked recordings have it. **(whole frame)** keeps everything. |
| 9 | **Use every** | Track every frame the detection run detected, or fewer. |
| 10 | **Advanced Settings** | Opens the tracker's 6 settings, shown below. |
| 11 | **Run** | Adds the run to the queue, where it starts in its turn. Grayed out until a recording is ticked and the form is complete: point at it to see what is missing. |
| 12 | **Cancel** | Closes the dialog without starting anything. |
| 13 | **?** | A short explanation of the setting beside it. |

### Advanced Settings for tracking

![The tracking dialog's Advanced Settings: number of subjects, minimum detection confidence, secondary confidence, fragment overlap, maximum secondary detections and require contiguous mask. Numbered markers sit on each setting.](../assets/user-guides/single-animal/detect/launch-tracking-advanced.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Number of subjects** | How many animals to follow. This tracker follows one. |
| 2 | **Min detection confidence** | The lowest confidence a detection needs to be the animal. |
| 3 | **Secondary confidence** | The lowest confidence for a smaller piece of the same animal, such as a tail found on its own, to be joined to it. |
| 4 | **Fragment overlap** | How much a piece must overlap the animal to be joined to it. |
| 5 | **Max secondary detections** | The most pieces joined to the animal on one frame. |
| 6 | **Require contiguous mask** | Only accept an animal whose outline is one piece. Usually leave this off. |

These confidences start below the detection run's own **Confidence threshold**, so lowering
them adds nothing: the detection run already dropped everything under its threshold. That is
expected with the defaults, and you can leave them.

### The tracking run's page

![The tracking run's page: run_002, tracking, complete, with a results table of the three recordings, box1's track on the video, and buttons to run the next steps. Numbered markers sit on every control.](../assets/user-guides/single-animal/detect/tracking-run.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Run details** | Opens the settings the run was made with. |
| 2 | **Results** | One row per recording. Click a row to see its track underneath; click **›** to open it on a page of its own. |
| 3 | **The slider** | Moves through the chosen recording's video. |
| 4 | **Play** | Plays the video with the track drawn on. |
| 5 | **Speed** | How fast **Play** plays. |
| 6 | **Prev frame** | Steps one frame back. |
| 7 | **Next frame** | Steps one frame forward. |
| 8 | **Masks** | Draws the animal's outline. |
| 9 | **Frame number** | The frame shown. |
| 10 | **Run keypoint_detect →** | Starts keypoint detection from this tracking ([Orient with keypoints](keypoints.md)). |
| 11 | **Run embedding →** | Starts embedding from this tracking ([Generate pose embeddings](embedding.md)). |
| 12 | **Delete run** | Deletes the run and its results, after asking. |

The page also has **Export…**, at the top right: see [Save the tracks as
files](#save-the-tracks-as-files).

### A recording's track

The line above the video says how much of the recording the animal was followed: how many
frames, how many gaps, and the longest gap. The lower strip under the controls marks the frames
with no animal: taller means more lost in that part of the recording. Click it to jump there.

![A recording's tracking result: the video with the tracked mouse outlined, a frame scrubber, and the strips of where the animal was found and where it was lost. Numbered markers sit on every control.](../assets/user-guides/single-animal/detect/tracking-result.png)

| # | Control | What it does |
|---|---|---|
| 1 | **The slider** | Moves through the video. |
| 2 | **Play** | Plays the video with the track drawn on. |
| 3 | **Speed** | How fast **Play** plays. |
| 4 | **Prev frame** | Steps one frame back. |
| 5 | **Next frame** | Steps one frame forward. |
| 6 | **Masks** | Draws the animal's outline. |
| 7 | **Frame number** | The frame shown. Type a number and press ++enter++ to go there. |

## Manage the queue

**Use this when** you have started more runs than your computer can do at once, and want to see
what waits and why, or change what runs next.<br>
**Where:** **Active processes**, at the top of the window

Every run you start joins a queue and starts when a GPU is free: one run on each GPU at a
time, in the order you added them. A run that needs no GPU, such as tracking, starts beside
them. On a Mac the GPU runs one piece of work at a time. The queue goes on with Detail closed.

1. Click **Active processes**, at the top of the window.
2. Read the **Runs** table from the top. **order** is each run's place, and **status** says
   how far along a run is, or why it waits.
3. Click the run you want to change.
4. Click **Move up** or **Move down** to change which run gets the next free GPU, or **Pause**
   to hold the run back and **Resume** to let it go again.
5. To hold everything back, click **Pause queue**. What is running finishes, and nothing more
   starts until you click **Resume queue**.

**Check:** the line above the table counts what runs and what waits, such as `Queue: running.
1 running, 2 waiting.`, and the rows are in the order they will start.

From a terminal, the same is done with `detail queue` ([Using the CLI](../cli.md)).

### Take a waiting run out of the queue

A run that has not started is removed from its own page, because removing it deletes it.

1. Double-click the run's row. Its page opens.
2. Click **Remove from queue**.
3. Answer **Yes**. The run is deleted, and its settings are not kept.

A retry that waits is taken out the same way: the run and its earlier results stay. Once any
part of a run has started, **Remove from queue** is grayed out: click **Cancel run** instead,
on the run's page or under the table.

### Start a run on a GPU another program is using

Detail does not start a run on a GPU that another program is using, so the two do not run out
of memory together. The run's **status** then reads `waiting for GPU 0, in use by another
program`, with that GPU's number, and it starts by itself when the other program is done.
To start it now:

1. Click the run's row.
2. Click **Start anyway**. Detail says how much of that GPU's memory is in use, and asks.
3. Answer **Yes**.

The run may then use that GPU until it ends. A retry of it waits again.

### After the computer restarts

Runs that were waiting carry on by themselves the next time you open Detail. A run that was
going when the computer restarted is not started again by itself: a line under the top buttons
says `1 run was cut off by a restart. Resume it to run it again.`

1. Click **Show Active processes →** on that line.
2. Click **Resume cut-off runs**, beside the queue's line. Each cut-off run goes to the front
   of the queue and runs again.
3. To drop one instead, click its row, then **Cancel run**.

A detection, tracking, keypoint or embedding run does its unfinished recordings again from
their start; recordings that had finished are kept. A training carries on from its last
checkpoint.

### The Active processes screen

![The Active processes screen with a full queue: the queue's line above the Runs table, five runs in order with their status (one running on GPU 0, one waiting for a GPU, one waiting for a GPU another program is using and selected, one paused, one cut off by a restart), one failed run with no order, and the buttons under the table. Numbered markers sit on every control.](../assets/user-guides/queue/active-processes.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Pause queue** | Nothing more starts; what is running finishes. It then reads **Resume queue**. |
| 2 | **Resume cut-off runs** | Runs again every run a restart cut off. Shown only while there is one. |
| 3 | **Queue settings…** | How many runs that need no GPU may run at once. |
| 4 | **The Runs table** | The queue, in order, then the runs that failed or were canceled. Click a row to select it; double-click it to open the run's page. |
| 5 | **Move up** | Moves the selected run one place towards the front. |
| 6 | **Move down** | Moves it one place back. |
| 7 | **Pause** | Holds the selected run back. On a paused run it reads **Resume**. |
| 8 | **Start anyway** | Starts a run that waits for a GPU another program is using, after asking. |
| 9 | **Cancel run** | Cancels the selected run, after asking. Grayed out while nothing of the run has started. |

A button that does not apply to the selected run is grayed out: point at it to see why.
**Exports** and **Imports**, under the table, list files being written out and videos being
copied in. Every column, status and message is described in [App
screens](../gui.md#active-processes).

### A run's page while it waits

![A tracking run's page while the run waits: the line waiting for a GPU, number 2 in the queue, with Remove from queue and Pause beside it, the run's status pending, Run details, and Cancel run grayed out. Numbered markers sit on every control.](../assets/user-guides/queue/waiting-run.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Remove from queue** | Takes the run out of the queue and deletes it, after asking. Grayed out once any part of the run has started. |
| 2 | **Pause** | Holds the run back. It then reads **Resume**. |
| 3 | **Run details** | Opens the settings the run was made with. |
| 4 | **Cancel run** | Stops a run that is going. Grayed out while nothing of it has started: use **Remove from queue**. |

The line beside the buttons says why the run waits, and its place in the queue. The empty bar
under it fills once the run starts.

### If a run does not start

The run's **status** in the **Runs** table says why it waits. Each reason is listed in [App
screens](../gui.md#active-processes), and [Troubleshooting](../troubleshooting.md) has what to
do about the ones that do not end by themselves.

## Save the tracks as files

**Use this when** you want to take the tracking out of Detail, for your own analysis.<br>
**Where:** a tracking run's page › **Export…**

**Export…** writes one run's results to a folder you choose.

1. Open the tracking run's page, and click **Export…**, at the top right.
2. **Save to:** click **Choose** and pick a folder. Detail makes a new folder inside it for
   this export, named under **Creates**, so one export never overwrites another.
3. Tick **Tracks**, the animal's position on every frame.
4. **Recordings:** the recording selected on the run's page is ticked. Click **All** for every
   recording.
5. Click **Export**.

![The Export dialog on the tracking run: a folder to save to, the folder it will create, Tracks ticked, the rows a tracking run cannot write grayed out, box1 ticked under Recordings, and the estimate. Numbered markers sit on every control.](../assets/user-guides/single-animal/detect/export-tracks.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Save to** | The folder the export goes in. |
| 2 | **Choose** | Picks that folder. |
| 3 | **The grayed-out rows** | What other kinds of run write, such as keypoints. Each says which run it comes from. |
| 4 | **Tracks** | One spreadsheet per recording, a row per frame, with the box around the animal and the center of its outline. It is the same `tracks.csv` as [Export location data](location-export.md) writes, without the region and point files. |
| 5 | **Performance report** | Which computer the run ran on, and how long each part took. |
| 6 | **All** | Ticks every recording. |
| 7 | **None** | Unticks them. |
| 8 | **Recordings** | The recordings to export. |
| 9 | **Export** | Starts the export. |
| 10 | **Cancel** | Closes the dialog without exporting anything. |

**Estimate** says how big the export will be, how long it will take, and how much space is free
in the folder you chose.

The export runs in the background, so you can keep working. A strip under the top bar says it
started; click **Show Active processes →** on it to follow the export.

**Check:** when the export is done, its page in **Active processes** has **Open folder**.

### The animal's outlines

The animal's outlines, **Masks**, are exported the same way from the detection run's page.
