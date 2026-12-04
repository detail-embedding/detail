# Before you start

Your first experiment takes one example experiment, with **one animal in each video**, from
videos to behaviors in the Detail app, one chapter at a time. No programming is needed.
{ .lead }

First [install Detail](index.md), once per computer, then [configure it](configure.md). The
chapters come after that.

## The path

Each box is one chapter. Click a box to open it. The first tag says where the chapter works in
Detail: the button along the top, then the page in the list on the left. A **GPU** tag means
the chapter's heavy work runs on your computer's GPU, and takes a while.

<div class="guide-flow" markdown>

1. [Create an experiment and add recordings](single-animal/create-an-experiment.md) <span class="where where-app">Experiments › Recordings</span> <span class="note">Bring your videos in and describe each recording.</span>
2. [Set up each recording](single-animal/set-up-recordings.md) <span class="where where-app">Experiments › Recordings › a recording</span> <span class="note">Draw where the animal can be, and how big things are.</span>
3. [Detect and track](single-animal/detect-and-track.md) <span class="where where-app">Experiments › Models</span> <span class="where where-app">Experiments › Processing pipeline</span> <span class="where where-gpu">GPU</span> <span class="note">Find the animal in every frame, and follow it.</span>
4. [Keypoints](single-animal/keypoints.md) <span class="where where-app">Experiments › Models</span> <span class="where where-app">Experiments › Processing pipeline</span> <span class="where where-gpu">GPU</span> <span class="note">Place body points on the animal: nose, paws, tail base.</span>
5. [Embedding](single-animal/embedding.md) <span class="where where-app">Experiments › Processing pipeline</span> <span class="where where-gpu">GPU</span> <span class="note">Describe what the animal looks like in each frame, for the analyses.</span>
6. [Location export](single-animal/location-export.md) <span class="where where-app">Experiments › Analysis</span> <span class="note">Where the animal is on every frame, against your regions and points, as spreadsheets.</span>
7. [Behavior scan](single-animal/behavior-scan.md) <span class="where where-app">Experiments › Analysis</span> <span class="note">Find a behavior you can name, from a few examples.</span>
8. [Clustering](single-animal/clustering.md) <span class="where where-app">Experiments › Analysis</span> <span class="note">Let Detail group frames into behaviors you have not named yet.</span>


Chapters 1 to 5 build on each other: do them in order. Chapter 6 needs only chapters 1 to 3,
so it can come as soon as tracking is done. Chapters 7 and 8 both start from chapter 5, so do
either or both.

</div>

## What each chapter makes

Each chapter makes a **run**: a saved result that the next chapter starts from. Detection
finds the animal in each frame. Tracking joins those into one animal over time. Keypoints
place body points on it. Embedding turns each frame into a list of numbers that describes
the animal's posture, so that frames of the same behavior have similar numbers. Behavior
scan and clustering both work from those numbers.

Every run keeps the settings it was made with, so you can see later exactly how a result
was made, and start a new run from the same settings.

## What you need

<div class="fit" markdown>

- **Your videos**, one animal in each. A few minutes of video is enough to follow the guide.
  Common formats such as `.mp4` and `.avi` work.
- **Time.** The chapters with the GPU tag run for a while: from minutes for a short video to
  hours for a large experiment. You can keep using Detail while they run.
- **For a side view:** the whole animal in the picture, from the side.
  **For a view from above:** the whole floor of the arena in the picture.

</div>

## The example experiment

| | |
|---|---|
| Camera | above the arena, looking down |
| Recordings | 3, one mouse in each |
| Length | 5 minutes each |

Your own experiment will have its own names and settings. The guide says which choices depend
on your experiment and which you can leave as they are.

## A camera from above, or from the side

Every chapter follows the example, filmed from above. The guide works the same for a camera
beside the animal; [Side-view and isometric
recordings](single-animal/keypoints.md#side-view-and-isometric-recordings), in chapter 4, says
what changes:

- **The keypoints.** A view from above and a side view see different body points, so they
  use different skeletons (chapter 4).
- **Turning the animal.** Before describing each frame, Detail turns the animal to face one
  way: from above it turns the head to point right, from the side it flips the animal to
  face right (chapter 5).
- **What a behavior looks like.** Rearing, for example, is the animal standing up. From the
  side you see it stand; from above you see its outline shrink. Both can be found, from
  different evidence.

## Closing Detail while something runs

Runs carry on without Detail: detection, tracking, distills and the rest each run as
their own process, so you can close the window and open it again later to see how they
stand. **Video imports do not**: they run inside Detail, so closing it stops them, and
those recordings are marked **failed**. Leave Detail open until every import says
**ready**.

If you close Detail while something is running, it asks first, in a window called
**Still in progress**:

- **Cancel runs & quit** stops everything that is running, then closes.
- **Leave running & quit** closes and leaves the runs going. When only imports are
  running it says **Quit anyway**, because they stop either way.
- **Don't quit** keeps Detail open.

## How to read these guides

Each page is a list of numbered steps. Do them in order, and do not skip a step's check: it
tells you the step worked before you build on it.

- Grey boxes like the one below hold a command. Copy it with the button at the box's right
  edge, paste it into your terminal, and press ++enter++.

    ```
    echo hello
    ```

- The words before each command say where to type it, such as **In PowerShell** or **In
  the terminal**. When a step says **the same window**, use the window the previous
  step left you in: it depends on the folder or setting that step chose.
- **About this step** boxes explain what a step does and why. They are closed until you click
  them, and you can skip them.
- **If this doesn't work** boxes list what to try when a check fails.
- The first time a screen or dialog appears, its screenshot has numbered markers on every
  button and field, and a **What everything on this screen does** box under it says what each
  number does. Later chapters link back to it rather than repeat it.
