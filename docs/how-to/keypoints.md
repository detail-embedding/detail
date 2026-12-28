# Orient with keypoints

Mark body points for orientation, distill a fast keypoint model, and run keypoint detection and
tracking for your experiment.
{ .lead }

<div class="step-strip" markdown>

1. [Mark an example set](#mark-an-example-set)
2. [Set the score cutoff](#set-the-score-cutoff)
3. [Distill a keypoint model](#distill-a-keypoint-model)
4. [Place keypoints on every frame](#place-keypoints-on-every-frame)
5. [Track the keypoints](#track-the-keypoints)

</div>

Also here: [make your own skeleton](#make-your-own-skeleton) ·
[take keypoints to DeepLabCut, SLEAP or NWB](#take-keypoints-to-deeplabcut-sleap-or-nwb) ·
[work with a side-view or isometric recording](#work-with-a-side-view-or-isometric-recording)
{ .step-also }

## Make your own skeleton

**Use this when** you want points the presets do not have, such as the ears or the paws.
Make it before you make the example set.<br>
**Where:** **Keypoints manager** › **+ New skeleton**

A **skeleton** is the list of points to mark, the lines joining them, and which points are a
left/right pair. Detail comes with two presets: **Midline (3 points)** (`head`, `midpoint` and
`tail`) and **Midline (2 points)** (`head` and `tail`). **Midline (3 points)** is all the
later stages need: its head and tail give the heading the embedding turns each animal by.

1. Click **Keypoints manager** in the bar along the top of the window, then **+ New
   skeleton**.
2. Type the skeleton's **Name**.
3. Click the canvas once for each point, roughly where it sits on the animal.
4. After each click the new point is chosen. Type its name in **Point**, and press ++enter++.
5. Join the points with lines: click a point, then hold ++shift++ and click the next.
6. For each left/right pair, click the left point, set **Pair with** to its partner, and
   **Side** to `left`.
7. Click **Save**.

The picture adds the ears to the midline, for a mouse seen from above, in a skeleton named
`mouse 5-point`: `nose`, `left_ear`, `right_ear`, `back` and `tail_base`, with each ear joined
to the nose, then nose to back, and back to tail base.

![The New skeleton window: the name mouse 5-point and the five points drawn on the canvas, the nose at the top joined to both ears and to the back, then the tail base below; left_ear is chosen, paired with right_ear on the left side. Numbered markers sit on every control.](../assets/user-guides/single-animal/keypoints/new-skeleton.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Name** | The skeleton's name, as the **Skeleton** lists show it. |
| 2 | **Point** | The chosen point's name. Each name is used once. Lowercase with `_` instead of spaces, such as `tail_base`, keeps names easy to read in other screens. |
| 3 | **Pair with** | The point's partner on the other side of the body, such as the other ear. **(none)** for a point on the middle of the body. |
| 4 | **Side** | Which side of the body the point is on, for a paired point. |
| 5 | **Remove point** | Removes the chosen point. |
| 6 | **Save** | Saves the skeleton. Grayed out until it is valid, for example while two points share a name; the line above says what is wrong. |
| 7 | **Cancel** | Closes the window. With unsaved changes, it asks first. |

**Check:** the skeleton is listed in the Keypoints manager, and in the **Skeleton** list of
the **Distill new model** dialog and of **New example set…**. Choose it there.

### The canvas

The canvas shows the skeleton as you draw it. Click to add a point, drag one to move it,
right-click one to remove it, and ++shift++-click a second point to join or unjoin the two.
Scroll to zoom. Each point is drawn in its side's color: blue for a left point, vermillion for
a right one, green for the middle of the body. The point's **Side** setting names it too.

### Which points to choose

- **Pairs matter.** Marking the ears as a pair is how Detail keeps the left ear and the right
  ear apart, rather than letting them swap.
- **Choose points you can see.** A point hidden on most frames, such as a paw from above,
  gives the teacher little to learn from.
- **Plan for the heading.** [Generate pose embeddings](embedding.md) turns
  every animal by a heading made from front and back points, so include points at the front
  and the back of the body. With the five-point skeleton above, use `nose` as the front and
  `tail_base` as the back.
- **Mark in the list's order.** The marking window asks for the points in the order
  **Keypoints** lists them.

Filmed from the side or at an angle? The presets work there too: see [Work with a side-view or
isometric recording](#work-with-a-side-view-or-isometric-recording).

### The Keypoints manager

Skeletons are shared by every experiment on your computer. An example set, a keypoint run or
a model that uses one keeps its own copy, so changing a skeleton later never changes work
already done.

![The Keypoints manager: the + New skeleton button highlighted, and the table of skeletons with the two presets. Numbered markers sit on every control.](../assets/user-guides/single-animal/keypoints/keypoints-manager.png)

| # | Control | What it does |
|---|---|---|
| 1 | **+ New skeleton** | Opens an empty skeleton to draw. |
| 2 | **Import…** | Adds a skeleton from a `.yaml` file, for example one a colleague exported. |
| 3 | **The skeletons** | Every skeleton, with how many points it has and what uses it. **preset** ones come with Detail and cannot be changed; editing one saves a copy. Double-click a row to open it. |
| 4 | **Edit…** | Opens the chosen skeleton. A skeleton something uses keeps its points: an edit is saved as a new skeleton. |
| 5 | **Export…** | Saves the chosen skeleton to a file, to share it. |
| 6 | **Delete** | Deletes the chosen skeleton, after asking. Grayed out for a preset or a skeleton something uses. |

## Mark an example set

**Use this when** you are making a keypoint model: the teacher places points the way you
marked them on these frames.<br>
**Where:** Models › **＋ Distill new model** › **New example set…**

**Keypoints** are named points on the body, such as the head, the middle of the back and the
base of the tail: they say which way the animal faces and how its body bends. You mark them
by hand on a few frames, and Detail trains a fast model that places them on every frame.

An **example set** is a few frames on which you mark the points by hand. To mark other points,
such as the ears, first [make your own skeleton](#make-your-own-skeleton).

1. Click **Models** in the list on the left, then **＋ Distill new model**, and set **Model
   type** to **Keypoints**.
2. Click **New example set…**. Give the set a **Name**, choose the **Skeleton**, such as
   **Midline (3 points)**, and click **Create and mark frames**.
3. Next to **Add frames**, set how many frames, leave **Varied frames**, and click **Add
   frames**.
4. Click the first frame in **Example frames**. The video goes to it.
5. Click each point on the animal, in turn down the **Keypoints** list. When a point cannot
   be seen on this frame, press ++n++ (**Not visible**) instead.
6. Press ++d++ to go to the next example frame, and do the same, until every frame is marked.
7. Click **Use these frames**.

**Add frames** picks frames across all the recordings, where the animal is posed differently,
and lists them under **Example frames**. After each click the point is placed, and the next
point in **Keypoints** is highlighted.

**Check:** before you click **Use these frames**, every frame in **Example frames** says **all
marked**, and the line under the video says every keypoint is marked. Back in the **Distill
new model** dialog, the set is chosen under **Example set**, with how many of its frames are
fully marked beside it.

### Where the midline points go

With **Midline (3 points)**, click the tip of the nose for `head`, the middle of the back for
`midpoint`, and the base of the tail, where it leaves the body, for `tail`. When the head is
tucked under the body, mark `head` **Not visible**. Put each point on the same spot of the
body on every frame: the teacher learns what the picture looks like there.

### Left and right

Each point is drawn in its side's color: blue for a left point, vermillion for a right one,
green for the middle of the body, as every point of the presets is. In a skeleton of your own
with left/right pairs, **left and right are the animal's own**, not the picture's: from above,
with the nose pointing up the screen, the animal's left ear is on the left of the picture.

### What makes a good example set

- **Three or more frames** is recommended. With one or two, choose **DINOv3 patch matching** as
  the **Method** ([the two methods](#the-two-teaching-methods)). More frames of the same pose add
  little; frames of different poses add more. That is why **Varied frames** picks
  them. Recordings with many occlusions may need upwards of 50, and side-view and isometric ones
  more than from above: see [Work with a side-view or isometric recording](#work-with-a-side-view-or-isometric-recording).
- **Boxes that differ.** If your boxes differ in lighting or camera angle, make the
  frames from different boxes. **Varied frames** picks from every recording; check the
  list names the boxes you want.
- **Mark what you see.** If a point is hidden, mark it **Not visible** rather than guessing
  where it would be. The teacher learns from both.
- **To move a point,** drag it, or click it in **Keypoints** and click again on the video.

To add or fix frames later, choose the set in the **Distill new model** dialog and click
**Mark frames…**.

### Saving

Every click saves by itself, in the background. Closing the window while clicks are still
being saved loses nothing: they finish behind it. Quitting Detail first asks you to wait for
them.

### The New example set dialog

![The New example set dialog: the name mouse overhead and the skeleton. Numbered markers sit on every control.](../assets/user-guides/single-animal/keypoints/new-example-set.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Name** | The example set's name. |
| 2 | **Skeleton** | Which points to mark. It can be changed until the first point is placed, and is fixed after that. |
| 3 | **Create and mark frames** | Makes the set and opens the marking window. |
| 4 | **Cancel** | Closes the dialog without making a set. |

### The marking window

The marking window opens on the first recording.

![The marking window: the video of box3 at frame 2358 with the mouse's head, midpoint and tail placed and joined by the skeleton's lines, the keypoints list with every point placed or not visible, the controls to add frames, and the list of 11 example frames, each all marked. Numbered markers sit on every control.](../assets/user-guides/single-animal/keypoints/labeling.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Video** | Which recording to show. |
| 2 | **Track** | Which tracked animal the frame's points belong to. One animal: **track 0**. |
| 3 | **Skeleton** | The set's skeleton. Grayed out once a point is placed. |
| 4 | **Keypoints** | The points to place, and whether each is placed on this frame. Click one, or press its number, to place or move it next. |
| 5 | **Frames to add** | How many frames **Add frames** picks, across all the recordings. |
| 6 | **How to pick** | **Varied frames** picks postures that differ, the typical ones first. **Spread over time** picks frames evenly through the recordings. |
| 7 | **Add frames** | Adds that many frames to the set. |
| 8 | **Example frames** | The set's frames, and how much of each is marked. Click one to go to it, or press ++d++ and ++a++ for the next and previous. |
| 9 | **The slider** | Moves through the video. A tick on it marks each of the set's frames. |
| 10 | **Play** | Plays the video. |
| 11 | **Speed** | How fast **Play** plays. |
| 12 | **Prev frame** | Steps one frame back. |
| 13 | **Next frame** | Steps one frame forward. |
| 14 | **Frame number** | The frame shown. Type a number and press ++enter++ to go there. |
| 15 | **Remove frame** | Takes the highlighted frame out of the set. |
| 16 | **Point** | Clicking the video places a point. The only mark used today. |
| 17 | **Region** | A mark for later versions. Grayed out. |
| 18 | **Box** | A mark for later versions. Grayed out. |
| 19 | **Not visible (N)** | The highlighted point cannot be seen on this frame. |
| 20 | **Clear (Backspace)** | Removes the highlighted point from this frame. |
| 21 | **Use these frames** | Closes the window and chooses this set in the Distill dialog. |
| 22 | **Close** | Closes the window. The marks are already saved. |

## Set the score cutoff

**Use this when** you have marked an example set and want to check the teacher, or to choose
the **Score cut-off** yourself, before you distill.<br>
**Where:** Models › **＋ Distill new model** › **Test cut-off…**

The teacher gives each point it places a **score**: how sure it is of the spot. Points under
the **Score cut-off** are taught to the student as not visible. **DINOv3 convolutional head**
starts at 0.5, so you can leave the field as it is. **DINOv3 patch matching** has no default
cutoff, so with it **Distill** stays grayed out until you set one.

1. In the **Distill new model** dialog, with your example set chosen under **Example set**,
   click **Test cut-off…**, beside **Score cut-off**.
2. Wait for the teacher to place points on 12 frames. That can take a few minutes. The first
   time an example set is used, the convolutional head trains on it first: about a minute on a
   GPU, tens of minutes without one. The distill reuses what it learned.
3. Move the slider. The frames update as you slide.
4. Stop where most points are filled and sit on the right part of the body.
5. Click **Use this cut-off**.

**Test cut-off…** is grayed out, with the reason, until an example set is chosen and a
recording has tracking.

The picture was taken with **DINOv3 patch matching**, whose scores mean something else; the
controls are the same.

![The Test cutoff window: 12 frames with the teacher's points drawn, filled where they are taught and hollow where they are under the cutoff; the score cutoff slider at 0.75, with 34 of 36 points taught; and the check against your example clicks: a median of 20.7 pixels, 11.3% of body size, at or above the cutoff. Numbered markers sit on every control.](../assets/user-guides/single-animal/keypoints/test-cutoff.png)

| # | Control | What it does |
|---|---|---|
| 1 | **The slider** | Moves the cutoff. The frames update as you slide. |
| 2 | **Score cut-off** | The cutoff, to type in. Beside it, how many points are taught. |
| 3 | **Use this cut-off** | Closes the window and puts this cutoff in the Distill dialog. |
| 4 | **Another sample** | Draws 12 other frames. |
| 5 | **Close** | Closes the window without changing the cutoff. |

**Check:** on most frames, most points are filled and sit on the right part of the body.
Hollow points should be mostly the hard ones: a head tucked under the body while the animal
grooms, a tail base hidden as it rears, or an ear turned away. The dialog shows your cutoff in
**Score cut-off**.

### What the window shows

The teacher places points on 12 frames, the way the distill will. A filled point is taught
as visible; a hollow one is under the cutoff. The text under the slider checks the teacher
against your own marks: each example frame is placed from the others, and the distance to
your click is measured, for all the points and for each one.

### Reading the numbers

The median distance, in pixels and as a share of body size, says how far, typically, the
teacher's point was from the click you made. Quick example marks make it large. The student
only needs the teacher to be close, often: it learns from hundreds of frames, and the errors
average out.

If the points at or above the cutoff are much closer than those below it, the cutoff is
doing its job: raising it keeps fewer, better points.

### If the cutoff test doesn't work

- **Head and tail, or left and right, are swapped on many frames:** check the example set. A
  swap in your marks teaches the teacher a swap. Open it with **Mark frames…**, and look for
  frames where `head` sits on the tail, or a left point, such as the left ear, on the animal's
  right side.
- **Points are far off on one box only:** add a frame from that box to the example set.

## Distill a keypoint model

**Use this when** you have tracked the animal and want a fast model that places keypoints on
every frame.<br>
**Where:** Models › **＋ Distill new model** › **Keypoints**

You need tracking ([Detect and track](detect-and-track.md)) and an
[example set](#mark-an-example-set), which is made from this same dialog. Checking the
[score cutoff](#set-the-score-cutoff) first is recommended.

1. Click **Models** in the list on the left, then **＋ Distill new model**. Set **Model
   type** to **Keypoints** and type a **Name**.
2. Leave **Teacher** at **Keypoint method + example set**, with **Method** **DINOv3
   convolutional head** and **Size** **vit_large**. These are already chosen.
3. Check **Tracking**. It is already chosen when there is one, and says on how many
   recordings it is.
4. Set **Frames to label**. Fewer frames label faster: it starts at 1000, and 300 is plenty
   for a few short videos.
5. Choose your **Example set**, and check the **Score cut-off** with **Test cut-off…**.
6. Click **▶ Advanced Settings**, and set **Batch size** as for the detector ([Batch size and
   your GPU](detect-and-track.md#batch-size-and-your-gpu)).
7. Click **Distill**.

The dialog closes and the distill's page opens. The teacher labels the frames, the student
trains, and the student is registered as a keypoint method.

![The finished keypoint distill's page: name mouse keypoints, status complete, its label, train and register stages, and the training curve, with the best epoch marked. Numbered markers sit on every control.](../assets/user-guides/single-animal/keypoints/distill-run.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Training curve** | Folds the curve away or opens it again. The curve shows how well the student does on the held-back frames after each epoch; the circle marks the best. |
| 2 | **Open trained model →** | Opens the student's own page. |
| 3 | **Delete distill run** | Deletes this distill's record. The trained model stays. |

**Check:** the status says **complete**, and **Register** says **student in the keypoint
method picker**: the student is now a keypoint method for this experiment, named after the
distill.

### How a keypoint model is made

Detail makes a keypoint model the same way it makes a fast detector: by distilling. You mark
the points by hand on a few frames, an **example set**. A slow, careful **teacher** uses
those to place the points on a few hundred more frames. A small fast **student** model then
trains on the teacher's frames, and the student places keypoints on every frame of every
video. [Keypoints](../concepts.md#keypoints) in Core concepts says more.

### How this differs from SLEAP or DeepLabCut

In SLEAP or DeepLabCut, you mark the points by hand on hundreds of frames, and a network
trains on your marks. A new camera or setup usually needs more frames marked.

In Detail, from top-down or side-view recordings, you mark a few: three or more is
recommended. Isometric recordings, or recordings with many occlusions, may need upwards of 50
examples. The teacher reads each frame with DINOv3, a large
image model that has already learned what images look like, so a few marks are enough to teach
it where your points are. It places them on a few hundred frames, and the student trains on
those, so the hundreds of frames are marked for you.

### The two teaching methods

| | **DINOv3 convolutional head** | **DINOv3 patch matching** |
|---|---|---|
| How it places a point | Small networks, trained on your example frames, say where each point is | Puts each point where the picture looks most like the spot you marked |
| Example frames | Three or more; more frames of different poses keep helping | One or two; more add little |
| Before its first use | Trains once per example set: about a minute on a GPU, tens of minutes without one | Nothing to train |
| **Score cut-off** | Starts at 0.5 | None to start with: you set one |

The convolutional head is the default. When the example set has fewer than three marked frames,
a line under it says patch matching may do better; the choice stays yours. A cutoff chosen for
one method does not suit the other, so changing the method clears it.

### How the work compares

| | SLEAP or DeepLabCut | Detail |
|---|---|---|
| Frames you mark | Hundreds | Three or more; 50 or more for isometric or heavily occluded views |
| What trains on them | A network, on your marks | The teacher's small networks, on your marks; then the student, on the teacher's frames |
| Your time | Hours of marking | About 20 minutes |
| Points | As precise as your marking and training | Close, not exact |

Detail uses keypoints mainly to find which way the animal faces, for its egocentric
alignment ([Generate pose embeddings](embedding.md)), where close is enough.
If you need exact positions, for joint angles say, check them against frames you marked
yourself, as [Set the score cutoff](#set-the-score-cutoff) does. True pose estimation will
generally give more accurate keypoints, so choose your approach based on what your experiment
needs. Detail's points can be taken into SLEAP, DeepLabCut and the tools that read their
files: see [Take keypoints to DeepLabCut, SLEAP or NWB](#take-keypoints-to-deeplabcut-sleap-or-nwb).

### What mAP50 means here

mAP50 says how often the student finds the animal's pose where the teacher put it, on frames
kept back from training: 1.0 is always. It measures the student against the teacher, not
against you, so a high value says the student learned the teacher well. How good the teacher
is, is what the cutoff test measures.

### The Models page

![The experiment's Models page: the mouse detector in the models table, its distill run under Distill runs, and the Distill new model button highlighted. Numbered markers sit on every control.](../assets/user-guides/single-animal/keypoints/models-page.png)

| # | Control | What it does |
|---|---|---|
| 1 | **＋ Distill new model** | Makes a fast model: a detector, or a keypoint model. |
| 2 | **Train from dataset…** | Trains a model again from frames already labeled, for example with a smaller **Batch size**. |
| 3 | **The models** | Every model trained in this experiment. Double-click one to open it. |
| 4 | **Distill runs** | Every distill, with its kind and status. Double-click one to open its page. |

### The Distill new model dialog

The picture was taken with **DINOv3 patch matching** as the method, when the teacher was called
**Patch method + example set**; the controls are the same.

![The Distill new model dialog for keypoints: model type Keypoints, the name mouse keypoints, the teacher Patch method + example set with dinov3_match at vit_large, the skeleton Midline (3 points), the example set mouse overhead with 11 of 11 frames, the tracking, 300 frames to label, the score cutoff still to set, the student yolo11s-pose.pt, and Distill grayed out with its reason at the bottom. Numbered markers sit on every control.](../assets/user-guides/single-animal/keypoints/distill-keypoints.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Model type** | **Keypoints** makes a keypoint model. |
| 2 | **Name** | The new model's name. The student is named after it. |
| 3 | **Experiment** | Which experiment's recordings to learn from. |
| 4 | **Teacher** | What labels the frames. **Keypoint method + example set** places the points from your example set. **Finished keypoint detect run** uses a keypoint run you already have instead. |
| 5 | **Method** | How the teacher learns from your example set: **DINOv3 convolutional head**, the default, or **DINOv3 patch matching** ([the two methods](#the-two-teaching-methods)). |
| 6 | **Size** | The method's size. **vit_large** is the most accurate, and the one downloaded in [Configure Detail](../user-guides/configure.md). |
| 7 | **Skeleton** | The points to mark and the lines joining them. The presets come first: **Midline (3 points)** is `head`, `midpoint` and `tail`, joined in a line, and **Midline (2 points)** is the head and tail alone. Your own skeletons are listed after them ([Make your own skeleton](#make-your-own-skeleton)). |
| 8 | **Example set** | Which example set the teacher learns from. The count beside it says how many of its frames are fully marked. |
| 9 | **New example set…** | Makes an empty example set and opens it for marking ([Mark an example set](#mark-an-example-set)). |
| 10 | **Mark frames…** | Opens the chosen example set for marking, to add or fix frames. |
| 11 | **Delete set…** | Deletes the chosen example set, after asking. |
| 12 | **Tracking** | Which tracking the teacher's frames are taken from, and on how many recordings it is. |
| 13 | **Frames to label** | How many frames the teacher labels, spread across the recordings and over time. |
| 14 | **Score cut-off** | How sure the teacher must be of a point to teach it to the student. The convolutional head starts at 0.5; patch matching has no default, so you set one ([Set the score cutoff](#set-the-score-cutoff)). |
| 15 | **Test cut-off…** | Shows the teacher's points on a few frames at a cutoff. |
| 16 | **Student** | The fast model that learns from the teacher's frames. `yolo11s-pose.pt` is a small one. |
| 17 | **Advanced Settings** | Opens more settings, below. |
| 18 | **Distill** | Starts the distill. Grayed out until the form is complete; the line at the bottom left says what is missing. |
| 19 | **Cancel** | Closes the dialog without starting anything. |
| 20 | **?** | A short explanation of the setting beside it. |

### Advanced Settings for the keypoint distill

![The keypoint Distill dialog with Advanced Settings open: validation split, keep clear of audit frames, candidate stride, where the labeling and training run, and the training parameters epochs, batch size 8, image size and patience. Numbered markers sit on every setting.](../assets/user-guides/single-animal/keypoints/distill-keypoints-advanced.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Validation split** | The share of labeled frames kept back to test the student on, rather than trained on. |
| 2 | **Keep clear of audit frames** | Frames this many seconds from a keypoint audit frame are not labeled, so an audit stays a fair test. With no audit, it changes nothing. |
| 3 | **Candidate stride** | Which frames may be labeled: every frame (1), or every second (2), and so on. |
| 4 | **Label backend** | Where the teacher labels the frames: **cuda** is your computer's GPU. |
| 5 | **Label CUDA device** | Which GPU, on a computer with more than one. |
| 6 | **Train backend** | Where the student trains. |
| 7 | **Train CUDA device** | Which GPU trains it. |
| 8 | **Epochs** | How many times the training goes through all the labeled frames, at most. |
| 9 | **Batch size** | How many frames it trains on at once. 8 fits an 8 GB GPU. |
| 10 | **Image size** | The size, in pixels, frames are shrunk to for training. |
| 11 | **Patience** | Stop early if the student has not improved for this many epochs. |
| 12 | **?** | A short explanation of the setting beside it. |

## Place keypoints on every frame

**Use this when** you have a keypoint model and want its points on every frame of your
recordings.<br>
**Where:** Processing pipeline › **New run** › **Keypoint detect**

You need a detection run ([Detect and
track](detect-and-track.md)) and a keypoint method, such as a
student from [Distill a keypoint model](#distill-a-keypoint-model).

1. Click **Processing pipeline** in the list on the left, then **New run**.
2. Set **Module** to **Keypoint detect**.
3. Click **Select all**.
4. Check **Detection run**. It is already chosen when there is one.
5. Set **Method** to your student, listed by its name and **trained in this experiment**.
6. Leave the rest as it is, and click **Run**.

**Check:** the run's page says **complete**. Click **›** on a recording to see the points it
placed on the video.

### The Launch a processing run dialog for keypoint detect

![The Launch a processing run dialog for keypoint detect: module Keypoint detect, all three recordings ticked, the detection run, the method mouse keypoints distill_002 highlighted, minimum pose confidence the method's default 0.25, use every 1 frame, and batch size 16. Numbered markers sit on every control.](../assets/user-guides/single-animal/keypoints/launch-keypoint-detect.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Module** | What to run, here **Keypoint detect**. |
| 2 | **Start from** | Fills the form from a previous run's settings. |
| 3 | **Recordings** | The recordings to run on. |
| 4 | **Select all** | Ticks every recording. |
| 5 | **Clear** | Unticks them. |
| 6 | **Detection run** | Which detection to place keypoints on, and on how many of the ticked recordings it is. |
| 7 | **Method** | What places the points. Your student is fast. The two teaching methods are also listed, and are much slower. |
| 8 | **Size / variant** | A size of the method, for a method that comes in sizes. Empty for a student. |
| 9 | **Minimum pose confidence** | Keep a pose only if the student is at least this sure of the whole animal. The method's default is right for one animal. |
| 10 | **Use every** | Place keypoints on every frame (1), or fewer. |
| 11 | **Batch size** | How many frames go through the GPU at once. It changes only the speed. Lower it if the run stops with out of memory. |
| 12 | **Test keypoints** | Tries a teaching method, such as **DINOv3 convolutional head**, on a few frames first. Grayed out for a student: run it, and look at its points on the video. |
| 13 | **Advanced Settings** | Opens more settings, including where the run works. Leave them as they are. |
| 14 | **Run** | Starts the run. |
| 15 | **Cancel** | Closes the dialog without starting anything. |
| 16 | **?** | A short explanation of the setting beside it. |

## Track the keypoints

**Use this when** a keypoint detect run is done and you want steady points, each pose given
to a tracked animal.<br>
**Where:** Processing pipeline › **New run** › **Keypoint track**

Keypoint detect places each frame's points on their own. **Keypoint track** settles them over
time: it removes points that jump away for a frame or two, smooths the small jitter, and
gives each pose to the tracked animal. It takes seconds, on the processor rather than the
GPU.

1. Click **Processing pipeline** in the list on the left, then **New run**.
2. Set **Module** to **Keypoint track**.
3. Click **Select all**.
4. Check **Keypoint detect run**. It is already chosen when there is one.
5. Leave the rest as it is, and click **Run**.
6. When the run's page says **complete**, click **›** on a recording to see its keypoints on
   the video.

**Check:** play a few seconds of each recording. The points stay on the body as the animal
moves, and the head stays at the front.

### If keypoint tracking doesn't work

- **Points flicker between two places:** raise **Smooth window (s)** a little under
  **Advanced Settings**, and run keypoint track again. It takes seconds.
- **Most frames have no pose:** the student was not sure enough. Lower **Minimum pose
  confidence** in [Place keypoints on every frame](#place-keypoints-on-every-frame) and run keypoint
  detect again. If that does not help, add frames to the example set and [distill
  again](#distill-a-keypoint-model).
- **The points are on the wrong animal or off the body:** check the **Tracking run** is the
  one made with [Detect and track](detect-and-track.md).

### The Launch a processing run dialog for keypoint track

![The Launch a processing run dialog for keypoint track: module Keypoint track, all three recordings ticked, the keypoint detect run, the tracking run the one on the detect run's detection run, and the method despike_smooth. Numbered markers sit on every control.](../assets/user-guides/single-animal/keypoints/launch-keypoint-track.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Module** | What to run, here **Keypoint track**. |
| 2 | **Start from** | Fills the form from a previous run's settings. |
| 3 | **Recordings** | The recordings to run on. |
| 4 | **Select all** | Ticks every recording. |
| 5 | **Clear** | Unticks them. |
| 6 | **Keypoint detect run** | Which keypoints to settle. |
| 7 | **Tracking run** | Which tracked animal each pose is given to. The default is the tracking on the same detection run. |
| 8 | **Method** | How the points are settled. **despike_smooth** removes jumps, then smooths, and is the default. |
| 9 | **Advanced Settings** | Opens more settings, below. |
| 10 | **Run** | Starts the run. |
| 11 | **Cancel** | Closes the dialog without starting anything. |
| 12 | **?** | A short explanation of the setting beside it. |

### Advanced Settings for keypoint track

![The keypoint track dialog's Advanced Settings: the match settings, and the despike and smooth filters with their windows and limits. Numbered markers sit on every setting.](../assets/user-guides/single-animal/keypoints/launch-keypoint-track-advanced.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Match: share inside mask** | The least share of a pose's points that must fall inside the tracked animal's outline for the pose to be given to it. |
| 2 | **Match: mask grow (body fraction)** | How far the outline is grown first, as a share of the body's size, so a nose or tail tip just outside it still counts. |
| 3 | **Despike** | Replace a point that jumps away from where it was just before and just after. |
| 4 | **Despike window (s)** | How far either side, in seconds, a point is compared. |
| 5 | **Despike threshold (MADs)** | How far from its neighbours a point may sit before it counts as a jump. Higher removes fewer. |
| 6 | **Despike floor (body fraction)** | The smallest move that can count as a jump, as a share of the body's size, so a still animal's tiny jitter is left alone. |
| 7 | **Smooth** | Smooth each point's path over time. |
| 8 | **Smooth window (s)** | How much time the smoothing averages over. Higher is smoother, and blurs quick moves. |
| 9 | **Smooth kernel** | How the smoothing fits the path. **local_quadratic** is the one measured. |
| 10 | **Smooth reach (windows)** | How many windows either side the smoothing reaches. |
| 11 | **Smooth minimum neighbours** | How many nearby frames a point needs to be smoothed. With fewer, it is averaged instead. |

### The keypoint result

The lines above the video say how many of the tracked frames were given a pose. The strips
under the controls mark the frames with no animal and the frames with an animal but no
keypoints; the last line gives each point's coverage.

![A recording's keypoint track result: the video of box3 with the mouse's tracked outline and its head, midpoint and tail joined by the skeleton's lines, a frame scrubber, the strips of frames with no animal and with no keypoints, and the coverage of each point. Numbered markers sit on every control.](../assets/user-guides/single-animal/keypoints/keypoint-result.png)

| # | Control | What it does |
|---|---|---|
| 1 | **The slider** | Moves through the video. |
| 2 | **Play** | Plays the video with the keypoints drawn on. |
| 3 | **Speed** | How fast **Play** plays. |
| 4 | **Prev frame** | Steps one frame back. |
| 5 | **Next frame** | Steps one frame forward. |
| 6 | **Masks** | Draws the animal's outline under the points. |
| 7 | **Frame number** | The frame shown. Type a number and press ++enter++ to go there. |

## Take keypoints to DeepLabCut, SLEAP or NWB

**Use this when** you want Detail's keypoints in another pose tool, or in an NWB file.<br>
**Where:** a keypoint track run's page › **Export…**

Detail can write its keypoints in the formats other pose tools read.

1. Open the keypoint track run's page, and click **Export…**, at the top right.
2. **Save to:** click **Choose** and pick a folder. Detail makes a new folder inside it for
   this export, named under **Creates**.
3. Tick the format you want.
4. **Recordings:** the recording selected on the run's page is ticked. Click **All** for
   every recording.
5. Leave the rest as it is, and click **Export**.

**Check:** the export runs in the background; follow it under **Active processes**, where its
page has **Open folder** when it is done. Beside the files it writes `coverage.csv`, how many
frames of each recording have a pose, and, for DeepLabCut and SLEAP, `timestamps.csv`, the
time of every frame.

### If SLEAP or NWB is grayed out

**Keypoints for SLEAP** or **Keypoints as NWB** is grayed out, and says *needs h5py* or
*needs pynwb*: the install pages leave out the libraries those two formats need.

1. Close Detail.
2. Open a terminal in the Detail folder. On Windows, open **PowerShell** and run
   `cd $HOME\detail`. On Linux or macOS, open a terminal and run the first two commands under
   *Launch Detail* on [Launch and update](../user-guides/launch-and-update.md#launch-detail).
3. Run:

    ```
    uv pip install -e ".[keypoints_export]"
    ```

4. Launch Detail again.

The same libraries also make **Keypoints for DeepLabCut** write each table as an `.h5` file
beside the spreadsheet, as DeepLabCut does itself.

### The Export dialog

![The Export dialog on the keypoint track run: a folder to save to, the folder it will create, Keypoints for DeepLabCut ticked, the rows a keypoint run cannot write grayed out, one recording ticked, and the keypoint settings: points from Tracking, the score threshold and two checkboxes. Numbered markers sit on every control.](../assets/user-guides/single-animal/keypoints/export-keypoints.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Save to** | The folder the export goes in. |
| 2 | **Choose** | Picks that folder. |
| 3 | **The grayed-out rows** | What other kinds of run write, such as tracks. Each says which run it comes from. |
| 4 | **Keypoints** | Detail's own table, one spreadsheet per recording: a row per frame per point, with its position, its score, and whether it is visible. |
| 5 | **Keypoints for DeepLabCut** | DeepLabCut's table, one spreadsheet per video. It is also what keypoint-MoSeq, VAME, B-SOiD, SimBA and movement read. |
| 6 | **Keypoints for SLEAP** | SLEAP's analysis file (`.analysis.h5`), one per video. |
| 7 | **Keypoints as NWB** | One NWB file per video, for DANDI and other NWB tools. |
| 8 | **Keypoints video** | The video with the points drawn on, one per video, with the points beside it as a spreadsheet. |
| 9 | **Performance report** | Which computer the run ran on, and how long each part took. |
| 10 | **All** | Ticks every recording. |
| 11 | **None** | Unticks them. |
| 12 | **Recordings** | The recordings to export. |
| 13 | **Points from** | **Tracking** is this run's final points. The other choice is the points as keypoint detect placed them, before tracking and smoothing; export both to see what tracking changed. |
| 14 | **Score threshold** | A point scoring under this is written as not visible, and the video does not draw it. Leave it at the method's default. |
| 15 | **Omit points below score threshold** | Off, a point under the threshold keeps its position and is marked not visible. On, it is written as empty. Tick it for a tool that cannot read a visible column. |
| 16 | **Video: show masks and boxes** | With **Keypoints video**, draws the tracked animal's outline and box under the points. |
| 17 | **Export** | Starts the export. |
| 18 | **Cancel** | Closes the dialog without exporting anything. |

**Estimate** says how big the export will be, how long it will take, and how much space is
free in the folder you chose.

## Work with a side-view or isometric recording

**Use this when** your camera looks at the animal from the side, or from above at an angle
(an **isometric** recording).<br>
**Where:** Models › **＋ Distill new model** › **New example set…**

The keypoint tasks are the same as from above, with two differences. For an isometric
recording they matter even more: from an angle the animal is seen in many more orientations,
so the example set has to cover them all. Keep **Midline (3 points)**: the head, midpoint and
tail can be seen from any side.

1. [Mark an example set](#mark-an-example-set) on **Midline (3 points)**, with more frames
   than from above: about 30, or 50 for an isometric view, with **Varied frames**.
2. Look down **Example frames**. If the animal faces the same way in most of them, go on the
   slider to moments it faces the other ways, and mark it there. A frame you mark is added to
   the set.
3. Where the animal faces the camera, its midpoint and tail are hidden behind it: mark them
   **Not visible** (++n++).
4. In [Generate pose embeddings](embedding.md), set **Egocentric alignment**
   to **Side camera: flip so the animal faces right**, and define the heading with `head` as
   the front and `tail` as the back, as from above.

**Check:** **Example frames** has the animal facing the camera, facing away and side on.

### A camera from above, or from the side

The tasks work the same for a camera beside the animal. What changes:

- **The keypoints.** Both use the same three points, head, midpoint and tail, but from the
  side the example set has to show the animal facing more ways.
- **Turning the animal.** Before describing each frame, Detail turns the animal to face one
  way: from above it turns the head to point right, from the side it flips the animal to
  face right ([Generate pose embeddings](embedding.md)).
- **What a behavior looks like.** Rearing, for example, is the animal standing up. From the
  side you see it stand; from above you see its outline shrink. Both can be found, from
  different evidence.

### Choosing the skeleton

**Midline (3 points)** works from every side, and needs no skeleton of your own. An isometric
view often sees more of the body than a side view, such as the paws: to mark those too,
[make your own skeleton](#make-your-own-skeleton).

### Why every direction

From the side or at an angle, the animal looks very different facing the camera, facing away
and side on, so the example set needs each. Facing the camera, its midpoint and tail are
hidden behind it: marking them **Not visible** on those frames is how the teacher learns they
are out of view.
