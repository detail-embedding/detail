# Generate pose embeddings

Define a heading for egocentric alignment, and run pose embeddings for your experiment.
{ .lead }

<div class="step-strip" markdown>

1. [Run an embedding](#run-an-embedding)
2. [Define a heading](#define-a-heading)

</div>

## Run an embedding

**Use this when** you want to run the behavior scan or clustering: both work by comparing each
frame's embedding.<br>
**Where:** **Processing pipeline** › **New run** › **3. Embedding**

An **embedding** turns each frame's animal into a list of numbers, a **vector**, that describes
its posture. You need a tracking run and the DINOv3 model downloaded in
[Configure Detail](../user-guides/configure.md). Egocentric alignment, which turns every animal
to face the same way and is recommended, also needs a keypoint track run made from that
tracking.

1. Click **Processing pipeline** in the list on the left, then **New run**.
2. In **Module**, choose **3. Embedding**, then click **Select all** or tick the recordings.
3. In **Tracking run**, choose the tracking to embed. With one tracking, it is already chosen.
4. In **Egocentric alignment**, choose **Overhead camera** or **Side camera**, as the video was filmed.
   With **None**, the animal is not turned: skip steps 5 and 6.
5. In **Keypoint track run**, choose the keypoint track run made from that tracking.
6. In **Heading**, choose a heading. The first time there is none: [define one](#define-a-heading).
7. Click **Run**.

Leave **Model** at **dinov3_vit** and **Size / variant** at **vit_large**: they are already
chosen. On a keypoint track run's page, **Run embedding →** opens this dialog with that run
already chosen. The run uses your computer's GPU, and waits its turn for it when another run
has it ([Manage the queue](detect-and-track.md#manage-the-queue)).

**Check:** the run's page opens, and when it is complete it shows a **PCA** cloud of the
embedded frames. [The embedding run's page](#the-embedding-runs-page) says what to look for.

### What the model is shown

Detail makes the vector with **DINOv3**, an image model. It does not look at the whole video
frame. For each frame, it cuts out the tracked animal by its outline, centers it, and turns it
so its head points right, using the keypoints. Every animal is then seen the same way round, so
a mouse grooming facing the door and one grooming facing the wall give the same vector.

Two frames where the animal is posed alike get vectors that are close together; two different
poses get vectors far apart.

### Choosing the input image

**Input image** decides what Detail shows DINOv3 for each frame. The cut-out choices are turned
so the head points right; **Full frame** cannot be turned, because it is not cut to the animal.
**Preview input images** shows the images the model will see, frame by frame, before you run.

- **Silhouette (cropped, true scale).** The outline, filled white on black: shape and nothing
  else. It suits behaviors told apart by body shape, and recordings whose lighting or animals'
  coats differ, since brightness does not enter. It is the worst at movements inside the
  outline, such as paws at the face while grooming, and a mistake in the outline is the whole
  picture.
- **Color (cropped, true scale).** The animal cut out in its own colors, on black. It keeps
  the shading and texture inside the outline, so it sees more than a silhouette. A dark animal
  blends into the black background at its edges, and differences in lighting between boxes
  come through.
- **Color on max-contrast bg (cropped, true scale)** (the default). The same, on the solid
  color that differs most from the animal's own: blue for a dark or gray animal. It keeps the
  inside detail and a clear edge for any coat color, which makes it the best general choice.
- **Full frame (no mask).** The whole video frame, neither cut out nor turned. It suits
  behavior that depends on what is around the animal, such as an object, a lever or a corner,
  and it still works where the outlines are poor. It is the worst at comparing the animal
  itself: the animal is a small part of the picture, and frames group by box, camera and where
  the animal stands as readily as by what it is doing.

### The Launch a processing run dialog

![The Launch a processing run dialog for embedding: module 3. Embedding, all three recordings ticked, the tracking run, track 0, the model dinov3_vit at size vit_large, the input image color on a max-contrast background, alignment overhead camera turn so the head points right, the keypoint track run, and the heading body_axis highlighted. Numbered markers sit on every control.](../assets/user-guides/single-animal/embedding/launch-embedding.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Module** | What to run, here **3. Embedding**. |
| 2 | **Start from** | Fills the form from a previous run's settings. |
| 3 | **Recordings** | The recordings to embed. |
| 4 | **Select all** | Ticks every recording. |
| 5 | **Clear** | Unticks them. |
| 6 | **Tracking run** | Which tracking to embed, and on how many of the ticked recordings it is. The line under it lists the tracks it has. |
| 7 | **Track ids** | Which tracked animals to embed, by number. One animal is track **0**. |
| 8 | **All tracks** | Embed every track instead. |
| 9 | **Model** | The image model that makes the vectors. **dinov3_vit** is the one to use. |
| 10 | **Size / variant** | The model's size. **vit_large** is the most accurate, and the one downloaded in Configure Detail. |
| 11 | **Input image** | What the model is shown for each frame. See [Choosing the input image](#choosing-the-input-image). |
| 12 | **Egocentric alignment** | Turn every animal the same way before the model sees it. **Overhead camera** turns it so its head points right. **Side camera** flips it so it faces right. **None** leaves it as filmed. |
| 13 | **Keypoint track run** | The keypoints the turning reads. It must be on the same tracking as **Tracking run**. |
| 14 | **Heading** | Which keypoints mark the front and the back of the animal. See [Define a heading](#define-a-heading). |
| 15 | **Define…** | Makes a new heading. |
| 16 | **Use every** | Embed every tracked frame (1), or fewer. Every frame is best for the behavior scan. |
| 17 | **Preview input images** | Shows the images the model will see, frame by frame, to check the cut-out and the turning before running. |
| 18 | **Advanced Settings** | Opens the settings below. |
| 19 | **Run** | Adds the run to the queue, where it starts in its turn. Grayed out until a recording is ticked and the form is complete: point at it to see what is missing. |
| 20 | **Cancel** | Closes the dialog without starting anything. |
| 21 | **?** | A short explanation of the setting beside it. |

### Advanced Settings

Click **▶ Advanced Settings** to see the rest. You can leave them as they are.

![The embedding dialog's Advanced Settings: read-out pooler, input size the model's default, canvas scope per recording, fill heading gaps up to 0.5, mirror hold grayed out, facing-camera ratio 0.5, batch size 32, backend cuda, and GPUs on Any free GPU with a tick box for each of the computer's two GPUs. Numbered markers sit on every setting.](../assets/user-guides/single-animal/embedding/launch-embedding-advanced.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Read-out** | How the model's output becomes one vector. Leave it on the model's default. |
| 2 | **Input size** | The size, in pixels, of the square image the model sees. The model's own default is 224. |
| 3 | **Canvas scope** | How big the cut-out animal is drawn. **Per recording** sizes it to each recording's own largest outline, so a small mouse and a large one fill the image alike. **Shared across selection** keeps their true sizes. |
| 4 | **Fill heading gaps up to** | A frame with no heading of its own takes one from the frames either side, when they are no more than this many seconds apart. Frames in a longer gap are not embedded. |
| 5 | **Mirror hold** | For **Side camera** only: how long, in seconds, the animal must face the new way before the image flips. |
| 6 | **Facing-camera ratio** | When the head-to-tail line is shorter than this share of its usual length, the heading counts as unknown. From above, that happens when the animal rears. |
| 7 | **Batch size** | How many images the model looks at at once. 32 fits an 8 GB GPU; it only changes the speed. |
| 8 | **Backend** | Where it runs: **cuda** on your computer's GPU. |
| 9 | **GPUs** | Which GPUs the run may use. **Any free GPU**, where it starts, takes whichever is free. On a computer with more than one, tick the ones this run may use. |

Every setting is listed with its range in [Module settings: Embedding](../modules/embedding.md).

### If the embedding run doesn't work

- **The run stops saying the model is not installed:** download **dinov3_vit vit_large** in
  the **Model manager** (see [Configure Detail](../user-guides/configure.md)).

### The embedding run's page

When the run has finished, look at it before the behavior scan or clustering, to see that each
animal was cut out cleanly and turned the right way.

1. Click **Processing pipeline** in the list on the left, then double-click the embedding run's row.
2. Under **Results**, click a recording's row to show its cloud below.
3. Click a few dots in the cloud. Each shows its frame, and the image the model was shown.
4. Read the heading line under the table: the share of frames that had a heading.

![The embedding run's page: complete, with the results table of three recordings, the heading coverage line and its warning, and below them the PCA cloud of one recording's frames, the clicked frame, and the model's input: the mouse cut out on a blue background. Numbered markers sit on every control.](../assets/user-guides/single-animal/embedding/embedding-run.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Run details** | Opens the settings the run was made with. |
| 2 | **Results** | One row per recording. Click a row to show its cloud below. Click **›** to open the same view on the recording's own page. |
| 3 | **Delete run** | Deletes the run and its results, after asking. |

**Check:**

- Every recording's **Status** says **complete**.
- In **Model input**, the animal is cut out cleanly and its head points right.
- The heading line shows no warning: the heading was known on at least 95% of the tracked
  frames.

#### The cloud

The **PCA** cloud shows every embedded frame as a dot, placed so that frames with close vectors
are close together. Click a dot to see that frame, and the image the model was shown, beside
the cloud.

The lines under the table are for the recording chosen in the table. The strip marks where
frames were lost because the heading was unknown; the line under it counts them.

#### The heading coverage warning

Detail warns when the heading was known on fewer than 95% of the tracked frames, or was lost
for more than 2 seconds at a time. Those frames are left out rather than embedded the wrong way
round.

The picture above shows the warning: on that recording the heading was lost for long stretches,
and the run left those frames out.

A short gap is fine to carry on with. Much less coverage means the keypoints are often unsure
of the head or tail: mark a few more example frames, especially of the poses where the heading
was lost, and distill the keypoint model again. A heading with one front point and one back
point, as **Midline (3 points)** gives, is lost whenever either point is unsure; see [Choosing
the points](#choosing-the-points).

#### If the embedding looks wrong

- **The head points left or up in Model input on many frames:** the heading's front and back
  points are swapped, or the keypoints put the head at the tail. Check the keypoints on the
  video.
- **Very few frames are embedded:** the **Keypoint track run** does not match the **Tracking
  run**. [Run the embedding](#run-an-embedding) again with the keypoint track run made from
  this tracking.

## Define a heading

**Use this when** you run an embedding that turns the animal, and the experiment has no heading
yet. You do this once; every later embedding run can choose the same heading.<br>
**Where:** **Processing pipeline** › **New run** › **3. Embedding** › **Heading** › **Define…**

A **heading** says which way the animal faces: the direction from its back to its front. You
choose which keypoints are the front and which the back.

1. In the embedding's **Launch a processing run** dialog, next to **Heading**, click **Define…**.
2. Type a name in **Name**. Use letters, digits, `-` and `_` only.
3. Under **Front points**, tick the points at the front of the animal, such as `head`.
4. Under **Back points**, tick the points at the back, such as `tail`.
5. Click **Save**.

![The Define a heading dialog: the name body_axis, head ticked as the front point, and tail ticked as the back point. Numbered markers sit on every control.](../assets/user-guides/single-animal/embedding/define-heading.png)

| # | Control | What it does |
|---|---|---|
| 1 | **Name** | The heading's name, as the **Heading** list shows it. |
| 2 | **Front points** | The points whose middle is the front of the animal. |
| 3 | **Back points** | The points whose middle is the back. |
| 4 | **Save** | Saves the heading and chooses it in the **Heading** list. |
| 5 | **Cancel** | Closes the dialog without saving. |

**Check:** the dialog closes, and **Heading** shows the new heading's name with its points:
the front points, an arrow, then the back points.

### Choosing the points

The heading runs from the middle of the back points to the middle of the front points.

- **With Midline (3 points),** tick `head` as the front and `tail` as the back: the longest
  line along the body, so the direction is steady. Leave `midpoint` out. It sits between the
  two, so it adds nothing to the direction, and when the animal bends it pulls the heading to
  one side.
- **Two front points rather than one**, in a skeleton of your own, such as the nose and the
  base of the neck: when the nose is hidden for a frame, the neck still gives a heading.
- **Leave out the tail tip and the middle of the tail.** The tail swings on its own; the base
  of the tail stays in line with the body.
