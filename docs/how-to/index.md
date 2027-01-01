# Using Detail

**New to Detail?** Get acquainted by creating
[your first experiment →](build-an-experiment.md)
{ .lead }

**Looking for something specific?** Select the stage and task below for complete
documentation.
{ .lead }

<div class="grid cards stages numbered" markdown>

-   **<span class="n">1</span>[Create an experiment](build-an-experiment.md)**

    <span class="where where-app">Recordings</span>
    <span class="note">Bring your videos in and describe each recording.</span>

    ---

    [Create a new experiment](build-an-experiment.md#create-a-new-experiment) ·
    [Add videos as recordings](build-an-experiment.md#add-videos-as-recordings) ·
    [Fill in Recording information](build-an-experiment.md#fill-in-recording-information) ·
    [Add a recording in several files](build-an-experiment.md#add-a-recording-in-several-files) ·
    [Add many recordings from a manifest](build-an-experiment.md#add-many-recordings-from-a-manifest)

-   **<span class="n">2</span>[Configure a recording](set-up-a-recording.md)**

    <span class="where where-app">Recordings › a recording</span>
    <span class="note">Draw where the animal can be, and how big things are.</span>

    ---

    [Draw the field of view](set-up-a-recording.md#draw-the-field-of-view) ·
    [Calibrate distance](set-up-a-recording.md#calibrate-distance) ·
    [Mark regions and points](set-up-a-recording.md#mark-regions-and-points) ·
    [Copy a setup to other recordings](set-up-a-recording.md#copy-a-setup-to-other-recordings) ·
    [Add a stream](set-up-a-recording.md#add-a-stream)

-   **<span class="n">3</span>[Detect and track](detect-and-track.md)**

    <span class="where where-app">Models</span> <span class="where where-app">Processing pipeline</span> <span class="where where-gpu">GPU</span>
    <span class="note">Find the animal in every frame, and follow it.</span>

    ---

    [Test a detection prompt](detect-and-track.md#test-a-detection-prompt) ·
    [Distill a fast detector](detect-and-track.md#distill-a-fast-detector) ·
    [Train again with a smaller batch](detect-and-track.md#train-again-with-a-smaller-batch) ·
    [Use a detector in other experiments](detect-and-track.md#use-a-detector-in-other-experiments) ·
    [Detect the animal on every frame](detect-and-track.md#detect-the-animal-on-every-frame) ·
    [Track the animal](detect-and-track.md#track-the-animal) ·
    [Manage the queue](detect-and-track.md#manage-the-queue) ·
    [Save the tracks as files](detect-and-track.md#save-the-tracks-as-files)

-   **<span class="n">4</span>[Orient with keypoints](keypoints.md)**

    <span class="where where-app">Models</span> <span class="where where-app">Processing pipeline</span> <span class="where where-gpu">GPU</span>
    <span class="note">Place body points on the animal: head, middle of the back, tail base.</span>

    ---

    [Make your own skeleton](keypoints.md#make-your-own-skeleton) ·
    [Mark an example set](keypoints.md#mark-an-example-set) ·
    [Set the score cutoff](keypoints.md#set-the-score-cutoff) ·
    [Distill a keypoint model](keypoints.md#distill-a-keypoint-model) ·
    [Place keypoints on every frame](keypoints.md#place-keypoints-on-every-frame) ·
    [Track the keypoints](keypoints.md#track-the-keypoints) ·
    [Take keypoints to DeepLabCut, SLEAP or NWB](keypoints.md#take-keypoints-to-deeplabcut-sleap-or-nwb) ·
    [Work with a side-view or isometric recording](keypoints.md#work-with-a-side-view-or-isometric-recording)

-   **<span class="n">5</span>[Generate pose embeddings](embedding.md)**

    <span class="where where-app">Processing pipeline</span> <span class="where where-gpu">GPU</span>
    <span class="note">Describe what the animal looks like in each frame, for the analyses.</span>

    ---

    [Run an embedding](embedding.md#run-an-embedding) ·
    [Define a heading](embedding.md#define-a-heading)

-   **<span class="n">6</span>[Export location data](location-export.md)**

    <span class="where where-app">Analysis</span>
    <span class="note">Where the animal is on every frame, against your regions and points, as spreadsheets.</span>

    ---

    [Export locations](location-export.md#export-locations) ·
    [Open the location files](location-export.md#open-the-location-files) ·
    [Plot paths, speed and body shape](location-export.md#plot-paths-speed-and-body-shape)

-   **<span class="n">7</span>[Scan for behaviors](behavior-scan.md)**

    <span class="where where-app">Analysis</span>
    <span class="note">Find a behavior you can name, from a few examples.</span>

    ---

    [Run a behavior scan](behavior-scan.md#run-a-behavior-scan) ·
    [Mark example clips](behavior-scan.md#mark-example-clips) ·
    [Add non-examples](behavior-scan.md#add-non-examples) ·
    [Choose the cutoff](behavior-scan.md#choose-the-cutoff) ·
    [Browse a scan's matches](behavior-scan.md#browse-a-scans-matches) ·
    [Audit a scan's matches](behavior-scan.md#audit-a-scans-matches)

-   **<span class="n">8</span>[Cluster behaviors](clustering.md)**

    <span class="where where-app">Analysis</span>
    <span class="note">Let Detail group frames into behaviors you have not named yet.</span>

    ---

    [Run a behavior clustering](clustering.md#run-a-behavior-clustering) ·
    [Look through the cluster tree](clustering.md#look-through-the-cluster-tree) ·
    [Narrow clusters with filters](clustering.md#narrow-clusters-with-filters) ·
    [Watch a cluster's clips](clustering.md#watch-a-clusters-clips) ·
    [Save a cluster's clips](clustering.md#save-a-clusters-clips) ·
    [Label clusters](clustering.md#label-clusters) ·
    [Audit a label](clustering.md#audit-a-label) ·
    [Browse labeled bouts](clustering.md#browse-labeled-bouts)

-   **<span class="n">9</span>[Compare groups](compare-groups.md)**

    <span class="where where-app">Analysis</span>
    <span class="where where-app">Comparisons</span>
    <span class="note">Read a scan's or clustering's measures, and compare them between groups of recordings.</span>

    ---

    [Read the measures](compare-groups.md#read-the-measures) ·
    [Run a comparison](compare-groups.md#run-a-comparison) ·
    [Read a comparison](compare-groups.md#read-a-comparison) ·
    [Screen clusters for differences](compare-groups.md#screen-clusters-for-differences) ·
    [Export a comparison](compare-groups.md#export-a-comparison) ·
    [Finish a scan or clustering](compare-groups.md#finish-a-behavior-scan-or-clustering)

</div>

1 to 5 build on each other. 6 needs only 1 to 3. 7 and 8 both start from 5: do either or both. 9 starts from 6, 7 or 8. Steps tagged
<span class="where where-gpu">GPU</span> run for a while, from minutes for a short video to hours
for a large experiment; you can keep using Detail while they run. Start as many as you like:
they wait their turn for the GPU ([Manage the queue](detect-and-track.md#manage-the-queue)).
{ .order-note }
