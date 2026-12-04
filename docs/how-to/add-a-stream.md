# Add a stream

**Use this when** something other than the camera recorded data during the session (an operant
box's events, a sensor log, behavior you scored by hand) and you want it lined up with the
video.<br>
**Where:** a recording › **Streams** › **Add stream**

1. Open the recording: **Recordings** in the list on the left, then double-click its row.
2. Under **Streams**, click **Add stream**.
3. Click **Browse** and choose the file. Detail reads it and picks the **Importer**.
4. Type a **Name** for the stream, such as `box_events`.
5. In **Alignment (s)**, type how many seconds after the video the stream's clock started.
   Not sure? [Line it up by eye](#line-the-stream-up-with-the-video) instead.
6. Click **Import stream**.

![The Add stream dialog with box1_events.csv chosen and read as Events CSV, the name box_events, Labels are greyed out, an alignment of 0.0 seconds with the Sync to video button, and Import stream. Numbered markers sit on every control.](../assets/user-guides/single-animal/set-up/add-stream.png)

??? info "What everything on this screen does"
    1. **Data file**: the file to bring in.
    2. **Browse**: chooses the file.
    3. **Importer**: what kind of file it is (see *Which importer*, below). Detail picks it from
       the file; change it if it picked wrong.
    4. **Reuse a mapping**: fills the form with a mapping you saved from an earlier import,
       for the next recording's file of the same kind.
    5. **Save as…**: saves this form's mapping under a name, for **Reuse a mapping**. The name
       becomes the stream's name on every recording you use it on, so it takes letters,
       numbers, `_` and `-`, and no spaces.
    6. **Name**: the stream's name on this recording.
    7. **Labels are**: for behavior labels only, whether a person scored them (**Ground
       truth**) or a method produced them (**Predicted**). **From the file** uses what the
       file says, and ground truth if it says nothing. Greyed out for other streams.
    8. **Alignment (s)**: seconds to add to the stream's times to put them on the video's
       time. Positive when the stream started after the video.
    9. **Sync to video…**: opens the video to find the alignment by eye (below).
    10. **Import stream**: brings the stream in. It is greyed out, with the reason under the
        form, until the form is complete.
    11. **Cancel**: closes the dialog without adding anything.

## Line the stream up with the video

A device's clock starts when the device starts, which is rarely the moment the camera did. Pick
an event in the stream that you can see in the video, and Detail works out the difference.

1. In the **Add stream** dialog, click **Sync to video…**. The **Sync stream to video** window opens.
2. In **Anchor event**, choose an event you can see on the video. It starts on the stream's first row.
3. Go to the frame where that event happens, with the slider, **Prev frame** and **Next frame**.
4. Check the `Offset =` line under **Anchor event**, then click **Set offset**.

The window closes, and the number is in **Alignment (s)**.

![The Sync stream to video window on box1 at frame 75 of 8999, 2.5 seconds in, with the anchor event session_start at 0.00 seconds and the line Offset = frame t_ns − anchor t_ns = 2.500s, and Set offset. Numbered markers sit on every control.](../assets/user-guides/single-animal/set-up/sync-stream.png)

??? info "What everything on this screen does"
    The picture can be zoomed with the mouse wheel, to read a small light or lever.

    1. **The slider**: moves through the video. The time is at its left.
    2. **Play**: plays the video, to find roughly where the event is.
    3. **Speed**: how fast **Play** plays.
    4. **Prev frame**: steps one frame back.
    5. **Next frame**: steps one frame forward.
    6. **Frame number**: the frame shown. Type a number and press ++enter++ to go there.
    7. **Anchor event**: the stream's event to line up with the frame shown, with its time on
       the stream's own clock.
    8. **Set offset**: keeps the alignment worked out from the frame and the anchor, and
       closes.
    9. **Cancel**: closes without changing the alignment.

**Check:** on the recording's page, the stream is listed under **Streams**. Choose its row,
click **Preview**, and go to a frame where an event happens: the **now** line under the video
lists it. If the events sit early or late on the video, change the alignment with **Sync to
video**.

??? info "What everything in the Streams list does"
    ![The Streams section of box1's page after the import: one stream, box_events, of type event, with 15 rows and an offset of 2.500 seconds, and the Add stream, Preview, Sync to video, Edit offset and Delete stream buttons. Numbered markers sit on each.](../assets/user-guides/single-animal/set-up/recording-streams.png)

    1. **The streams table**: one row per stream: its **Name**, its **Type** (here **event**),
       how many **Rows** it has, and its **Offset (s)**, the alignment. **Rows** fills in a
       moment after the page opens, and says **missing** if the stream's file is gone. Click a
       row to choose it for the buttons.
    2. **Add stream**: adds another stream.
    3. **Preview**: shows the stream against the video.
    4. **Sync to video**: opens the same window as in the dialog, to change the alignment.
    5. **Edit offset**: type the alignment in seconds instead.
    6. **Delete stream**: deletes the stream and its files, after asking. It cannot be
       undone.

??? info "What everything in the Preview window does"
    ![The Preview stream 'box_events' window on box1 at frame 975, 32.5 seconds in: the video, the line event · 15 rows · offset +2.500s, the line now (±0.5s): 32.50s light_on, and the timeline with lanes session_start, light_on, tone, light_off and session_end. Numbered markers sit on every control.](../assets/user-guides/single-animal/set-up/stream-preview.png)

    The video is at the top and the stream is under it, already moved by the alignment. The
    first line under the video gives the stream's type, its number of rows and its alignment.
    The second, **now**, lists the events within half a second of the frame shown.

    1. **The slider**: moves through the video. The black line on the timeline moves with it.
    2. **Play**: plays the video.
    3. **Speed**: how fast **Play** plays.
    4. **Prev frame**: steps one frame back.
    5. **Next frame**: steps one frame forward.
    6. **Frame number**: the frame shown. Type a number and press ++enter++ to go there.
    7. **The timeline**: one lane per kind of event (for a sensor stream, one lane of
       readings), the whole stream from left to right. The shaded band is where the video
       is. Click it to go to that time.
    8. **Close**: closes the window.

??? info "Which importer"
    - **Events CSV**: your own log of events: a time column named `seconds`, `frame` or
      `t_ns`, and a `label` column (and, if you have one, a number `code` column).
    - **Time-series CSV (sensor data)**: readings taken over and over, such as temperature
      or a photometry signal, one column per reading. A file with its own column names is
      covered in *A CSV with its own column names*, below.
    - **MED-PC (Med Associates)**: an operant box's data file (`.txt`). The dialog then asks
      for **MED-PC program (.MPC)** too: the program the box ran, which names each event code.
      If the file holds several boxes, a **Session** list asks which one this recording is.
      The importer reads programs that log event codes in `E` and their times in seconds in
      `T`.
    - **Behavior labels (interval CSV)**: behavior you scored by hand, one row per bout:
      `start_frame`, `end_frame` and `label`.
    - **Behavior labels (BORIS tabular events export)**: the same, from BORIS's **Export
      events** table. If the export holds several observations or animals, **Observation**
      and **Subject** lists ask which one this recording is.

    Behavior labels are counted in video frames or video seconds, so they are on the video's
    time already: **Alignment** and **Sync to video…** are greyed out for them, and for an
    Events or Time-series CSV whose time column is a frame index. To bring in behavior labels
    for many recordings at once, use **Import behavior labels** on the **Recordings** page.

??? info "A CSV with its own column names"
    A sensor log or another program's export usually has its own column names, such as
    `Time (s)`. Detail does not recognise one, so it sets it up as **Time-series CSV (sensor
    data)** and shows the file's own columns, for you to say what each one is:

    1. **Time column:** the column that holds the time.
    2. **Time is:** what that time counts. **auto**, the default, works it out from the
       time column's name, and refuses the import if the name does not say. **frame** is the
       video's frame number, counting
       from 0, so the stream is on the video's time already. **seconds** or **t_ns** count
       seconds, or nanoseconds, since the stream's own start. **utc** is a date and time on
       the clock (such as `2026-09-04T14:00:38Z`), where the first row is the start.
    3. Tick each column to bring in. Each becomes a **channel** of one stream, with the name
       in **Channel**, which you can change.
    4. Then **Name**, **Alignment** and **Import stream**, as above.

??? info "What everything on this screen does: a CSV with its own column names"
    ![The Add stream dialog for box1_sensor.csv, set up as Time-series CSV (sensor data): Time column Time (s), Time is seconds, and the columns Temperature (C) and Light (lux) ticked, as channels Temperature_C and Light_lux. Numbered markers sit on every control.](../assets/user-guides/single-animal/set-up/add-stream-mapping.png)

    1. **Data file**: the file to bring in.
    2. **Browse**: chooses the file.
    3. **Importer**: here **Time-series CSV (sensor data)**, which Detail chose because no
       importer recognised the file.
    4. **Reuse a mapping**: fills the time column, what it holds and the ticked columns from
       a mapping you saved, for the next recording's file. It says so if the file is missing
       a column the mapping names; choose another file and the mapping is applied to that one
       too, or choose another mapping.
    5. **Save as…**: saves this mapping under a name, for **Reuse a mapping**.
    6. **Time column**: the column that holds the time.
    7. **Time is**: what the time column counts.
    8. **The columns**: every other column, with its first value. Tick a column to bring it
       in; **Channel** is its name in Detail, letters, numbers, `-` and `_` only.
    9. **Name**: the stream's name on this recording.
    10. **Labels are**: for behavior labels only. Greyed out here.
    11. **Alignment (s)**: seconds to add to the stream's times to put them on the video's
        time.
    12. **Sync to video…**: finds the alignment by eye, as above.
    13. **Import stream**: brings the stream in.
    14. **Cancel**: closes the dialog without adding anything.

??? tip "Many recordings with the same kind of file"
    Set up the first recording's file, click **Save as…** and name the mapping, then import.
    On each next recording, choose its file, pick the mapping in **Reuse a mapping**, and
    check the alignment: each recording's device started at its own moment.

??? info "What Detail does with a stream, and about the pictures"
    No analysis reads a stream yet: today a stream is kept with the recording and shown
    against the video in **Preview**.

    The pictures use two small files made up for these docs: `box1_events.csv`, a light
    switched on and off every 30 seconds and a tone between, from a controller whose clock
    started 2.5 seconds after box1's video; and `box1_sensor.csv`, a temperature and light
    log. They are not real data.

**Next:** [Detect and track](../user-guides/single-animal/detect-and-track.md).
