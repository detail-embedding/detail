# Calibrate distance

**Use this when** you want speeds and distances in millimetres instead of pixels.<br>
**Where:** a recording › **Edit scene geometry…** › **+ Distance calibration**

You need two points in the picture whose real distance apart you know, both on the floor.

1. Open the recording: **Recordings** in the list on the left, then double-click its row.
2. Click **Edit scene geometry…**, then **+ Distance calibration**.
3. Click the two points.
4. Type the distance in **Known distance**, and choose **mm** or **cm**.
5. Click **Save**.

![The editor with a distance calibration drawn as a blue line from the left wall to the right wall, Known distance set to 200 mm, and Save highlighted.](../assets/user-guides/single-animal/set-up/editor-calibration.png)

??? info "What the new controls do"
    1. **Known distance**: the real distance between the two points you clicked.
    2. **Unit**: **mm** or **cm**, for the number in **Known distance**.

**Check:** the recording's page shows the calibration, in px/mm, under **Scene geometry**.

??? info "Choosing the two points"
    Use the longest distance you know, measured on the floor. A click a few pixels off
    matters less over a long distance. From above, things higher up look bigger, so a
    distance measured at the top of the walls makes the floor's measurements wrong.

??? info "Is it required?"
    No. Without it, everything Detail measures is in pixels, which cannot be compared
    between cameras.

**Next:** [Copy the setup to other recordings](copy-setup.md). The calibration copies only to
recordings whose videos are the same shape.
