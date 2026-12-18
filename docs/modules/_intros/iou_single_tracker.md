<!-- Prepended (prose only, no heading) to the generated modules/iou_single_tracker.md page. -->
The IoU single tracker follows one animal by where it was: each frame, it prefers the detection
that overlaps the subject's box on the frame before, so the track stays on the same animal when
another object comes close. Pieces of the animal can be merged into it.
