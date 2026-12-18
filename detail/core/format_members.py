"""The members each closed part of each stored format may hold (``DESIGN_PLAN.md`` §2
*Closed and open parts*).

A part is closed unless its line in ``core/formats.py`` names it open, and a closed part
lists every member it may hold, including every member an older shape had. A member a
file holds and its list does not name means a newer Detail wrote the file.

The lists were first taken from the saved shapes of the ``v1.0.0`` samples
(``tests/stored_samples/shapes/``). From here they are edited by hand, in the change that
adds the member, with a ``ShapeChange`` on the format's line.

Three tables make up a closed part's list: ``SAMPLED`` (what the samples hold),
``NOT_IN_A_SAMPLE`` (what today's code writes on a path the samples' build does not take) and
``RETIRED`` (what only a Detail older than the samples wrote). A member in none of them means a
newer Detail wrote the file, so a file an *older* Detail wrote must find each of its members in
one of them.

A part is named by a path: ``""`` is the top level of a record; ``a.b`` a block; ``a[]``
each entry of a list; ``a.*`` each value of a mapping keyed by an id; ``columns`` a CSV's
columns; ``arrays``, ``attrs`` and ``groups`` a zarr group's; ``groups/<name>/arrays`` a
subgroup's.
"""

from __future__ import annotations

#: format -> part -> the members a file of the ``v1.0.0`` samples holds there.
SAMPLED: dict[str, dict[str, frozenset[str]]] = {
    "activity_log": {
        "columns": frozenset(
            {
                "done",
                "elapsed_s",
                "eta_run_s",
                "eta_unit_s",
                "phase",
                "total",
                "ts",
                "unit",
                "unit_index",
                "unit_total",
            }
        ),
    },
    "analysis_run": {
        "artifacts[]": frozenset({"kind", "label", "path"}),
        "per_recording.*": frozenset({"status"}),
        "provenance": frozenset({"code_sha", "environment", "recordings"}),
        "provenance.recordings.*": frozenset({"labels_hash", "members", "videos"}),
        "provenance.recordings.*.members.*": frozenset(
            {"detection", "embedding", "tracking", "video"}
        ),
        "provenance.recordings.*.members.*.detection": frozenset(
            {"id", "model_id", "weights_source"}
        ),
        "provenance.recordings.*.members.*.embedding": frozenset(
            {"constructor", "id", "input_size", "model_id", "model_variant", "readout"}
        ),
        "provenance.recordings.*.members.*.tracking": frozenset(
            {"detection_run_id", "id", "tracker_id"}
        ),
        "provenance.recordings.*.videos.*": frozenset(
            {"mtime_ns", "sha256_ends", "size"}
        ),
    },
    "audit_bins": {
        "": frozenset({"bins", "schema_version"}),
        "bins.*": frozenset({"edges", "fixed_at"}),
    },
    "audit_log": {
        "columns": frozenset(
            {"answer", "drawn_at", "human_label", "instance_id", "score"}
        ),
    },
    "behavior_output_manifest": {
        "": frozenset(
            {
                "audited",
                "behavior_types",
                "label_paths",
                "label_space",
                "method",
                "names",
                "origin",
                "overlap",
                "producer",
                "provenance",
                "schema_version",
                "score",
                "vocabulary",
            }
        ),
        "method": frozenset(
            {
                "cutoffs",
                "granularity",
                "method_id",
                "min_match_s",
                "n_assigned_bouts",
                "n_codebook_rows",
                "n_fit_bouts",
                "n_labeled_rows",
                "params",
            }
        ),
        "producer": frozenset({"module_id", "run_id"}),
        "provenance": frozenset({"code_sha", "environment", "recordings"}),
        "provenance.recordings.*": frozenset({"labels_hash", "members", "videos"}),
        "provenance.recordings.*.members.*": frozenset(
            {"detection", "embedding", "tracking", "video"}
        ),
        "provenance.recordings.*.members.*.detection": frozenset(
            {"id", "model_id", "weights_source"}
        ),
        "provenance.recordings.*.members.*.embedding": frozenset(
            {"constructor", "id", "input_size", "model_id", "model_variant", "readout"}
        ),
        "provenance.recordings.*.members.*.tracking": frozenset(
            {"detection_run_id", "id", "tracker_id"}
        ),
        "provenance.recordings.*.videos.*": frozenset(
            {"mtime_ns", "sha256_ends", "size"}
        ),
        "score": frozenset({"direction", "meaning"}),
    },
    "behavior_tables": {
        "columns": frozenset(
            {
                "end_frame",
                "end_t_ns",
                "instance_id",
                "label",
                "label_path",
                "n_observed",
                "observed_ns",
                "recording_id",
                "score",
                "source_label",
                "start_frame",
                "start_t_ns",
                "subject",
                "t_ns",
            }
        ),
    },
    "clip_review": {
        "columns": frozenset(
            {
                "answer",
                "drawn_at",
                "end_t_ns",
                "label_path",
                "node",
                "recording_id",
                "subject",
                "t_ns",
            }
        ),
    },
    "comparison": {
        "": frozenset(
            {
                "aggregate_to",
                "candidate_floor_s",
                "created_at",
                "design",
                "design_column",
                "design_reason",
                "draws",
                "group_by",
                "groups",
                "id",
                "left_out",
                "levels",
                "location_export",
                "location_jump_speed",
                "location_moving_threshold",
                "location_sample_fps",
                "location_smooth_s",
                "measures",
                "min_units",
                "min_units_fraction",
                "n_observations",
                "n_units",
                "presence_s",
                "provenance",
                "pseudo_count_s",
                "ranking_measure",
                "ranking_statistic",
                "recordings",
                "remainder_labels",
                "schema_version",
                "screened_labels",
                "seed",
                "source",
                "source_run_id",
                "source_snapshot",
                "statistic",
                "status",
                "suppress_nesting",
                "verdict",
                "windows",
            }
        ),
        "location_export": frozenset({"sample_fps"}),
        "provenance": frozenset({"code_sha", "environment", "recordings", "source"}),
        "provenance.recordings.*": frozenset({"labels_hash", "members", "videos"}),
        "provenance.recordings.*.videos.*": frozenset(
            {"mtime_ns", "sha256_ends", "size"}
        ),
        "provenance.source": frozenset({"content_hash", "run_id", "snapshot_id"}),
        "windows": frozenset(
            {"anchor", "every_s", "kind", "length_s", "parts", "step_s"}
        ),
    },
    "comparison_report_manifest": {
        "": frozenset(
            {
                "aggregate_to",
                "artifacts",
                "comparison",
                "figure_theme",
                "group_by",
                "provenance",
                "source_run_id",
            }
        ),
        "provenance": frozenset({"code_sha", "environment", "recordings", "source"}),
        "provenance.recordings.*": frozenset({"labels_hash", "members", "videos"}),
        "provenance.recordings.*.videos.*": frozenset(
            {"mtime_ns", "sha256_ends", "size"}
        ),
        "provenance.source": frozenset({"content_hash", "run_id", "snapshot_id"}),
    },
    "comparison_tables": {
        "columns": frozenset(
            {
                "0",
                "a_mean",
                "a_n",
                "a_sem",
                "aggregate_to",
                "ancestors",
                "b_mean",
                "b_n",
                "b_sem",
                "change",
                "clears",
                "consistency",
                "contrast",
                "denominator_ns",
                "depth",
                "drug_A",
                "effect",
                "effect_is",
                "family_p",
                "floor",
                "group",
                "in_direction",
                "kept",
                "label",
                "label_display",
                "label_is_remainder",
                "label_to",
                "loo_sign_stable",
                "magnitude",
                "measure",
                "measurement",
                "n_present",
                "n_underlying",
                "n_units",
                "node",
                "observation",
                "own_p",
                "p",
                "p_kind",
                "pair_a",
                "pair_b",
                "parent",
                "present_a",
                "present_b",
                "q",
                "rank",
                "saline",
                "share",
                "statistic",
                "suggestion",
                "time_s",
                "unit",
                "value",
                "window_id",
            }
        ),
    },
    "dataset_record": {
        "": frozenset(
            {
                "background_share",
                "classes",
                "created_at",
                "excluded",
                "frames",
                "id",
                "keypoint_dataset",
                "n_background",
                "n_from_teacher",
                "n_requested",
                "n_train",
                "n_val",
                "name",
                "negative_classes",
                "per_class",
                "schema_version",
                "skeleton",
                "skeleton_digest",
                "skeleton_ref",
                "skipped",
                "source",
                "status",
                "task",
                "val_split",
            }
        ),
        "classes[]": frozenset({"id", "name"}),
        "excluded": frozenset({"audit", "no_instance", "unassigned", "undecodable"}),
        "frames[]": frozenset(
            {
                "frame_idx",
                "part_id",
                "recording_id",
                "source",
                "split",
                "t_ns",
                "track_ids",
            }
        ),
        "keypoint_dataset": frozenset(
            {
                "every_n_frames",
                "exclude_audit_s",
                "n_frames",
                "score_cutoff",
                "val_split",
            }
        ),
        "negative_classes[]": frozenset({"id", "name"}),
        "skeleton": frozenset({"edges", "layout", "names", "pairs"}),
        "skeleton_ref": frozenset({"digest", "id", "name"}),
        "skipped": frozenset({"below_min_area", "undecodable"}),
        "source": frozenset(
            {
                "classes",
                "detect_runs",
                "example_sets",
                "frame_selection",
                "kind",
                "logit_threshold",
                "match",
                "min_contour_area",
                "model",
                "model_variant",
                "module",
                "n_frames",
                "negative_classes",
                "recording_ids",
                "run_id",
                "sampling",
                "tracking_runs",
            }
        ),
        "source.classes[]": frozenset({"class_id", "name", "prompt"}),
        "source.example_sets.*": frozenset({"digest", "id"}),
        "source.frame_selection": frozenset({"mode", "n"}),
        "source.match": frozenset({"mask_grow", "min_inside"}),
        "source.negative_classes[]": frozenset({"class_id", "name", "prompt"}),
    },
    "detection_part": {
        "arrays": frozenset(
            {
                "bbox",
                "class_name",
                "confidence",
                "detection_idx",
                "frame_idx",
                "mask_rle",
                "t_ns",
            }
        ),
        "attrs": frozenset({"schema_version"}),
    },
    "distill_run": {
        "": frozenset(
            {
                "config",
                "created_at",
                "id",
                "kind",
                "name",
                "resume",
                "schema_version",
                "stages",
                "status",
            }
        ),
        "config": frozenset(
            {
                "base_model",
                "classes",
                "keypoint_dataset",
                "label_compute",
                "labeling",
                "name",
                "source_recording_ids",
                "teacher",
                "train_compute",
                "trainer_id",
                "training",
            }
        ),
        "config.classes[]": frozenset({"class_id", "name", "prompt"}),
        "config.keypoint_dataset": frozenset(
            {
                "every_n_frames",
                "exclude_audit_s",
                "n_frames",
                "score_cutoff",
                "val_split",
            }
        ),
        "config.label_compute": frozenset(
            {"backend", "cloud_instance", "cloud_provider", "device_indices"}
        ),
        "config.labeling": frozenset(
            {
                "background_share",
                "logit_threshold",
                "min_contour_area",
                "model_id",
                "model_variant",
                "n_frames",
                "negative_prompt",
                "sampling",
                "val_split",
            }
        ),
        "config.teacher": frozenset(
            {"detect_runs", "kind", "match", "skeleton_ref", "tracking_runs"}
        ),
        "config.teacher.match": frozenset({"mask_grow", "min_inside"}),
        "config.teacher.skeleton_ref": frozenset({"digest", "id", "name"}),
        "config.train_compute": frozenset(
            {"backend", "cloud_instance", "cloud_provider", "device_indices"}
        ),
        "config.training": frozenset({"batch_size", "epochs", "imgsz", "patience"}),
        "stages": frozenset({"label", "register", "train"}),
        "stages.label": frozenset({"dataset_id", "status"}),
        "stages.register": frozenset({"model_id", "status"}),
        "stages.train": frozenset({"model_id", "status"}),
    },
    "embedding_part": {
        "arrays": frozenset(
            {
                "align_mirrored",
                "det_row",
                "embedding",
                "frame_idx",
                "heading_deg",
                "heading_source",
                "t_ns",
            }
        ),
        "attrs": frozenset({"schema_version"}),
    },
    "embedding_record": {
        "": frozenset(
            {
                "align",
                "batch_size",
                "bg_color_scope",
                "canvas_scope",
                "channel_order",
                "compute",
                "constructor",
                "created_at",
                "facing_camera_ratio",
                "heading_coverage",
                "heading_cutoff",
                "heading_definition",
                "id",
                "input_size",
                "keypoint_run_id",
                "max_gap_s",
                "mirror_hold_s",
                "model_id",
                "model_variant",
                "output_dim",
                "readout",
                "renderer_spec",
                "schema_version",
                "status",
                "track_ids",
                "tracking_run_id",
            }
        ),
        "compute": frozenset(
            {"backend", "cloud_instance", "cloud_provider", "device_indices"}
        ),
        "heading_coverage.*.*": frozenset(
            {"dropped", "frames", "interpolated", "longest_gap_s", "own"}
        ),
        "heading_definition": frozenset({"back", "front"}),
    },
    "experiment_config": {
        "": frozenset({"created_at", "name", "next_recording_index", "schema_version"}),
    },
    "export_manifest": {
        "": frozenset(
            {
                "artifacts",
                "files",
                "outcomes",
                "schema_version",
                "scope",
                "status",
                "subject_id",
                "subject_kind",
                "targets",
                "written_at",
            }
        ),
        "outcomes[]": frozenset({"error", "files", "status", "target"}),
    },
    "export_run": {
        "": frozenset(
            {
                "created_at",
                "destination",
                "error",
                "files",
                "folder",
                "id",
                "outcomes",
                "params",
                "schema_version",
                "status",
                "subject_id",
                "subject_kind",
                "target_ids",
            }
        ),
        "destination": frozenset({"rel", "root"}),
        "outcomes[]": frozenset({"error", "files", "status", "target"}),
        "params": frozenset(
            {
                "destination",
                "folder",
                "options",
                "scope",
                "subject_id",
                "subject_kind",
                "target_ids",
            }
        ),
        "params.destination": frozenset({"rel", "root"}),
        "params.scope": frozenset({"frames"}),
    },
    "frame_view": {
        "arrays": frozenset({"instance_id", "observed", "t_ns"}),
        "attrs": frozenset({"built_from", "schema_version"}),
    },
    "heading_definitions": {
        "": frozenset({"definitions", "schema_version"}),
        "definitions[]": frozenset({"back", "front", "name"}),
    },
    "job_envelope": {
        "": frozenset(
            {
                "error",
                "export_status",
                "job",
                "mask_resolution",
                "parts",
                "pid",
                "progress",
                "schema_version",
                "status",
            }
        ),
        "parts[]": frozenset(
            {
                "dropped_frames",
                "error",
                "file",
                "frames_done",
                "frames_total",
                "gpu",
                "id",
                "mask_resolution",
                "status",
            }
        ),
        "progress": frozenset(
            {
                "classes_done",
                "classes_total",
                "elapsed_s",
                "epoch",
                "eta_s",
                "frames_done",
                "frames_total",
                "message",
                "metrics",
                "n_active_tracks",
                "parts_done",
                "parts_total",
                "recordings_done",
                "recordings_total",
                "total_epochs",
                "track_id",
                "type",
                "unit_label",
                "units_done",
                "units_total",
            }
        ),
    },
    "keypoint_detect_part": {
        "arrays": frozenset(
            {
                "bbox",
                "candidate_scores",
                "candidates",
                "confidence",
                "detection_row",
                "frame_idx",
                "point_scores",
                "points",
                "t_ns",
            }
        ),
        "attrs": frozenset(
            {"layout", "n_candidates", "schema_version", "skeleton_names"}
        ),
        "groups": frozenset({"extras"}),
    },
    "keypoint_detect_record": {
        "": frozenset(
            {
                "backbone",
                "batch_size",
                "compute",
                "coverage",
                "created_at",
                "crop_px",
                "decode",
                "detection_run_id",
                "every_n_frames",
                "example_set",
                "id",
                "matching",
                "min_pose_confidence",
                "model_id",
                "model_variant",
                "n_candidates",
                "resolved",
                "schema_version",
                "side_rule",
                "skeleton",
                "skeleton_digest",
                "skeleton_ref",
                "timing",
                "weights_source",
            }
        ),
        "backbone": frozenset({"id", "variant"}),
        "compute": frozenset(
            {"backend", "cloud_instance", "cloud_provider", "device_indices"}
        ),
        "coverage.*": frozenset({"frames", "frames_with_instance", "instances"}),
        "example_set": frozenset({"digest", "frames", "id", "marks", "name"}),
        "example_set.marks[]": frozenset(
            {
                "bbox",
                "frame_idx",
                "image",
                "marks",
                "part_id",
                "recording_id",
                "sampled_by",
                "t_ns",
                "track_id",
                "tracking_run_id",
            }
        ),
        "example_set.marks[].marks[]": frozenset(
            {"kind", "target", "visible", "x", "y"}
        ),
        "matching": frozenset(
            {
                "len_floor",
                "len_tol",
                "refine_tau",
                "side_penalty",
                "skel_tau",
                "topk",
                "topk_wide",
            }
        ),
        "skeleton": frozenset({"edges", "layout", "names", "pairs"}),
        "skeleton_ref": frozenset({"digest", "id", "name"}),
        "timing": frozenset({"frames", "frames_per_s", "seconds"}),
    },
    "keypoint_track_assignment": {
        "arrays": frozenset({"inside", "subject_id"}),
        "attrs": frozenset({"schema_version"}),
    },
    "keypoint_track_part": {
        "arrays": frozenset(
            {"changed", "frame_idx", "instance_row", "point_scores", "points", "t_ns"}
        ),
        "attrs": frozenset({"schema_version", "skeleton_names"}),
    },
    "keypoint_track_record": {
        "": frozenset(
            {
                "assignment",
                "config",
                "coverage",
                "created_at",
                "detect_run_id",
                "id",
                "match",
                "method",
                "schema_version",
                "skeleton",
                "skeleton_digest",
                "skeleton_ref",
                "timing",
                "tracking_run_id",
            }
        ),
        "assignment.*": frozenset({"assigned", "instances", "unassigned"}),
        "config": frozenset(
            {
                "decode_cutoff",
                "despike",
                "despike_floor",
                "despike_k",
                "despike_window_s",
                "mirror_weight",
                "missing_penalty",
                "smooth",
                "smooth_kernel",
                "smooth_min_points",
                "smooth_truncate",
                "smooth_window_s",
                "transition_sigma_body",
            }
        ),
        "coverage.*.*": frozenset({"placed", "total"}),
        "match": frozenset({"mask_grow", "min_inside"}),
        "skeleton": frozenset({"edges", "layout", "names", "pairs"}),
        "skeleton_ref": frozenset({"digest", "id", "name"}),
        "timing": frozenset({"frames", "seconds"}),
    },
    "kinematics_part": {
        "arrays": frozenset(
            {"bbox_norm", "cx_norm", "cy_norm", "frame_idx", "mask_area_norm", "t_ns"}
        ),
        "attrs": frozenset({"schema_version"}),
    },
    "location_export_manifest": {
        "": frozenset(
            {
                "body_axis",
                "columns",
                "detection_run_id",
                "every_n_frames",
                "files",
                "keypoint_cutoff",
                "keypoint_names",
                "keypoint_run_id",
                "mask_resolution",
                "pixels_per_mm",
                "point_ids",
                "remove_thin_parts",
                "roi_ids",
                "sample_fps",
                "schema_version",
                "tracking_run_id",
                "video_resolution",
            }
        ),
        "columns": frozenset(
            {"keypoints", "point_relations", "roi_relations", "tracks"}
        ),
        "files": frozenset({"keypoints", "point_relations", "roi_relations", "tracks"}),
    },
    "location_tables": {
        "columns": frozenset(
            {
                "bbox_area_mm2",
                "bbox_area_norm",
                "bbox_area_px",
                "bbox_cx_mm",
                "bbox_cx_norm",
                "bbox_cx_px",
                "bbox_cy_mm",
                "bbox_cy_norm",
                "bbox_cy_px",
                "bbox_frac_in_roi",
                "bbox_fully_in_roi",
                "bbox_x1_norm",
                "bbox_x1_px",
                "bbox_x2_norm",
                "bbox_x2_px",
                "bbox_y1_norm",
                "bbox_y1_px",
                "bbox_y2_norm",
                "bbox_y2_px",
                "body_angle_deg",
                "body_area_mm2",
                "body_area_norm",
                "body_area_px",
                "body_cx_mm",
                "body_cx_norm",
                "body_cx_px",
                "body_cy_mm",
                "body_cy_norm",
                "body_cy_px",
                "body_length_mm",
                "body_length_px",
                "body_width_mm",
                "body_width_px",
                "centroid_dist_mm",
                "centroid_dist_norm",
                "centroid_dist_px",
                "centroid_in_roi",
                "frame_idx",
                "keypoint",
                "mask_area_mm2",
                "mask_area_norm",
                "mask_area_px",
                "mask_centroid_dist_mm",
                "mask_centroid_dist_norm",
                "mask_centroid_dist_px",
                "mask_centroid_in_roi",
                "mask_cx_mm",
                "mask_cx_norm",
                "mask_cx_px",
                "mask_cy_mm",
                "mask_cy_norm",
                "mask_cy_px",
                "mask_frac_in_roi",
                "mask_fully_in_roi",
                "object_id",
                "point_id",
                "point_in_bbox",
                "point_in_mask",
                "point_name",
                "roi_id",
                "roi_name",
                "score",
                "signed_dist_mm",
                "signed_dist_norm",
                "signed_dist_px",
                "t_ns",
                "visible",
                "x_mm",
                "x_norm",
                "x_px",
                "y_mm",
                "y_norm",
                "y_px",
            }
        ),
    },
    "model_record": {
        "": frozenset(
            {
                "base_model",
                "classes",
                "created_at",
                "dataset_id",
                "description",
                "hyperparams",
                "id",
                "made_by",
                "metrics",
                "model_family",
                "name",
                "negative_classes",
                "notes",
                "preview",
                "provenance",
                "role",
                "schema_version",
                "skeleton",
                "skeleton_ref",
                "source",
                "status",
                "task",
                "teacher",
                "trained_with",
                "trainer_id",
                "weights",
                "weights_sha256",
            }
        ),
        "classes[]": frozenset({"id", "name"}),
        "negative_classes[]": frozenset({"id", "name"}),
        "provenance": frozenset(
            {
                "base_model",
                "distilled_at",
                "hyperparams",
                "metrics",
                "source_dataset_id",
                "source_experiments",
                "trained_with",
                "trainer_id",
            }
        ),
        "provenance.source_experiments[]": frozenset({"id", "name"}),
        "provenance.trained_with": frozenset({"args", "backend", "version"}),
        "skeleton": frozenset({"edges", "layout", "names", "pairs"}),
        "skeleton_ref": frozenset({"digest", "id", "name"}),
        "teacher": frozenset(
            {"dataset_id", "detect_runs", "distill_run_id", "kind", "tracking_runs"}
        ),
        "trained_with": frozenset({"args", "backend", "version"}),
        "weights": frozenset({"best", "last"}),
    },
    "node_cache": {
        "arrays": frozenset(
            {
                "leaf_members",
                "leaf_rec_pos",
                "leaf_rec_time_ns",
                "leaf_time_ns",
                "recording_ids",
                "run_cx",
                "run_cy",
                "run_dist_sum",
                "run_end_ns",
                "run_last_ns",
                "run_leaf",
                "run_recording",
                "run_rows",
                "run_start_ns",
                "run_subject",
                "separation",
            }
        ),
        "attrs": frozenset({"built_from", "clips", "schema_version"}),
    },
    "part_progress": {
        "": frozenset(
            {"frames_done", "frames_total", "part_id", "status", "track_id", "ts"}
        ),
    },
    "preview_frames": {
        "arrays": frozenset({"src_frame"}),
        "attrs": frozenset(
            {
                "codec",
                "fps",
                "height",
                "n_source_frames",
                "schema_version",
                "source_height",
                "source_width",
                "width",
            }
        ),
    },
    "preview_index": {
        "*": frozenset({"key", "mtime_ns", "size"}),
    },
    "preview_masks": {
        "arrays": frozenset({"bbox", "mask_rle", "object_id", "proxy_frame"}),
        "attrs": frozenset(
            {
                "built_from",
                "detection_run_id",
                "height",
                "n_proxy_frames",
                "proxy_key",
                "schema_version",
                "tracking_run_id",
                "width",
            }
        ),
    },
    "processing_run": {
        "": frozenset(
            {
                "config",
                "created_at",
                "id",
                "module_id",
                "per_recording",
                "recording_ids",
                "schema_version",
                "status",
            }
        ),
        "per_recording.*": frozenset({"run_id", "status"}),
    },
    "query_background": {
        "arrays": frozenset(
            {
                "recording_ids",
                "rows",
                "scope",
                "seed",
                "size",
                "strategy",
                "subjects",
                "vectors",
            }
        ),
    },
    "query_search_shard": {
        "arrays": frozenset({"end", "peak", "row_offset", "score", "start"}),
    },
    "query_state": {
        "": frozenset(
            {
                "behaviors",
                "embed_run_id",
                "method",
                "method_params",
                "schema_version",
                "search_recording_ids",
                "track_id",
            }
        ),
        "behaviors[]": frozenset(
            {"cutoff", "examples", "id", "name", "negatives", "removed"}
        ),
        "behaviors[].examples[]": frozenset(
            {"end_t_ns", "n_rows", "recording_id", "start_t_ns", "track_id"}
        ),
        "behaviors[].negatives[]": frozenset(
            {"end_t_ns", "n_rows", "recording_id", "start_t_ns", "track_id"}
        ),
        "behaviors[].removed[]": frozenset(
            {"at", "end_t_ns", "recording_id", "subject", "t_ns"}
        ),
    },
    "quick_segment_test": {
        "": frozenset(
            {
                "compute",
                "frame_results",
                "model_id",
                "n_sample_frames",
                "prompt_colors",
                "prompts",
                "sampled_frames",
                "sampling",
                "source_videos",
            }
        ),
        "compute": frozenset(
            {"backend", "cloud_instance", "cloud_provider", "device_indices"}
        ),
        "frame_results[]": frozenset({"counts", "frame_idx"}),
        "prompts[]": frozenset({"label", "prompt"}),
        "prompts[].prompt": frozenset({"targets"}),
        "prompts[].prompt.targets[]": frozenset({"class_name", "cue", "cue_type"}),
        "sampled_frames[]": frozenset({"frame_idx", "part_index"}),
    },
    "recording_record": {
        "": frozenset(
            {
                "arenas",
                "calibration",
                "created_at",
                "detection_runs",
                "embedding_runs",
                "id",
                "keypoint_detect_runs",
                "keypoint_track_runs",
                "name",
                "points",
                "rois",
                "schema_version",
                "streams",
                "tracking_runs",
                "video",
            }
        ),
        "arenas[]": frozenset({"id", "n_vertices", "name"}),
        "calibration": frozenset(
            {
                "distance_mm",
                "pixels_per_mm",
                "points",
                "ref_resolution",
                "schema_version",
            }
        ),
        "points[]": frozenset({"active", "id", "n_vertices", "name"}),
        "rois[]": frozenset({"active", "id", "n_vertices", "name"}),
        "video": frozenset(
            {
                "files",
                "fps_actual",
                "fps_container",
                "fps_source",
                "resolution",
                "storage",
                "total_duration_s",
            }
        ),
        "video.files[]": frozenset(
            {
                "file",
                "fingerprint",
                "frame_count",
                "id",
                "index",
                "origin",
                "source",
                "timestamps",
            }
        ),
        "video.files[].fingerprint": frozenset({"mtime_ns", "sha256_ends", "size"}),
        "video.files[].origin": frozenset({"rel", "root"}),
        "video.files[].source": frozenset({"rel", "root"}),
        "video.files[].timestamps": frozenset({"active", "generated", "user"}),
    },
    "run_machine": {
        "": frozenset(
            {
                "accelerator",
                "cpu",
                "cpu_cores",
                "detail",
                "driver",
                "gpu",
                "gpu_memory_gb",
                "machine",
                "os",
                "ram_gb",
                "schema_version",
                "torch",
            }
        ),
    },
    "run_progress": {
        "": frozenset(
            {
                "current_recording",
                "elapsed_s",
                "eta_s",
                "inner",
                "inner_fraction",
                "message",
                "overall_fraction",
                "phase",
                "recordings_at_start",
                "recordings_done",
                "recordings_total",
                "stage_count",
                "stage_index",
            }
        ),
    },
    "run_resources": {
        "": frozenset(
            {
                "gpu_backend",
                "peak_gpu_allocated_bytes",
                "peak_gpu_reserved_bytes",
                "peak_ram_bytes",
                "sample_interval_s",
                "schema_version",
            }
        ),
    },
    "skeleton_entry": {
        "": frozenset(
            {"created_at", "digest", "id", "name", "schema_version", "skeleton"}
        ),
        "skeleton": frozenset({"edges", "layout", "names", "pairs"}),
    },
    "snapshot": {
        "": frozenset(
            {
                "code_sha",
                "content_hash",
                "parent",
                "reason",
                "schema_version",
                "snapshot_id",
                "state",
                "taken_at",
            }
        ),
        "state": frozenset(
            {
                "behaviors",
                "clip_edits",
                "embed_run_id",
                "embed_run_ids",
                "granularity",
                "label_origins",
                "labels",
                "membership_changed_at",
                "method",
                "method_params",
                "names_by_granularity",
                "node_labels",
                "resolved_names",
                "resolved_paths",
                "search_recording_ids",
                "source_recording_ids",
                "track_id",
            }
        ),
        "state.behaviors[]": frozenset(
            {"cutoff", "examples", "id", "name", "negatives", "removed"}
        ),
        "state.behaviors[].examples[]": frozenset(
            {"end_t_ns", "n_rows", "recording_id", "start_t_ns", "track_id"}
        ),
        "state.behaviors[].negatives[]": frozenset(
            {"end_t_ns", "n_rows", "recording_id", "start_t_ns", "track_id"}
        ),
        "state.behaviors[].removed[]": frozenset(
            {"at", "end_t_ns", "recording_id", "subject", "t_ns"}
        ),
        "state.clip_edits[]": frozenset(
            {
                "at",
                "end_t_ns",
                "from_label",
                "recording_id",
                "subject",
                "t_ns",
                "to_label",
            }
        ),
    },
    "stream_presets": {
        "": frozenset({"presets", "schema_version"}),
        "presets[]": frozenset({"config", "importer", "name", "offset_ns"}),
    },
    "temporal_fit": {
        "arrays": frozenset(
            {
                "assigned_distance",
                "assigned_fine_cluster",
                "dist",
                "end_frames",
                "end_t_ns",
                "fine_distance",
                "fine_labels",
                "frame_idx",
                "levels",
                "min_run_s",
                "recording_ids",
                "recording_index",
                "sample",
                "sample_rows",
                "seed",
                "start_frames",
                "start_t_ns",
                "subjects",
                "t_ns",
                "tree_children",
                "tree_height",
                "tree_leaf_of_row",
                "tree_n_rows",
                "tree_rung_merges",
                "tree_size",
            }
        ),
    },
    "temporal_state": {
        "": frozenset(
            {
                "clip_edits",
                "embed_run_id",
                "embed_run_ids",
                "granularity",
                "label_origins",
                "labels",
                "membership_changed_at",
                "method",
                "method_params",
                "names_by_granularity",
                "node_labels",
                "resolved_names",
                "resolved_paths",
                "schema_version",
                "source_recording_ids",
                "track_id",
            }
        ),
        "clip_edits[]": frozenset(
            {
                "at",
                "end_t_ns",
                "from_label",
                "recording_id",
                "subject",
                "t_ns",
                "to_label",
            }
        ),
        "label_origins.*": frozenset(
            {"column", "comparison", "kept", "relation", "screen", "text"}
        ),
    },
    "timestamp_map": {
        "columns": frozenset({"frame_idx", "t_ns"}),
    },
    "tool_run": {
        "": frozenset(
            {
                "compute",
                "config",
                "created_at",
                "id",
                "label",
                "model_id",
                "model_variant",
                "prompt",
                "prompts",
                "result",
                "schema_version",
                "source_video",
                "source_videos",
                "status",
                "tool_id",
            }
        ),
        "compute": frozenset(
            {"backend", "cloud_instance", "cloud_provider", "device_indices"}
        ),
        "prompt": frozenset({"targets"}),
        "prompt.targets[]": frozenset({"class_name", "cue", "cue_type"}),
        "prompts[]": frozenset({"targets"}),
        "prompts[].targets[]": frozenset({"class_name", "cue", "cue_type"}),
    },
    "track_assignment": {
        "arrays": frozenset({"object_id"}),
        "attrs": frozenset({"schema_version"}),
    },
    "track_handoff": {
        "": frozenset({"parts_completed", "schema_version", "state"}),
    },
    "track_record": {
        "": frozenset(
            {
                "arena_ids",
                "created_at",
                "detection_run_id",
                "hyperparams",
                "id",
                "n_detections_assigned",
                "n_detections_unassigned",
                "n_tracks",
                "schema_version",
                "subject_labels",
                "tracker_id",
            }
        ),
    },
    "track_summary": {
        "arrays": frozenset(
            {
                "class_name",
                "first_frame",
                "last_frame",
                "mean_conf",
                "n_detections",
                "n_gaps",
                "track_id",
            }
        ),
        "attrs": frozenset({"schema_version"}),
    },
}

#: Members today's code writes that no file of the ``v1.0.0`` samples holds: a failed run's
#: ``error``, an import's status, a setting only one kind of export has. They are closed
#: members like the rest; the next sample set must hold them, and then they move up
#: (``tests/storage/test_stored_samples.py`` fails on one a sample does hold).
NOT_IN_A_SAMPLE: dict[str, dict[str, frozenset[str]]] = {
    "analysis_run": {
        "per_recording.*": frozenset({"error"}),
        "provenance": frozenset({"error"}),
        "provenance.recordings.*.videos.*": frozenset({"missing"}),
    },
    "behavior_output_manifest": {
        "provenance": frozenset({"error"}),
        "provenance.recordings.*.videos.*": frozenset({"missing"}),
    },
    "comparison": {
        "provenance": frozenset({"error"}),
        "provenance.recordings.*.videos.*": frozenset({"missing"}),
    },
    "comparison_report_manifest": {
        "provenance": frozenset({"error"}),
        "provenance.recordings.*.videos.*": frozenset({"missing"}),
    },
    "dataset_record": {
        "": frozenset({"error"}),
        "source": frozenset({"example_set", "model_id", "settings"}),
    },
    "distill_run": {
        "": frozenset({"error"}),
        # A teacher that is a patch-matching method (`kind: model`,
        # `keypoint_distill._resolve_patch_teacher`). The samples' distill run has the
        # other kind, a keypoint detect run. Found by the file check on real
        # experiments, which it refused as made by a newer Detail.
        "config.teacher": frozenset(
            {
                "compute",
                "example_set",
                "model_id",
                "model_variant",
                "settings",
                "skeleton",
            }
        ),
        "stages.label": frozenset({"error"}),
        "stages.register": frozenset({"error"}),
        "stages.train": frozenset({"error"}),
    },
    "embedding_record": {
        "": frozenset({"every_n_frames"}),
    },
    "experiment_config": {
        "": frozenset({"description"}),
    },
    "export_manifest": {
        "": frozenset({"empty", "whole"}),
    },
    "export_run": {
        "": frozenset({"empty"}),
        "params.scope": frozenset({"cluster", "instance_ids", "recording_ids"}),
    },
    "keypoint_detect_record": {
        "": frozenset({"track_ids", "tracking_run_id"}),
    },
    "model_record": {
        "": frozenset({"error", "skeleton_digest", "stopped_at_epoch"}),
        "provenance": frozenset({"teacher"}),
        # A patch-matching teacher: see `distill_run` above.
        "teacher": frozenset({"example_set", "model_id"}),
    },
    "node_cache": {
        # A clustering method that scores a clip by its distance to its node's centroid
        # (`ClipScoring.kind == "centroid"`): no method registered today asks for it.
        "arrays": frozenset({"leaf_vec_sum", "run_vec_sum"}),
    },
    "processing_run": {
        "": frozenset({"error"}),
        "per_recording.*": frozenset({"detail", "error"}),
    },
    "query_state": {
        "": frozenset({"k", "status"}),
    },
    "recording_record": {
        "": frozenset({"import_error", "import_status"}),
        "video.files[]": frozenset({"origin_name"}),
    },
    "skeleton_entry": {
        "": frozenset({"derived_from"}),
    },
    "snapshot": {
        "": frozenset({"id"}),
        "state": frozenset({"names"}),
    },
    "temporal_state": {
        "label_origins.*": frozenset({"alpha", "family_p", "own_p", "q"}),
    },
    "tool_run": {
        "": frozenset({"error"}),
    },
    "track_record": {
        "": frozenset({"status"}),
    },
}

#: Members only a Detail older than the ``v1.0.0`` samples wrote: today's code writes none of
#: them, so no sample can hold one (``tests/storage/test_stored_samples.py`` fails on one a
#: sample does), and a file holding one was made by an older Detail, not a newer. Accepted on
#: a read and kept by a rewrite; what a member meant is its reader's business (a node cache's
#: thumbnails are ignored and the cache asks for a rebuild, an export made with thin parts
#: removed is refused by the comparison that reads it). Found by reading the experiments
#: those builds made through both doorways; a member found the same way is added here.
RETIRED: dict[str, dict[str, frozenset[str]]] = {
    # The score bins an audit once recorded; nothing writes `audit.yaml` today.
    "audit_bins": {
        "": frozenset({"stratified_by"}),
        "bins.*": frozenset({"seed"}),
    },
    # Thin-part removal, taken out of the location export (#102).
    "comparison": {
        "location_export": frozenset({"remove_thin_parts", "thin_part_scale"}),
    },
    "job_envelope": {
        "": frozenset({"completed_at", "started_at"}),
    },
    "location_export_manifest": {
        "": frozenset({"thin_part_opening_px", "thin_part_scale"}),
    },
    # A cache from before every clip was listed: per-node member lists, thumbnails and the
    # size floor (`storage/node_cache.py`, *Older caches still read*).
    "node_cache": {
        "arrays": frozenset(
            {
                "list_kind",
                "list_node",
                "list_rank",
                "list_thumb",
                "thumb_bytes",
                "thumb_cx",
                "thumb_cy",
                "thumb_end_ns",
                "thumb_frame_ns",
                "thumb_offsets",
                "thumb_recording",
                "thumb_subject",
                "thumb_t_ns",
            }
        ),
        "attrs": frozenset({"min_cluster_s", "pictured"}),
    },
    "processing_run": {
        "": frozenset({"compute", "duration_s", "parallelism"}),
        "per_recording.*": frozenset({"compute", "duration_s"}),
    },
    "run_progress": {
        "": frozenset({"live"}),
    },
    # The size floor's key in a clustering state (`configs/clustering_legacy.py`), and so in a
    # snapshot of one.
    "snapshot": {
        "state": frozenset({"cache_floor_s"}),
    },
    "temporal_state": {
        "": frozenset({"cache_floor_s"}),
    },
}

#: Parts that are neither closed nor open: named so that leaving one out is a choice.
UNCHECKED: dict[str, dict[str, str]] = {
    "analysis_run": {
        "": "a module puts its own result members beside the record's, and a run of a module since removed must still open"
    }
}


def closed(name: str) -> dict[str, frozenset[str]]:
    """Every closed part of the format ``name`` with all the members it may hold."""
    out = dict(SAMPLED.get(name, {}))
    for table in (NOT_IN_A_SAMPLE, RETIRED):
        for part, members in table.get(name, {}).items():
            out[part] = out.get(part, frozenset()) | members
    return out
