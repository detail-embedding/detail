# Release notes

What changed in each labelled release of Detail, newest first. To get a newer release, see [Launch and update](user-guides/launch-and-update.md).

## v1.0.0

The first labelled release.

- **It reads every file the way Detail did before it.** Nothing about an experiment you already have changes when you update to it.
- **Stored samples of every kind of file Detail writes.** Each later release is tested against them, so a change that would stop an older experiment from opening is caught before it reaches you.
- **Experiments lists an experiment it cannot read, with the reason.** One such experiment no longer keeps the others off the screen. An experiment made by a later release reads *This experiment was made by a newer Detail. Update Detail to open it.*, in the app, in the CLI and in Python.

**If several computers open experiments in one data folder, update Detail on all of them together before you use new features.** Some features of later releases (start and end times, fields of view, compound prompts, the GPU choice, SAM 3 detection runs, tracking several classes in one run, and the others each release's notes list) mark the experiment as needing that version or later. A copy of Detail older than v1.0.0 then refuses that experiment, and its window does not open while that experiment is in its workspace. From v1.0.0 on, an older copy lists the experiment as one it cannot read, with the reason.
