---
name: change-a-stored-format
description: Record a change to what a stored file holds — decide whether the number goes up, whether it is an experiment feature, then add the ShapeChange, the saved shape and the sample set, and run the two checks. Use when a writer changes what it writes: a new or renamed key, column, array or attribute, a changed dtype or chunk shape, a new kind of file, or a file that moves.
---

# Changing what a stored file holds

Every kind of file Detail stores has one line in `core/formats.py`, and every copy of Detail in a
lab reads the same experiment. A change to what a writer writes is therefore a change other copies
meet, older ones included. The specification is `DESIGN_PLAN.md` §2 *Stored formats* (the table,
shapes, the doorways, members a copy does not know) and §3 *Old data* (the rules for numbers). Read both
before step 1. This is the sequence.

**If the change is not recorded, the samples check fails.** `python
scripts/check_stored_samples.py` builds a fresh sample of every kind of file and compares each
with the saved shape of its format. Recording the change is what makes it pass. Never edit a saved
shape or a committed sample set by hand to get there.

## 1. Find the line, and the part

Find the file's line with `formats.match(rel_path, root)`. A new kind of file needs a new line,
with its probe in `tests/stored_samples/probes.py`.

Then name the part the change is in (`""` for a record's top level, `streams[].metadata`,
`arrays`, `columns`):

- **An open part** (the line's `open` names it, with the reason): the member names are a user's,
  an importer's or a method's, and no saved shape lists them. Nothing to record; stop here.
- **Any other part**: go on.

Do not name a part open to avoid the rest of this skill. A part is open only when its member
names are someone else's.

## 2. Does the number go up?

Ask one question: **would an older Detail misread the file, or fail to find it?**

| The change | Number |
|---|---|
| a member an older reader can ignore and still be right | stays; a new revision of the same number |
| a member whose meaning changed; one an older reader needs, removed or renamed; rows that mean something else; a file that moved | goes up |
| a value's meaning changed and the shape did not | stays; say how old files read in `old_meaning` |

**An older copy reads past a member it does not know, and keeps it when it rewrites the file.**
Nothing refuses an addition for you. So the question above is the whole safeguard: if an older
Detail ignoring the new member could compute something different, or act on the wrong data,
without saying so (a setting that changes what a run computes, a field that changes which frames
or recordings are used), the number goes up. If it would only show less, the number stays. Say
which in the pull request, and why.

A rewritten file (`rewritten=True`: `recording.yaml`, a run's status) changes only by adding, and
never takes a higher number from a rewrite. If it needs one, write a new file beside it, or make
the change an experiment feature (step 3).

## 3. Is it an experiment feature?

**Would a copy older than `v1.1.0` misread it or stop on it?** Those copies have no check but
`config.yaml`'s number. If yes:

1. add a row to `EXPERIMENT_FEATURES` (`core/formats.py`): `id`, `label`, `stored`, `why` with the
   `file:line` of what the old copy does, `owner`, `raised_by`, `detector`;
2. add its case to `core/stored_features.py::job_features`;
3. make sure every launch that can store it passes the body that holds it to
   `storage/experiment.py::require_features(experiment_dir, *bodies)`, which every launch
   already calls as the first statement of its `with code_copies.for_launch(...)` block
   (it raises the number for each feature `job_features` finds; a guard holds the call's
   place). Never raise the number before the copy is taken: it writes `config.yaml`;
4. add its test to `tests/api/test_experiment_number.py`: write the feature through every launch
   path and find `config.yaml` at 2.

## 4. Record it

1. Add a `ShapeChange` to the line: the number, the next revision (or revision 1 of a new number),
   `raises` (`True` for a new number, `False` for a new revision: it has no default, so the answer
   to step 2 is written down), `change` in a sentence a user can read, `old_meaning` where old
   files read differently, and `sample_set`, the label this change's merge will carry.
2. Keep the old reading path. A reader reads every number up to current and never rewrites the
   file. A typed reader built with `cls(**data)` builds from `records.known_keys(data, cls)`, so a
   key an older or a newer Detail wrote does not stop it.
3. If a registry member, option or module is new, add it to `SAMPLE_PLAN` in
   `scripts/build_stored_samples.py`, so the sample holds it.

## 5. Rebuild the shapes and add the sample set

```
python scripts/build_stored_samples.py --out <empty dir> --set <next label> --save-shapes
```

It writes `tests/stored_samples/<label>.zip`, its manifest, and the saved shape
`tests/stored_samples/shapes/<format>/<number>.<revision>.json`. Commit all three. Earlier sets
and earlier shape files are frozen: if one of them changed, something else is wrong.

## 6. Run the two checks

```
python scripts/check_stored_samples.py
detail experiment check <a real experiment>
```

The first passes when the table and the writers agree. The second reads every file of a real
experiment through today's readers and writes nothing: it is the only check against data no sample
holds. Then run the full suite (`ship-a-change`); the old-data tests read every committed set.

## 7. What the pull request says

- what changed in the file, in the words of the `ShapeChange`;
- whether the number went up, and why an older Detail would or would not misread the file;
- what an older copy does with a file this change writes (reads it without the new member, refuses
  it on its number, or, for an experiment feature, refuses the experiment);
- the new sample set's name, and both checks' last lines;
- the release note in `docs/changelog.md`, when a user of an older copy will see a refusal.
