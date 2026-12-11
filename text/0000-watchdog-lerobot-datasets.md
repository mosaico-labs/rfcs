# LeRobot Datasets in the Watchdog

## Summary

The Watchdog ingests MCAP files and ROS bags, but not LeRobot datasets: a
dataset is a folder, and the Watchdog only looks at files ([#1291][issue]).
This RFC lets the Watchdog find LeRobot datasets in the watched folder and
ingest them with `LeRobotInjector`, one sequence per episode.

A dataset is ingested only once LeRobot has finished writing it, and the
Watchdog records each episode, so a resumed recording adds only its new
episodes. The two state files are replaced by one status file, which can
hold episodes.

## Glossary

- **Episode**: one recording inside a LeRobot dataset, numbered from 0. It
  is ingested as the sequence `<prefix>_episode_<index>`.
- **Parquet footer**: the end of a Parquet file, written when the file is
  closed. A file without it cannot be read.
- **Status file**: `.dataset_status.toml`, which replaces
  `.already_loaded.txt` and `.quarantine_file.txt`.

## Motivation

A team recording with `lerobot-record` has to run the LeRobot injector by
hand for every dataset, and again every time it resumes a recording. The
Watchdog should do it, as it does for MCAP files.

A dataset is not just another type of file:

- It is written for a long time: 50 episodes by default, with a pause of
  60 seconds between two of them. While it is recorded, its open Parquet
  files have no footer.
- It holds many sequences, and a failure usually concerns one episode.
- It grows when a recording is resumed.

The state files hold one path per line, so they cannot record episodes, or
a dataset that is waiting for its recording to end.

## Design

The changes are in the Python SDK: the Watchdog, the LeRobot Bridge and
the LeRobot injection commands.

### Finding the datasets

A folder is a LeRobot dataset when `LeRobotLoader.is_dataset()` says so: it
has `meta/info.json`, `meta/episodes/` and `data/`. The scan does not enter
a dataset folder, so its files are never ingested on their own. LeRobot
2.x datasets have another layout, so they are not recognized and are
ignored, as today.

To skip these folders, the scan walks the watched folder itself instead of
using `rglob`. It also ignores hidden files and folders, for every type:
LeRobot writes an exported dataset in a hidden folder before renaming it.
`glob_pattern` applies to dataset folders as to files.

### When a dataset is complete

While LeRobot records a dataset, it keeps two Parquet files open, one in
`data/` and one in `meta/episodes/`, and writes their footer only when it
closes them. Until then the dataset cannot be read.

The age of the files is not enough. Between two episodes, `lerobot-record`
waits 60 seconds by default, longer than the default `--min-file-age` of
30 seconds, so the Watchdog would open the dataset during a pause and fail.

At every scan, the Watchdog checks each dataset in this order:

1. No file of the dataset changed in the last `min_file_age_s` seconds.
2. Every file of `meta/episodes/` has its footer.
3. The episodes are listed: those without an entry in the status file are
   new.
4. The data file of every new episode has its footer.

A footer is checked with `pyarrow.parquet.read_metadata()`, which reads
only the end of the file. If a check fails, the dataset is `WAITING`, and
it is checked again at the next scan. The consumer checks again right
before ingesting a dataset, since a recording may be resumed while the
dataset is in the queue.

If the metadata of a dataset cannot be opened, for example because of an
unsupported version, the dataset is `INVALID`. The Watchdog then skips it
until its table is deleted from the status file.

### The status file

```toml
["."]
status = "COMPLETED"
"drive.mcap" = "LOADED"

["run_01/pusht"]
status = "PARTIAL"
episode_000000 = "LOADED"
episode_000001 = "QUARANTINED"

["run_02/stack"]
status = "WAITING"
```

- There is one table per LeRobot dataset, and one per folder holding MCAP
  files and ROS bags, with `"."` for the watched folder itself.
- An entry is `IN_QUEUE`, `LOADED` or `QUARANTINED`. A file or an episode
  without an entry is new, so the new episodes of a resumed recording are
  ingested once the dataset is complete again.
- `status` is `COMPLETED`, `PARTIAL`, `WAITING` or `INVALID`, and is there
  for people to read. The Watchdog computes it again at every scan, and
  overwrites a manual edit, except `INVALID`, which excludes a dataset.
- Deleting an entry makes the Watchdog try it again. An entry with an
  unknown state stops the Watchdog.
- The old state files are not read: the files listed there are tried
  again, fail with `already exists`, and are quarantined.

### Ingesting a dataset

`LeRobotInjector` gets an `episodes` option, and the `--episodes` flag in
both LeRobot injection commands, to ingest only some episodes. It also
exposes the episodes it ingested as `ingested_episodes`, also after an
error or a `Ctrl-C`.

The Watchdog ingests a queued dataset with one run of `LeRobotInjector`,
with the new episodes and the same settings as its other injectors. The
episodes of the run that are not in `ingested_episodes` failed, including
those a fatal error, such as a lost connection, did not reach.

`on_error` applies to each episode:

- `quarantine`: the failed episodes are quarantined.
- `retry`: the failed episodes are ingested again, in a new run with only
  them, up to `retry_number` times, then quarantined.
- `raise`: the ingested episodes are `LOADED`, then the Watchdog stops.
  The failed episodes are new again at the next start.

After a `Ctrl-C`, the ingested episodes are `LOADED`, and the others are
new again at the next start.

### Sequence names

The prefix of a dataset is built from its path, with the rules used for
file names: `run_01/pusht` gives `run_01-pusht_episode_000000`,
`run_01-pusht_episode_000001`, and so on. These names never clash with
those of files, which end with `__<extension>`, such as
`run_01-drive__mcap`.

## Drawbacks

- It is a breaking change. The old state files are not migrated, so the
  files already ingested are tried once more and quarantined. Hidden files
  are no longer ingested. `**` in `glob_pattern` now matches exactly one
  folder, so `"**/*.mcap"` no longer matches a file at the root of the
  watched folder.
- A recording that crashes before it is finalized never gets its footers,
  so its dataset stays `WAITING`.
- A typo in the status file stops the Watchdog, where today a state file
  that cannot be read only logs a warning.
- If the Watchdog is killed during a run, the episodes ingested in that
  run have no entry. At the next start they fail with `already exists` and
  are quarantined.
- Every scan checks every dataset, and the status file gets one line per
  episode.
- An episode is identified by its index, so a dataset rewritten under the
  same path is considered ingested.
- Two paths can give the same prefix, such as `run-01/pusht` and
  `run/01-pusht`: the episodes of the second fail with `already exists`.
  Files have the same problem today.

## Alternatives

- Ingest a dataset once, as a whole. It is simpler, but the new episodes
  of a resumed recording are never ingested, and a run where only some
  episodes fail has no good outcome.
- Keep the state files, with one line per episode. It needs no migration,
  but cannot show that a dataset is waiting.
- Ask `mosaicod` which episodes exist. It needs no records, but a failed
  episode would be tried again at every scan.
- Wait for a marker file, such as `.ready`. It is reliable, but LeRobot
  does not write one, so every user would have to.
- Import the old state files at the first start. It avoids trying the
  ingested files again, but keeps code for the old format.

## Out of Scope

- Video features. Ingesting the cameras recorded as video is a change of
  the LeRobot Bridge. The Watchdog will then also wait for the video files.
- Datasets in an object store or on the Hugging Face Hub.

## Open Questions

There are no open questions.

## Implementation Parts

Once this RFC is approved, each part becomes a sub-issue of its issue in
the Mosaico repository ([From an RFC to the code][rfc-to-code]). Parts 1,
2 and 3 are independent, and part 4 needs all of them. Parts 2 and 3 are
breaking changes.

1. The `episodes` option, the `--episodes` flag and `ingested_episodes`
   in `LeRobotInjector`.
2. The status file, for MCAP files and ROS bags, replacing the state
   files.
3. The new walk of the watched folder, ignoring hidden files and folders.
4. The LeRobot datasets: finding them, checking that they are complete,
   recording their episodes and ingesting them.

[issue]: https://github.com/mosaico-labs/mosaico/issues/1291
[rfc-to-code]: https://github.com/mosaico-labs/rfcs#from-an-rfc-to-the-code
