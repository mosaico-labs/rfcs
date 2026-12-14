# Data Loader and Training Dataset

## Summary

A PyTorch dataset that reads training samples from `mosaicod`, straight
from the recordings. The user chooses the episodes with a query, maps
topics to model inputs, and sets a frame rate and a sync policy for each
topic. Mosaico aligns the topics on a fixed-rate grid and returns
LeRobot-shaped samples. Sharding, shuffling, resuming and prefetching stay
with the training framework.

## Glossary

- **Grid**: the fixed-rate timeline of an episode, `t_k = t0 + k * period`.
- **Step**: one point `k` of the grid. A sample is built around a step.
- **Window**: the steps around a sample, from `k - p` to `k + f`, for
  example the past observations and the future actions of a policy.
- **Block**: a range of consecutive steps of one episode, read with one
  `do_get` per topic and kept in memory to serve many samples.
- **Sync policy**: how a topic gets a value at a step. `SyncHold` takes
  the last value at or before the step, `SyncAsOf` does the same up to a
  maximum age, `SyncDrop` takes only a value inside the step.

## Motivation

The ML module can already feed a training loop: `DataFrameExtractor`
reads a sequence in time windows, `SyncTransformer` aligns its topics on a
fixed-rate grid, and the docs wrap them in a PyTorch `IterableDataset`.
This works for one sequence, read in order. Training a policy on many
episodes needs more, and today each user writes it:

- **No random access.** `SyncTransformer` carries its state from one chunk
  to the next, so a sequence can only be read from the start. Samples
  cannot be shuffled across episodes, and nothing splits the episodes
  across GPUs and workers.
- **No training sample.** Windows of past and future steps, padding at
  the edges of an episode, vectors built from several topics and
  normalization stats are left to the user.
- **Pandas in the loop.** Every value, images included, goes through a
  dataframe before becoming a tensor.

The other way out is exporting to LeRobot with the extractor and training
on the local copy. That copy goes out of date as soon as the data or the
selection changes, and it no longer knows the query it came from.

Physical AI teams train on mixes of their own recordings and public
datasets, change the mix often, and need to know which data a model was
trained on. This RFC turns the pieces Mosaico already has (the queries,
the sync policies, the stats of the LeRobot bridge) into a dataset the
training loop can use directly:

- **No conversion step.** Rate, policies and features are parameters of
  the dataset, not of an export.
- **The dataset is a query.** The selection, quality filters included,
  is the training set, and it is saved with the checkpoint.
- **No new training stack.** Mosaico is a data source for the tools
  people already use: plain PyTorch, Lightning, Accelerate, the Hugging
  Face Trainer and the LeRobot scripts.

## Design

### Overview

```
1. index (once)    client --[topics, fps, policies, window]--> mosaicod
                   client <--[per episode: t0, period, n, valid steps]--

2. block (lazily)  client --do_get(topic, [t_a - delta, t_b], cols)--> mosaicod
                   one request per topic, in parallel

3. sample (client) resample each topic on the grid -> row indices + mask
                   gather the rows into the batch tensors
```

The dataset is map-style: `__len__` is the number of valid steps,
`__getitem__(i)` returns one sample. The framework's samplers do the rest.

### User API

```python
ds = MosaicoDataset(
    client,
    sequences=client.query(QuerySequence().with_user_metadata(...)),
    fps=30,
    features={
        "observation.images.wrist": Topic("/wrist/image/compressed"),
        "observation.state": Concat(
            Topic("/joint_states").position.select(JOINTS),
            Topic("/gripper").width,
        ),
        "action": Concat(
            Topic("/arm_cmd").position.select(JOINTS),
            Topic("/gripper_cmd").width,
        ),
        "task": Metadata("task"),
    },
    policies={"/wrist/image/compressed": SyncAsOf("100ms"), ...},
    delta_timestamps={"action": [i / 30 for i in range(50)]},
    out_of_episode="pad_edge",
)
loader = torch.utils.data.DataLoader(ds, batch_size=64, num_workers=8)
```

A dataset imported with the LeRobot bridge keeps its feature names, so
`features` can be built from its metadata and left out.

### Features

A feature says where a model input comes from. It is a description: no
data is read when it is built.

- `Topic("/joint_states").position` is a `FieldRef(topic, path)`: the
  `position` field of the messages of `/joint_states`.
- `.select(names)` picks elements by name, using the `name` field of the
  message. A ROS `JointState` does not guarantee the order of its joints,
  so selecting by position would mix joints across recordings.
- `Concat(a, b)` puts the values of `a` and `b` side by side at each step:
  7 joint positions and 1 gripper width give an 8-element state.
- `Metadata("task")` takes a value from the sequence metadata, such as
  the instruction of the episode.

Each topic is resampled with its own policy first, then the features are
composed. Sketch:

```python
@dataclass(frozen=True)
class FieldRef:
    topic: str
    path: str
    names: tuple[str, ...] | None = None    # set by .select()

@dataclass(frozen=True)
class Concat:
    parts: tuple[FieldRef, ...]

def resolve(feature, schemas) -> ResolvedFeature:
    """Checks topics and fields against each sequence schema, and returns
    the columns to read, the output shape and the element names."""

def gather(feature, blocks, rows, out):
    """Writes each part into its columns of `out`, using the row indices
    of the resampled topic. `out` is the batch buffer."""
```

`resolve` runs when the dataset is built, on schemas and metadata only.
A missing topic or field fails there, not in the middle of a training.
Features serialize to a plain dict, so they can be saved with a
checkpoint and written in a config file.

### Sample index (`mosaicod`)

A new `do_action`, `build_sample_index`:

- **Request**: sequence locators, the topics with their policy and maximum
  age, `fps`, the window `p` and `f`, and the `out_of_episode` mode.
- **Response**, per sequence: `t0`, `period`, `n` steps and a bitmap of
  the valid steps.

A step is valid when every topic has a value under its policy. With
`out_of_episode="exclude"`, a step is also invalid when its window goes
past the episode. The daemon reads only the timestamp columns.

### Column projection (`mosaicod`)

`TicketTopic` gets an optional `repeated string columns`. `do_get` then
returns only those columns, plus the timestamp. The index uses it to read
timestamps only, the dataset to read only the fields of its features.

### Block reads and resampling (SDK)

- A block of steps `[k_a, k_b)` is read as `[t(k_a - p) - delta,
  t(k_b + f)]` for each topic, where `delta` is the maximum age of the
  topic's policy. The extra steps complete the windows at the edges of the
  block. `delta` replaces the state that `SyncTransformer` carries across
  chunks.
- Resampling reuses the semantics of `SyncHold`, `SyncAsOf` and
  `SyncDrop`, but is stateless, takes the grid from the index, and
  returns row indices and a validity mask instead of values.
- The gather writes the rows straight into the batch buffer, allocated
  in pinned memory. Nulls and padded steps go into the mask. This is the
  only copy between the Arrow block and the GPU.
- Blocks are cached per worker, with a memory limit.

### Out of the episode

When a window goes past the first or the last step, `out_of_episode`
decides:

- `pad_edge` (default): repeat the first or last value, and set the
  `<feature>_is_pad` mask, as LeRobot does;
- `pad_zero`: fill with zeros, and set the mask;
- `exclude`: drop the sample from the index.

NaN is never used as a fill value: it propagates through masked
computations and corrupts gradients.

### Images

Images are returned as encoded bytes (JPEG, PNG). Decoding can be left to the
user, with a helper that decodes on the GPU (`torchvision.io.decode_jpeg`
with `device="cuda"`).

### Normalization stats

LeRobot policies are built with the dataset metadata: features, `fps` and
per-feature stats. `ds.meta` exposes them, computed on the selected
episodes, so `make_policy(cfg, ds_meta=ds.meta)` works unchanged.

## Drawbacks

- **Random access over the network.** Framework samplers pick samples at
  random, so consecutive samples rarely share a block. If the block cache
  does not hide it, we need a block-aware sampler.
- **More load on `mosaicod`.** Training reads more, and more randomly,
  than analysis. Scaling it means more instances behind a load balancer.
- **Images are heavy.** A JPEG per frame weighs far more than a video.
  Training on long clips stays expensive until the video ontology exists.
- **Two alignment paths.** `SyncTransformer` stays for analysis, and the
  training resampling is new code with the same semantics. Shared tests
  must keep them equal.

## Out of Scope

- **The video ontology.** Decoding clips efficiently needs a per-GOP index
  in the store, designed with the ontology. This refers to another RFC,
  currently under validation.
- **Streaming datasets and adapters** for Ray Data or `torchdata.nodes`.
- **Point clouds and other variable-size messages**, which need their own
  collate.

## Open Questions

- **Question:** must every policy have a maximum age? Without one, the
  block margin `delta` has no bound.
  **Proposal:** yes. A topic that needs an unbounded hold gets a
  `do_get` option that also returns the last row before the range.
- **Question:** where does the resampling and gather code live?
  **Proposal:** in the Rust SDK core, exposed to Python. The Python
  dataset is a thin wrapper, and a JAX (Grain) wrapper costs little.
- **Question:** how are the stats of `ds.meta` computed on a selection?
  **Proposal:** aggregate the per-episode stats where they exist (LeRobot
  imports), otherwise compute them with one pass over the selected
  episodes and cache them on the client, keyed by the selection.
- **Question:** what does the dataset do with an episode that misses a
  topic?
  **Proposal:** fail in `resolve`, listing the episodes. An option
  excludes them instead.

## Implementation Questions

- **Question:** what block size, transport batch size and cache size keep
  the GPU busy on a local network and across regions?
  **Proposal:** start from blocks of 2 to 5 seconds and 8 to 16 MB
  batches, and tune them with the benchmark.
- **Question:** is a block-aware sampler needed?
  **Proposal:** add it only if the benchmark shows the cache does not
  hide random access.
- **Question:** does ZSTD in `do_get` beat LZ4 on slow links?
  **Proposal:** measure it, and add it as an option if it does.

## Implementation Parts

1. **Column projection** in `TicketTopic` and `do_get`. No dependencies.
2. **Sample index**: the `build_sample_index` action. Depends on 1.
3. **Features**: `FieldRef`, `Concat`, `select`, `Metadata`, `resolve`
   and their serialization. No dependencies.
4. **Block reads, resampling and gather**, in the SDK core. Depends on 1
   and 3.
5. **`MosaicoDataset`**: the map-style dataset, `out_of_episode`, the
   GPU image decoding helper, and `ds.meta` with the stats. Depends on 2
   and 4.
