# Adding a model

A model is two things. Nothing in `src/` changes.

```
models/manifests/<id>.yaml        what the model is, what it needs, what it accepts
models/adaptors/<id_with_underscores>/
    adapter.py                    ModelAdapter subclass: load / infer / unload
    preprocessing.py              request -> model inputs
    postprocessing.py             raw model output -> standard response
    requirements.txt              the model's dependencies (pinned)
    Dockerfile                    its isolated environment
```

`models/custom/<id>/` holds site-specific models with `manifest.yaml` next to the
adapter; `models/custom/echo/` is the smallest working example.

**Weights are never stored under `models/`.** The manifest says where they live
(`huggingface`, `url`, `s3`, or `local` for a NAS path) and `fm-serve download`
puts them in `weights_dir/<id>/<weight name>/`.

## Manifest

Schema: `src/fm_serve/manifest.py` (unknown keys are rejected). `fm-serve validate` checks every manifest.

```yaml
schema_version: 1
id: my-model                      # lowercase, [a-z0-9._-]
name: My Model
category: cell_embedding          # perturbation | cell_embedding | drug_response | pathology | protein | other
description: One or two sentences an agent can use to decide whether to call it.
license: apache-2.0
source: {homepage: ..., paper: ..., code: ...}

adapter:
  path: models/adaptors/my_model
  entrypoint: adapter:MyModelAdapter

runtime:
  python: "3.11"
  dockerfile: models/adaptors/my_model/Dockerfile
  requirements: models/adaptors/my_model/requirements.txt
  pip_args: []                    # extra args for the venv install (process backend)
  env: {}
  startup_timeout_s: 900          # weights load included
  request_timeout_s: 3600
  idle_ttl_s: 600                 # unload after this long idle

resources:
  gpu: {count: 1, memory_mb: 8000}   # peak, measured; the scheduler places by this number
  cpu: 4
  memory_mb: 16000

weights:
  - name: main                    # adapter reads it with self.ctx.weight("main")
    source: huggingface
    repo_id: org/repo
    revision: <commit sha>        # pin it
    allow_patterns: ["model.safetensors", "config.json"]
    gated: false
  - name: data
    source: url
    url: https://...
    extract: true                 # unpack zip / tar

params: {}                        # load-time parameters -> self.ctx.params

tasks:
  embed:
    description: ...
    input:  {format: h5ad, fields: {h5ad_path: {type: path, required: true}}}
    output: {format: npy,  fields: {embeddings: "n_cells x 512 float32"}}
    params: {batch_size: {type: int, default: 64}}

# optional: several sizes / checkpoints of one model
default_variant: small
variants:
  small: {weights: [...], resources: {...}, params: {...}}   # each key replaces the top-level one
  # a variant may also restrict what it serves:  tasks: [embed]
```

## Adapter contract

`src/fm_serve/adaptors/base.py`. The worker calls `load()` once, then `run()` per
request, which is `preprocess -> infer -> postprocess`.

Rules that keep adapters interchangeable:

- **Load once.** The model stays in memory between requests; `infer` must not reload it.
- **No downloads in the adapter.** Everything fetched from the network is declared under
  `weights:`. With the docker backend the weights are mounted read-only; if a library
  insists on writing next to its data, copy or symlink into `self.ctx.work_dir`
  (writable, per model, survives restarts).
- **Large data by path.** Inputs arrive as absolute paths (`h5ad_path`, `image_paths`);
  outputs are written under `request.output_dir` and returned as `Artifact`s.
  `fm_serve.adaptors.io.save_matrix` writes `<name>.npy` + `<name>.index.json` (row/column labels).
  Keep `outputs` (inline JSON) small: counts, dimensions, top-k summaries.
- **Bad input is `InvalidInput`** (HTTP 422) with a message that says what to fix; anything
  else is a model failure (500).
- **Task names are shared across models**: `embed`, `predict_perturbation`.
- The sandbox contains only the standard library, `fm_serve.adaptors`, and your requirements.

## Try it

```bash
fm-serve validate
fm-serve download my-model          # weights -> weights_dir
fm-serve build my-model             # docker image, or venv with backend=process
fm-serve run my-model embed -i h5ad_path=/abs/path/cells.h5ad -p batch_size=32
```

`fm-serve run` loads the model, runs one request, unloads it and prints the response,
including `metrics.gpu_peak_mb` - use that number for `resources.gpu.memory_mb`.
