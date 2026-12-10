# Rebuilding the AVE media cache

The public code was reorganized from the research implementation and smoke-tested
on a subset. The legacy profile and this media recipe address verified differences;
they are not a full reproduction or a verified reference checkpoint.

Install the preprocessing dependencies separately from training:

```bash
pip install -r requirements-preprocess.txt
python scripts/preprocess_ave.py --video-dir /path/to/ave/mp4s --annotation-root /path/to/csv/AVE --output-dir /path/to/new-ave-cache
```

Use the released headerless `pretrain.csv`, `pretrain_test.csv`, `fewshot.csv`
and `fewshot_test.csv` in the same annotation directory. The script reads the
first column of all four CSVs and normally expects an MP4 named `<clip_id>.mp4`.
If your source names differ, supply `--video-map map.csv` with header
`clip_id,relative_mp4_path` and paths relative to the video directory. Do not
trim the clip ID in the annotation. For a quick check, pass `--clip-id ID` once
or repeatedly. Use a new output directory; the script does not overwrite an
existing cache. For training, use `--visual-dir OUTPUT/rgb_frames` and
`--audio-dir OUTPUT/audio_files`.

- Video: OpenCV decodes frames in sequence, without an FPS override or a
  timestamp filter. Full frames are resized directly to 224×224 with
  `INTER_CUBIC`, then encoded at JPEG quality 95. The model loader selects eight
  evenly indexed frames from the cache; do not preselect eight frames.
  The legacy profile follows the original filesystem enumeration order, so
  use the same archived cache and verify frame order if moving it. Keep only
  image frames in each clip directory. The release profile sorts file names.
  AVE training rejects non-square input with a clip-level diagnostic instead of
  allowing a batch stack failure.
- Audio: MoviePy 1.0.3 decodes the MP4 audio track as 44.1 kHz stereo signed
  16-bit PCM, without additional trimming or alignment. The loader selects
  channel one (left) and resamples to 16 kHz if needed. Keep preprocessing
  independent of the model loader rather than storing downmixed 16 kHz WAVs.
- Check `manifest.json` for decoded frame counts and audio sample counts. The
  generation recipe matched sampled archived JPEGs and PCM samples; two of
  24 audited archived clips held fewer frames than their MP4s. This script
  decodes to the end of the readable stream and does not guess historical
  truncation points. The checked Linux reference used OpenCV 4.11, MoviePy
  1.0.3, and imageio-ffmpeg 0.5.1 (bundled FFmpeg 4.2.2-static on that host).
  Use that Linux setup when exact matching is important. Binary builds on
  other platforms can differ; the manifest records the actual FFmpeg version.
  With a different FFmpeg build, even decoded audio lengths can change.
  MoviePy's `FFMPEG_BINARY` environment variable can select a known local binary.

## Training profiles

Both runners default to `--training-profile legacy` for AVE: Adam at a default
learning rate of 0.001, with cosine annealing advanced **after each optimizer
batch** (`T_max=30`, `eta_min=0.0005`). The source runner follows the legacy
learning-rate scaling of weight decay. The target runner uses the legacy
Python class and pandas/NumPy support sampling algorithms and records support
clip IDs in its result JSON. Those algorithms do not establish the exact
episodes of the paper run; the seed, library versions, original command and
media can all matter. The alternate `--training-profile release` retains the
previous fixed 0.0001 default and NumPy Generator sampler; it remains the default
for other datasets. Neither profile changes the query-set reporting convention:
each session reports its maximum query accuracy across epochs. Query labels do
not enter training gradients, but this is not a held-out checkpoint-selection
estimate.

### Default-learning-rate AVE reproduction recipe

Use seed 42 and the legacy concat3 architecture for both stages. Source
pretraining starts from the ImageNet ViT and CLIP assets, uses batch size 8
and runs 30 epochs without early stopping. Both runners default to 16; pass
`--batch-size 8` explicitly for the reference source run, which hit the GPU
memory limit at batch size 16. Keep the checkpoint with the
highest source validation accuracy (earliest on a tie). In target training,
load that checkpoint, replace only the final classifier, and use batch size
16, 5-way 1-shot, 5 class draws x 5 support draws and 30 epochs per session.
Use zero audio delay, no caption shuffling and no gate overrides. Report
the mean of the best query accuracies per session.

The reference target run used an RTX A6000 and PyTorch 2.0.1 with CUDA
11.8 (torchvision 0.15.2, torchaudio 2.0.2, timm 0.9.7,
transformers 4.25.1, NumPy 1.24.4, pandas 1.5.0). Matching the recipe
does not by itself guarantee identical scores.

### Source checkpoint compatibility

The AVE legacy source profile defaults to `--late-fusion concat3`: the classifier
receives pooled audio, visual, and text features, in that order. The release
source profile retains `concat2` (audio and visual only). Either source mode
can be selected explicitly.

The target runner defaults to `--late-fusion auto` and infers the head from the
checkpoint's hidden classifier width and token width. For 768-dimensional
embeddings, these widths are 2304 for `concat3` and 1536 for `concat2`.
An explicit incompatible mode is rejected. In both modes target initialization
loads all shared tensors strictly, including the hidden classifier, and keeps
only the new N-way output layer. Loading an archived checkpoint verifies
compatibility; it does not establish that the checkpoint is the paper run.

### What the legacy training profile preserves

The legacy profile uses the original Mode 6 distance and loss operation order,
including the zero-coefficient branch on equal modality confidence. It refreshes
class prototypes under no gradient from the original shuffled training loader,
uses the original loader defaults (source train/validation 16/8 workers, target
train/query 4/4), and applies the original per-epoch accuracy rounding before
choosing the best epoch. Legacy target summary spread is computed across the
class-round means, as in the original CLI; episode standard deviation is
recorded separately. For source pretraining, the validation loader also
shuffles and the best checkpoint is saved only on strict improvement.

These settings align training logic, not necessarily every numerical result:
use the same ViT/CLIP assets, media and enumeration, dependency versions, and
seed. GPU kernels and the unpublished historical run configuration can still
differ. The release profile retains the vectorized P-PR, sorted frame order,
separate prototype loader, and unrounded reporting.
