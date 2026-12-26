## Audio VAE + latent generative models

A uv workspace with three packages:

| package | contents | depends on |
|---|---|---|
| [`common`](packages/common) | mel front-end, vocoder wrapper, filelists, mel dataset, training loop, loggers, shared hydra config groups (`trainer`, `optimizer`, `logger`, `paths`, `hydra`, `vocoder`) | – |
| [`vae`](packages/vae) | mel VAE, latent statistics, latent cache, `load_pretrained` | `common` |
| [`gen`](packages/gen) | text-conditioned generative models in the VAE latent space (flow matching, energy matching) | `common`, `vae` |

`gen` only uses the VAE through `vae.load_pretrained(ckpt)` and the latent cache (`vae.latents`),
so the VAE stays usable on its own.

```bash
uv sync                       # all packages, editable (Mac / CPU)
uv sync --extra cu126         # NVIDIA Pascal, e.g. P40 (compute capability 6.x)
uv sync --extra cu128         # NVIDIA Volta and newer
uv sync --extra rocm          # AMD
```

On a GPU machine pass the same extra to every `uv run` (e.g. `uv run --extra cu126 gen-train ...`)
or use `uv run --no-sync`; a bare `uv run` re-syncs to the default PyPI torch, which only runs
on compute capability 7.5+. The `*.submit` scripts pick the extra from the node's GPU.

### 1. VAE

```bash
uv run vae-train experiment=vae_be
uv run vae-train experiment=vae_be ckpt_path=logs/train_vae/vae_be/runs/<date>/checkpoints/last.pt   # continue
```

Then fit the per-channel latent statistics (required by everything downstream; `train.submit`
does this automatically):

```bash
uv run vae-latent-stats --ckpt logs/train_vae/vae_be/runs/<date>/checkpoints/best.pt
```

### 2. Latent cache (optional; `gen-train` builds it on first use)

```bash
uv run vae-encode-latents --ckpt logs/train_vae/vae_be/runs/<date>/checkpoints/best.pt \
    --filelists data/filelists/be/train.txt data/filelists/be/val.txt --check 20
```

Writes `data/cache/latents/<vae run>_<ckpt>_step<k>/`: one `(2, C, L)` `.npy` per utterance
(normalised posterior mean and log-variance) and `meta.json`. `--check` decodes cached latents
and reports the reconstruction L1, which should match the VAE's `val/recon`.

### 3. Text-conditioned flow matching

```bash
uv run gen-train experiment=fm_be                                  # char encoder, trained from scratch
uv run gen-train experiment=fm_be model/text_encoder=byt5          # frozen ByT5-small + adapter
uv run gen-train experiment=fm_be vae_ckpt=<path/to/vae/best.pt>   # another VAE
```

Cluster: `sbatch train_gen.submit` (`VAE_CKPT=<path>` to override the VAE).

Model: text encoder → cross-attention into a transformer over latent frames (time via adaLN-zero),
plus a total-length predictor. No monotonic alignment, since the Standard German text and the
Bernese speech differ in word order and vocabulary. Validation logs `val/fm` (flow loss at fixed
noise), `val/dur_abs_err_s` (length error in seconds), mels and audio of generated samples.

### 4. Text-conditioned energy matching

```bash
uv run gen-train experiment=em_be                      # phase 1 (OT) to step 90k, then phase 2 (OT + CD)
uv run gen-train experiment=em_be model.cd_weight=0    # phase 1 only
```

Cluster: `EXP_NAME=em_be sbatch train_gen.submit`.

Same text encoder, length predictor and transformer as flow matching, but time-independent and
with a scalar head: `V(z; text)` is the sum of per-frame outputs, and samples follow
`dz/dτ = -∇V` (Balcerak et al., "Energy Matching"; the recipe of the generative-modeling
notebook 11).
- **Phase 1:** regress `∇V(z_t)` onto `z_0 - z_1` on minibatch-OT pairs. The loss is a function
  of a gradient, so steps cost about 1.5× a flow-matching step, and attention runs on the math
  kernel.
- **Phase 2 (`model.cd_start_step`):** add contrastive divergence with Langevin negatives under
  the same text, on `model.neg_batch` utterances per batch. It is about 4–5× slower per step
  than phase 1, so keep it short.

Validation logs `val/ot` plus `val/v_data` / `val/v_noise` (energy per frame of data and of
noise; after phase 2 the data should sit clearly lower). The default sampler (`sampling/em.yaml`)
integrates the ODE up to `τ* = 1`, which is all a phase-1 model supports. After phase 2, also
try the Langevin tail: `--sampling tau_s=2.0 --sampling eps_max=0.02`.

### Synthesis (both models)

```bash
uv run gen-synthesize --ckpt logs/train_gen/fm_be/runs/<date>/checkpoints/best.pt \
    --text "Guten Morgen, wie geht es Ihnen?" --out synth/
uv run gen-synthesize --ckpt ... --filelist data/filelists/be/val.txt --limit 10 --guidance-scale 3 --out synth/
uv run gen-synthesize --ckpt logs/train_gen/em_be/runs/<date>/checkpoints/best.pt \
    --text "..." --sampling tau_s=2.0 --sampling eps_max=0.02 --out synth/
```

Sampler defaults come from the run's `sampling` config; `--sampling KEY=VALUE` overrides them
(`n_steps`, `method` for flow matching; `dt`, `tau_s`, `eps_max` for energy matching).

## Multi-speaker training on STT4SG-350

`vae_stt4sg` and `fm_stt4sg` train on 203 speakers from 7 dialect regions (156k clips, 215 h). The
generator is conditioned on the text only: voice and dialect come from the noise. It is the first
step towards dialect steering with classifier-free guidance, where it serves as the unconditional
branch. The VAE has to be retrained as well, since `vae_be` has only heard one speaker.

**Data.** `$STT4SG_DIR` (default `data/stt4sg-350_v2-1`, can be set in `.env`) must contain
`audio_24k.h5` and `splits/speakers_v2/{train,valid,test}.tsv` (not in git, copy them over). The
vocoder needs 24 kHz mels, so a 16 kHz file does not work. Pack the audio from the release's
`clips__*.tar` and tsv files in the same folder (~60 GB, nothing is extracted):

```bash
sbatch scripts/pack_stt4sg_h5.submit data/stt4sg-350_v2-1
```

**Training.** Both submit scripts first run `prepare-stt4sg`, which writes `data/filelists/stt4sg/`
and `data/stt4sg_speaker_embedding.pt` if they are missing. With a fixed `RUN_DIR`, resubmitting
the same command resumes from `last.pt`:

```bash
RUN_DIR=logs/train_vae/vae_stt4sg/runs/stt4sg_v1 EXP_NAME=vae_stt4sg sbatch train.submit
RUN_DIR=logs/train_gen/fm_stt4sg/runs/stt4sg_v1 EXP_NAME=fm_stt4sg \
    VAE_CKPT=logs/train_vae/vae_stt4sg/runs/stt4sg_v1/checkpoints/best.pt \
    sbatch --dependency=afterok:<vae job id> train_gen.submit
```

Append `model/text_encoder=byt5` to the second command for the ByT5 encoder. The latents are cached
as one HDF5 file per filelist, keyed by the VAE's run directory name, so give a retrained VAE a new one.

**Validation and test** speakers are held out (56 each); `val.txt` and `test.txt` hold 8 clips of
each. `data/filelists/stt4sg/speakers.csv` maps the filelists' speaker ids to dialect region,
canton, zip code, gender and age. No model reads it.

**Vocoder.** It needs a speaker embedding, and an unconditional sample has no known speaker, so the
mean over the training speakers is used.

## Dialect steering (`fm_stt4sg_dialect`)

Fine-tunes `fm_stt4sg` with a **continuous dialect vector** as a second, droppable condition, and steers with
classifier-free guidance:

    v = v(∅, ∅) + guidance_scale [v(text, ∅) - v(∅, ∅)] + dialect_scale [v(text, d) - v(text, ∅)]

The vector `d` has one centred score per dialect region: how well a voice fits the region's Gaussian over Whisper
layer-24 embeddings (maloney, notebook 15). In training it is the mean over 10 random *other* clips of the speaker,
new ones every time, scored by Gaussians fitted without that speaker. Labels are only used to fit the Gaussians; the
model never sees them. `d` goes through a small zero-initialised MLP into the time embedding, so fine-tuning starts
exactly at the unconditional model.

**0. Dialect vectors.** In maloney, `uv run python scripts/export_dialect_vectors.py data/stt4sg-350_v2-1` writes
`dialect_vectors.h5` (41 MB, seconds, no GPU). Put it next to `audio_24k.h5` in `$STT4SG_DIR`.

**1. Does the dialect survive VAE and vocoder?** Scores the held-out speakers before and after:

```bash
uv run gen-score-dialect --vae-ckpt logs/train_vae/vae_stt4sg/runs/stt4sg_v1/checkpoints/best.pt
```

If the accuracy drops a lot, steering the generator cannot work; improve the VAE or the vocoder's speaker embedding first.

**2. Fine-tune** from the finished unconditional run, with the same VAE:

```bash
RUN_DIR=logs/train_gen/fm_stt4sg_dialect/runs/dialect_v1 EXP_NAME=fm_stt4sg_dialect \
    VAE_CKPT=logs/train_vae/vae_stt4sg/runs/stt4sg_v1/checkpoints/best.pt \
    INIT_CKPT=logs/train_gen/fm_stt4sg/runs/stt4sg_v1/checkpoints/best.pt sbatch train_gen.submit
```

Watch `val/fm` against `val/fm_no_dialect` (the gap is what the vector tells the model about held-out speakers) and
listen to `audio/dialect_<region>`: one sentence, the same noise, every region.

**3. Steer.** `--dialect` takes a region, a blend, or the seven numbers; a region stands for the mean vector of its
training speakers, `--dialect-sample` draws from the Gaussian around it instead:

```bash
CKPT=logs/train_gen/fm_stt4sg_dialect/runs/dialect_v1/checkpoints/best.pt
uv run gen-synthesize --ckpt $CKPT --text "Guten Morgen, wie geht es Ihnen?" --n-samples 8 \
    --dialect all --dialect none --dialect-scale 2 --out synth/scale2
uv run gen-synthesize --ckpt $CKPT --text "..." --dialect "Bern=0.5,Wallis=0.5" --out synth/blend
uv run gen-score-dialect --wavs synth/scale2
```

The score comes from the same Gaussians as the vectors: it shows that the steering works, not that a listener would
recognise the dialect. Also check by ear that the same vector with other noise gives other voices; with 29 training
speakers per region the vector could act as a speaker id.
