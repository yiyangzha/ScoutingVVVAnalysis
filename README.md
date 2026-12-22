# ScoutingVVVAnalysis: Scouting VVV analysis on coffea

This is a port of the CMS Run-3 scouting VVV search from the ScoutingVVVTools legacy chain to the
coffea 2026.9 stack (awkward, correctionlib, hist, XGBoost). The legacy chain is ScoutingVVVTools
(`CMSSW_16_1_0_pre4/src/ScoutingVVVTools`, git 421d4d7), made of `convert_branch.C`, its JSON
expression engine, the Python BDT and the `combine.C` scripts.

The legacy chain stays the reference: every ported stage is checked against legacy outputs, event
by event where possible. Intended differences are listed as decisions rather than absorbed into
tolerances.

- `specification.md`: what the analysis does (samples, objects, categories, corrections,
  classifier, statistics).
- `DEVELOPMENT_PLAN.md`: phases, status and the dated decisions.

## Installation

The environment is managed with [pixi](https://pixi.sh). Everything is pinned in `pixi.toml` and
`pixi.lock`: Python 3.13, coffea 2026.9, XRootD 5.9.2, XGBoost and the rest.

```bash
git clone https://github.com/JanFSchulte/ScoutingVVVAnalysis.git
cd ScoutingVVVAnalysis
pixi install           # creates .pixi/ in the checkout
pixi run test          # unit tests (pytest -q tests)
pixi run vvv --help    # command line
```

Requirements:

- linux-64 (the only platform in the lock file).
- For remote reads, a CMS VOMS proxy stored where the workers can read it:

  ```bash
  export X509_USER_PROXY=/work/users/$USER/x509up    # not /tmp: workers cannot see it
  voms-proxy-init -voms cms -valid 192:00
  ```

- For classifier training, a GPU. On the Purdue AF, training is submitted to the AF Ray cluster
  from a session without a GPU (see [Training](#training)). That uses the AF global environment
  (`/work/pixi/global`, which has Ray and a CUDA build of XGBoost) and not this project's
  environment.

### On the Purdue Analysis Facility

- **Location.** Check out under `/work/users/$USER/` or `/depot/cms/...` so that Dask Gateway
  workers can read the environment. pixi refuses project commands under `/home`.
- **Dask Gateway.** Create the cluster with `pixi_project=<checkout>` and the environment
  variables `X509_USER_PROXY=/work/users/$USER/x509up` and
  `X509_CERT_DIR=/cvmfs/cms.cern.ch/grid/etc/grid-security/certificates`. Without the CA
  directory every read from a non-Purdue site fails as "Operation expired".
- **Private checkouts.** If the checkout is in a directory that is not world-readable (e.g.
  `/depot/cms/private/...`), mirror it to `/work` with `scripts/sync_work_mirror.sh` and point
  `pixi_project` at the mirror. Do not re-sync the mirror while a production is running.

### Storage locations in configs

Configs refer to storage through `${VVV_WORK}` (default `/work/users/<user>/vvv`), `${VVV_DEPOT}`
(`/depot/cms/users/<user>/VVV`), `${VVV_CMSSW}` (`<repo>/../CMSSW_16_1_0_pre4/src`) and
`${VVV_LEGACY}` (`${VVV_CMSSW}/ScoutingVVVTools`); `vvv.paths.load_config` expands them, and an
environment variable of the same name overrides a default. Ray training jobs get the resolved values.

### Data shipped in the repository

- `data/samples.yaml`: the sample catalogue (names, DAS paths, cross sections, groups), imported
  from the legacy `sample.json`.
- `data/filelists/`: per-sample file lists, from the legacy conversion snapshots.
- `data/corrections/`, `data/pileup/`, `data/lumi/`: JEC/JER/JMS/JMR payloads, pileup profiles
  and the golden JSON / luminosity inputs. `data/corrections/cat/JME/<campaign>/<date>/` holds copies
  of dated releases of the CAT JME payloads (`/cvmfs/cms-griddata.cern.ch/cat/metadata/JME/`, with
  their `changes.md`): the Summer24 JER (`jet_jerc`, `fatJet_jerc`) and jet veto map of
  2026-07-16, the JER smearing tool of 2026-09-18 and the 2024 scouting jet ID of 2026-09-15. The
  CVMFS `latest` links move with new releases; these copies keep the results reproducible.
- `metadata/<sample>.json`: sums of weights, theory-weight sums and pileup profiles, keyed by a
  file-list hash. `vvv metadata` regenerates them.

The commands `vvv import-samples` and `vvv import-filelists`, the `sync_*.py` scripts and the
"legacy" modes of the SR and QCD tools read the legacy checkout, expected at
`../CMSSW_16_1_0_pre4/src/ScoutingVVVTools`. The analysis itself does not need that checkout.

The training configs (`configs/training/*.json`) contain absolute skim and model paths of the
current production; regenerate them with `scripts/make_training_config.py` for other locations.

## Running

### Metadata and the analysis pass

```bash
pixi run vvv metadata www            # sums of weights, theory sums, pileup profile -> metadata/www.json
pixi run vvv run www \
    --model-dir boosted3=<k-fold training dir> \
    --signal-regions boosted3=<signal_region.csv> \
    --skim-dir /work/users/$USER/vvv/skims
```

`vvv run` makes one pass per sample. It applies the jet corrections (including rho recovery),
builds the five categories for the nominal jets and the eight jet variations, computes the
classifier inputs, weights and weight variations, and, for categories with a model, the K-fold
scores, signal-region assignment and mass-fit histograms:

- `mass[dataset, category, region, syst, mass]`: syst = nominal, jet variations, pileup up/down.
- `LHEScaleWeight`, `LHEPdfWeight`, `LHEPdfWeightAlphaS`, `PSWeight`
  `[dataset, category, region, member, mass]`: members normalised to their generator-level sums.
- `mass_smooth[dataset, category, factor, region, mass]`: nominal MC in each SR box loosened by
  `--smooth-factor` (default 2, the legacy `smooth_templates` value) and outside the other boxes,
  for the smoothed mass-fit templates.
- `cutflow`, `rho_failures`, `rho_consensus`, and the provenance `lumi_fb`, `signal_regions`
  (CSV path and SHA-256 per category) and `models`.

Region 0 is outside every SR box and region i the SR with bin_index i; every filled event passed the
category thresholds except the msoftdrop_1 window.

Options:

- **Luminosity.** MC is normalised to `--lumi` (default 255.8 fb^-1, the projection target).
- **Blinding.** Data in an SR box inside the 50-150 GeV mass window is dropped unless `--unblind`.
- **Dask.** `--gateway` runs on the user's Dask Gateway cluster.
- **Redirector.** The default `--redirector auto` reads `/store/user/jschulte/` from Purdue EOS
  and every other file through `root://cms-xrd-global.cern.ch/`, as the legacy conversion does.
  `--redirector /eos/purdue` reads through the session mount, for local tests only.
- **Test runs.** `--max-files N` limits a test run. `--maxchunks` alone still preprocesses every
  file of the sample.

### Skims

All of data_2024 skimmed in full would be about 600 GB, so there are two reduced data skims:

- **Fit-region skim (~107 GB).** `--skim-cut configs/training/<config>.json` keeps only the
  events that can reach a mass-fit histogram: each category's thresholds except the msoftdrop_1
  window, with msoftdrop_1 inside the mass axis (20-250 GeV). With `--model-dir`, the skim also
  stores the out-of-fold `proba_<class>` columns.
- **Plot skim (~15 GB).** `--every-nth-file 40` without the cut, for data/MC plots.

Both are staged on /work and merged onto /depot while the run is going (`scripts/drain_skims.py`).
`drain_skims.py --check` compares the rows with the cutflow and looks for duplicate events.
Changing the thresholds or the fit range requires a re-skim.

### ttbar control region and JMS/JMR fit

```bash
pixi run vvv ttbar-cr ttbar_semilep ... data_2024 --skim-dir /work/users/$USER/vvv/skims_ttbar_cr
pixi run python scripts/fit_jms_jmr.py configs/jms_jmr.json \
    --skim-dir /work/users/$USER/vvv/skims_ttbar_cr --output-dir <dir> --plots
```

`vvv ttbar-cr` is the port of the legacy `convert_ttbar_cr` conversion (tree `ttbar_cr`). It
applies the SingleMuon trigger, the golden JSON for data, and the analysis jet treatment (lepton
subtraction, JEC, rho recovery, JER, Type-1 MET, jet veto map) without JMS/JMR. The collections are:

- `ak8`: all AK8 jets, pT-sorted;
- `ak4`: analysis jet ID and deltaR(ak8) > 0.8;
- `mu_vtx`: muons with pT > 10 GeV, |eta| < 2.4, deltaR(ak8) > 0.8;
- `probe`: AK8 jets with |eta| < 2.4 and |dphi(mu_vtx[0])| > 1.5708.

The tree requires >= 1 of each of mu_vtx, ak4 and ak8, in events kept by the jet veto map. The
JMS/JMR values in `data/corrections/jms_jmr_results.json` (2026-11-23: JMS 1.057 +- 0.028,
JMR 0.887 +- 0.297) are fitted with this CR definition, including the lepton subtraction, the new
JER and the jet veto map (see [Event and jet treatment](#event-and-jet-treatment)). The output
per sample is a pickle with the
cutflow, the pass/fail probe-mass histogram of the fit and the CR control distributions. These
are filled for the events that pass the fit selection of `configs/jms_jmr.json`, split by the probe
W tag. With `--skim-dir`, the whole `ttbar_cr` tree (legacy branch names, `weight`, pileup ratios)
is also written to Parquet, so a changed fit selection needs no new pass over the NanoAOD.
`--jet-variations` adds JES/JER up/down to the histograms. `--batch-files N` writes one
resumable pickle per batch of files. `--batches START:STOP` (with `--batch-files`) processes only
the batches START <= i < STOP of that list (STOP is clipped to the number of batches), so the
batches of one sample can run in parallel, e.g. as a Slurm job array of 10 batches per task:

```bash
#SBATCH --array=0-39
S=$((SLURM_ARRAY_TASK_ID * 10))
pixi run vvv ttbar-cr ttbar_semilep --batch-files 20 --batches $S:$((S + 10)) \
    --output-dir /work/users/$USER/vvv/ttbar_cr --skim-dir /work/users/$USER/vvv/skims_ttbar_cr
```

The batch boundaries and output names (`<sample>/b<N>_<i>.pkl`) do not depend on `--batches`.

`scripts/fit_jms_jmr.py` is the port of `jms_jmr_fit.py`. It fits a Gaussian plus exponential to the
W peak (50-120 GeV, 17 bins) of the pass region, for data and MC, and writes
`jms_jmr_results.json` in the format `corrections/jets.py` reads (JMS = mu_data/mu_MC, JMR =
sigma_data/sigma_MC). Its inputs are the skims, the pickles (`--hists`, fixed to the processor's
fit selection), or legacy `convert_ttbar_cr` trees (`--legacy-root`, with the legacy weights, for
closure). The fit never writes `data/corrections/`; adopting a new fit means copying the file there
by hand.

### Trigger efficiencies

```bash
pixi run vvv trigger-efficiency www wwz wzz zzz <VH samples> --output-dir <dir>   # MC: passed / all
pixi run vvv trigger-efficiency data_2024 --reference DST_PFScouting_ZeroBias --output-dir <dir>
pixi run python scripts/plot_trigger_efficiency.py <dir> --training-config configs/training/baseline.json \
    --output-dir <plots>
```

`vvv trigger-efficiency` (`processors/trigger_efficiency.py`) fills, after the preselection
without its trigger requirement and the jet veto map, for the preselection and each category
(without its trigger requirement), the events and those firing JetHT, SingleMuon, JetHT or
SingleMuon, DoubleMuon, DoubleEG and SinglePhotonEB, versus the selected-AK8 HT and the leading
muon / electron pT and eta. MC counts every event (efficiency = passed / all, MC weights); data
counts the events of the reference path. The plotting script merges the samples of each signal
class (VVV, VH) and draws data with its data/MC ratio. The data efficiency with the scouting
ZeroBias reference needs a production that keeps ZeroBias events: the current data keep only
JetHT or SingleMuon events (ZeroBias fires for 1 in ~1e5 stored events). No scale factors are
applied yet.

### Training

The classifiers are k-fold, mass-decorrelated multiclass BDTs, a port of the legacy
`selections/BDT/train.py`. They train on the AF Ray cluster, one GPU task per (category, fold).

```bash
# 1. Training config from the legacy production k-fold configs, with the legacy budgets
#    (--class-scale QCD=2 decorrelated worse, see DEVELOPMENT_PLAN.md)
pixi run python scripts/make_training_config.py configs/training/legacy_budget.json \
    --skim-dir /depot/cms/users/$USER/VVV/skims --output-dir /work/users/$USER/vvv/models/legacy_budget
# 2. Training skims: nominal only, each (sample, category) prescaled to keep 1.5x what the
#    training config draws from it
pixi run python scripts/make_skim_prescales.py configs/skim_prescales.json
pixi run vvv metadata <samples...> --gateway
pixi run vvv run <samples...> --gateway --skim-dir /work/users/$USER/vvv/skims \
    --skim-prescale configs/skim_prescales.json
# 2b. One file per chunk is ~200k files and ~100 GB, over the /work quota: merge them onto /depot
pixi run python scripts/compact_skims.py /work/users/$USER/vvv/skims /depot/cms/users/$USER/VVV/skims --remove-source
# 3. Submit (resubmitting the same config resumes; finished folds are skipped)
/work/pixi/global/.pixi/envs/default/bin/python scripts/submit_training.py configs/training/legacy_budget.json --workers 8
/work/pixi/global/.pixi/envs/default/bin/python scripts/submit_training.py --logs <job id>
```

Models land in the legacy layout: `<output_dir>/<category>/fold<r>/<category>_model.json`,
`branch.json`, `selection.json`, plus `training_log.json`. `vvv run --model-dir
<category>=<output_dir>` uses them directly. Events are assigned to folds by `event % 5`, for MC
and data alike.

Every fold ends with the legacy diagnostic plots (`src/vvv/ml/plots.py`): ROCs, score
distributions, importances, decorrelation diagnostics, loss curves and `plot_summary.json` (AUCs
and score/mass correlations). `scripts/plot_training.py` remakes them on CPU.

What follows legacy exactly:

- features, thresholds and preprocessing;
- the weight chain (sample normalisation, sign-preserving |w|, class balancing after cuts, cap
  at 20 x the class mean);
- the stage-1 learning-rate schedule and early stopping;
- the stage-2 smooth Cramer-von Mises penalty on all six class log-odds against msoftdrop_1,
  log(sphere_mass) and mass_fraction_1 for QCD, with its decor_scale calibration.

Deliberate differences:

- folds by event number instead of contiguous entry blocks;
- random instead of contiguous per-sample subsampling;
- GPU `hist` tree building (legacy XGBoost 1.7.5 ignored `device="cuda"` and ran on CPU);
- low-HT QCD (HT < 200 GeV) is not used: it reaches the selection only through pileup.

### Signal-region optimisation and QCD estimate

```bash
# SR boxes: beam search + branch-and-bound over the 6 class probabilities, Asimov Z with sigma_B
pixi run python scripts/optimise_signal_regions.py configs/signal_regions/boosted3.json \
    --skim-dir /depot/cms/users/$USER/VVV/skims_mc_fit --training-config configs/training/legacy_budget.json \
    --category boosted3 --deterministic --output-dir <dir>
# QCD mass-fit inputs: fail/SR mass templates, TF_MC fit, sideband transfer factors -> qcd_abcd_yields.root
pixi run python scripts/estimate_qcd.py <config> --output-dir <dir> [--plots]
```

Both tools also have a legacy mode, which reads the legacy BDT outputs or histograms and was used
for the closure tests below. `estimate_qcd.py` takes its events from the legacy score cache, the
fit-region skims (`--skim-dir`) or the `vvv run` histograms (`--hists`, see below).

### Datacards and Combine

`scripts/write_datacards.py CONFIG [--run]` writes the `combine.C` cards and shape files from the
same `config.json` (per-channel `qcd_abcd_yields.root` and the six `*_syst_yields.json`), and
`scripts/run_combine.py <output_dir>/datacards.json` runs `combine.C`'s Combine commands
(significance, AsymptoticLimits; with data the masked background-only and post-fit results).
`scripts/sync_datacards.py configs/datacards_sync.json` checks them card for card against
`combine.C`, after removing from the `combine.C` cards the rows the Python cards deliberately omit
(`DELIBERATE_LEGACY_ROWS`).

Differences from `combine.C`:

- **Cross sections.** `xsec_<process>` lnN rows are written for the background processes only, in
  every scenario scope; the signal process is scaled by r, which absorbs its cross section
  (`combine.C` also writes `xsec_signal`). The theory acceptance rows are unchanged.
- **Luminosity check.** `estimate_qcd.py` records the luminosity of the MC normalisation
  (`massfit/settings/mc_lumi`) and, with data, the data's (`massfit/settings/data_lumi`). A channel
  with data must have both, equal to 1e-6 relative, or the writer stops (re-run `estimate_qcd.py`);
  `datacards.json` lists them per channel. `scripts/fitcheck_massfit.py SPEC` drives `combine.C` itself for quick expected
sensitivity comparisons of input variants (e.g. `configs/fitcheck/baseline.json`).

### Systematic uncertainties and the combine.C inputs

One `vvv run` pass over all MC with every category's model and SR CSV gives both the mass-fit inputs
and the six `*_syst_yields.json` files the legacy `combine.C` reads (`theory_syst_json`,
`pileup_syst_json`, `jes_syst_json`, `jer_syst_json`, `jms_syst_json`, `jmr_syst_json`):

```bash
M=/work/users/$USER/vvv/models/baseline; S=/work/users/$USER/vvv/sr/baseline
CATS="boosted3 boosted2_resolved boosted2_unresolved boosted2_leptonic_1lep boosted2_leptonic_2lep"
ARGS=$(for c in $CATS; do echo --model-dir $c=$M --signal-regions $c=$S/$c/signal_region.csv; done)
H=/work/users/$USER/vvv/hists/baseline_syst
SAMPLES=$(python3 -c "import json; print(' '.join(s for v in json.load(open('configs/training/baseline.json'))['class_groups'].values() for s in v))")
# 1. histograms of all MC, one pickle per sample: a rerun skips the finished samples (one vvv run call
#    per sample; a single call over all samples would be one Runner without resume)
for s in $SAMPLES; do
  [ -f $H/$s.pkl ] || pixi run vvv run $s $ARGS --gateway --output $H/$s.pkl || echo "FAILED $s"
done
# 2. the six *_syst_yields.json (+ CSV) for combine.C (a directory: every pickle in it, added up)
pixi run python scripts/make_syst_yields.py $H \
    $(for c in $CATS; do echo --signal-regions $c=$S/$c/signal_region.csv; done) \
    --training-config configs/training/baseline.json --output-dir /work/users/$USER/vvv/syst/baseline
# 3. qcd_abcd_yields.root from the nominal histograms of the same pass
pixi run python scripts/estimate_qcd.py <legacy qcd_est.json> --hists $H \
    --training-config configs/training/baseline.json --category <cat> \
    --signal-region-csv $S/<cat>/signal_region.csv --output-dir /work/users/$USER/vvv/qcd_est/<run>/<cat>
# 4. combine.C with every nuisance: a fitcheck spec whose variant has root_files {cat: qcd_abcd_yields.root}
#    and syst_dir = the step-2 output, setups {"all": []} (an empty enabled_nuisances list = all)
pixi run python scripts/fitcheck_massfit.py <spec.json> --out <dir> --steps build,combine,summary
```

In hist mode, `vvv run` skips unreadable files (`skipbadfiles`) while the normalisation uses the sums
of all files, so check the log for skipped files.

`make_syst_yields.py` (`vvv.stats.systematics`) is the port of the legacy `theory_syst.py`,
`pileup_syst.py` and `jes/jer/jms/jmr_syst.py`. It writes the legacy JSON layout
`{sample: {category: entry}}`. An entry has the inclusive ratios and sums at the top level,
`regions[<bin_index>]`, `sr_csv_hash` and `min_region_events`, and, with `--mass-fit 20,250,10`,
also per SR `mass_range` and `mass_bins` and `mass_fit`.

The regions:

- **inclusive:** the post-threshold selection, all regions inside the msoftdrop_1 window;
- **SR:** the SR box inside the window;
- **mass_range / mass_bins:** the SR box over the fit range and per fit bin.

What every entry holds:

- **Ratios.** Jet variations: `<s>_up/down` = Y(variation, its own selection, scores and mass) / Y(nominal)
  in the same region. Pileup: `pu_up/down`. Theory:
  - PDF: Hessian quadrature over the 100 members, with alpha_s (Y_up - Y_down)/2 in quadrature
    (`hessian_symmetric`; `mc_replica` optional);
  - scale: the 7-point envelope without the corners 2 and 6;
  - PS: ISR [2]/[0], FSR [3]/[1].
- **Sums.** The yields per fb^-1 and their sums of squared weights (`yield`, `sumw2`, `yield_<var>`,
  `sumw2_<var>`, with the 101/9/4/2 theory members). `combine.C` adds these up per process.
- **Fallback.** A region whose nominal sum or any varied sum the nuisance uses has
  n_eff = (sum w)^2 / sum w^2 < 10 takes the ratios of the next coarser region (flag
  `fallback_to_inclusive` / `fallback_to_mass_range`). `combine.C` applies the same rule again to the
  merged process sums.

combine.C turns these into lnN rows, one per nuisance and theory_scale per process. Its
mass-fit cards apply the SR-window kappa to every mass bin of the SR. With `--mass-fit` (bins equal
to the qcd_est massfit bins) they use per-mass-bin kappas instead. The legacy production used the
SR-window kappas. `scripts/fitcheck_massfit.py` drives combine.C; a variant with `syst_dir` uses the six files.

Deliberate differences from legacy: `n_events` is round(n_eff) instead of the raw MC count, and
`nom_sum` is the lumi-weighted sum. combine.C reads neither, because the histograms keep only sum w and
sum w^2. The msoftdrop_1 window is whole 10 GeV bins: an event exactly at 50.0 or 150.0 GeV is
counted in the bin whose lower edge it sits on.

`estimate_qcd.py --hists` has the same approximations as `MassfitInputs.from_hist`. `n_entries`
holds effective counts, `mean_event_weight` holds the effective weight sum w^2 / sum w instead of
the median |w|, and there are no ABCD totals. The mass-fit cards use none of these. Everything else
(yields, sumw2, smoothed templates, TF_MC inputs, metadata/signal_regions as a TTree) is the same
as `--skim-dir` on the same events.

### Differentiable optimisation study (branch `purdue-20261119-diffopt`)

A parallel study for the hadronic categories (boosted3, boosted2_resolved, boosted2_unresolved). It
leaves the chain above unchanged. A network pre-trained on the MC classifier labels is fine-tuned on the
expected significance of the same mass-fit likelihood as the datacards (QCD from the fail region times
a transfer factor, the lnN nuisances, MC statistics). The signal regions are soft during training and
hard at the end, and a spurious-signal term penalises QCD sculpting under the signal. The program is
`src/vvv_diffopt/`. The network and the likelihood need JAX (jax, equinox, optax), which run in a
separate environment; the production runs in this repository's environment.

The study CLI provides `prepare`, `pretrain`, `finetune`, `evaluate`, `combine-inputs` and `produce`.
The synthetic checks cover the likelihood, spurious signal, task-validated data inputs and chunked
gradients (`tests_diffopt/`). Preparation, training and evaluation use the JAX environment.
`combine-inputs` runs in the repository environment and can execute Combine with `--run`.
Standalone pre-training reads the nominal input features, weights, folds and class labels. Fine-tuning
reloads the saved preprocessing and network layout. It forms the training and validation roles one
input configuration at a time and releases each unsplit archive before the next configuration.
The network uses float32 on the GPU. The accumulated statistics and likelihood fits use float64.
For a retained event with physical weight `w` and prescale `P`, the training templates use `P*w`
for the yield and `P*w^2` for the simulated statistical variance. The fold exposure rescales both
moments once. Full held-out evaluation uses the physical weights without prescaling.
Fold-specific stratified training archives may store the positive integer event `prescale`.
Their `event_prescale_configurations` metadata lists the configurations using that column,
and `training_model_fold` identifies their model. The loader reconstructs the same physical
variance with each row's prescale. An archive without this column uses its sample prescale.

For task-based skims, set `production_tasks` in the study configuration to the task table used for
production. The reader checks each task record, its provenance and each Parquet row count before
building the arrays. A record can declare an empty sample slice for a category and variation. A
missing record or file with positive recorded rows stops preparation with an input error.

`evaluate` loads the saved fold models and streams each sample and configuration. Each event is scored
by the model that held out its fold. The output contains compressed Parquet tables of event identifiers,
folds, hard regions, mass and weight in `evaluation/<category>/regions/`, and `templates.npz` with the
per-sample mass templates and varied sums indexed by `templates.json`. The latter also records model
hashes and the evaluated folds. A single-fold pilot uses `evaluate --fold <fold>` and keeps the event
weights as stored. The fitted-QCD Asimov cards use these hard regions and are written under
`combine/<category set>/`. The JAX comparison uses the same event and region assignments.
The JAX objective uses Barlow–Beeston-lite for the simulated event-count uncertainties. The
reported significance comes from Combine, which applies the configured `mc_stat_threshold`.
The JAX spurious-signal profile uses the Combine signal-strength range `[-5, 10]`. When the
solution reaches an endpoint, an independent nuisance start checks the fit there. Accepted pairs
require a converged free fit whose likelihood is at least that of the feasible null. If their
ordering is inverted, the solver continues the original free branch and reprofiles the pair. The
diagnostics record the raw likelihood-ratio statistic, ordering and endpoint status. Checkpoint
selection requires converged hard-region validation. Hard validation and the final JAX cross-check
use paired multi-start likelihood fits on CPU. GPU training still uses the differentiable soft
objective. Enable both backends (`JAX_PLATFORMS=cuda,cpu`) for GPU runs. Each scheduled hard
validation writes the float64 sufficient statistics, model and fit diagnostics in `hard_candidates/`
so the checkpoint selection can be replayed without processing the input events again.

Set `box_regions` in the study config to turn on jointly trained class-wise region boxes.
Its `seeds` JSON has one entry per category and fold, `candidate` chooses a named initial
partition, and `temperature_scale` controls sigmoid softness in background log-odds.
Each background classifier label supplies a separate threshold per region on
`log(p_VVV + p_VH) - log(p_background)`. The default labels are Top, VV, V+jets and QCD.
An explicit priority makes the regions exclusive and sends any
unmatched event to the fail region. Thresholds, the shared MLP and its classification
layer receive gradients from the same profiled objective. Candidate replay records the
thresholds and both threshold and classifier gradients. The optional `finetuned_model.json`
sidecar identifies the box checkpoint and records the initial thresholds and provenance.
`box_regions.threshold_learning_rate` can specify the step size in log-odds units, with
the general fine-tuning learning rate as its default. Both Adam updates use the same loss gradient.
Each evaluation records the per-fold layout digest alongside the checkpoint digest.
An initializer candidate can also record `background_priors` in the corresponding
background axis order. This adds a threshold per SR on the combined background score,
computed from the individual signal-to-background log odds and those fixed priors.
The additional threshold and network share the same systematic profile objective.

An optional `classifier_subclasses` mapping partitions a background label into named
subclasses with exact sample lists. Each subclass supplies one classifier output and
one axis of every SR box. All samples of the parent label must appear exactly once.
The trainer uses archived sample indices to build the expanded labels. The evaluator
checks them against the saved classifier layout and keeps the parent process in the
physics templates and nuisance inputs.

Set `pretrain.qcd_sample_scales` to a mapping from QCD sample names to factors of at least one.
This supervised mode equalises the class totals and assigns sample shares within each class using
the signed selected physical yield. Individual cross-entropy weights are positive and clipped
within each sample before restoring its share. The mapping changes QCD shares during training.
Validation uses physical shares for both arms, and likelihood training and final evaluation use the
original physical event weights. An empty mapping gives the same sample-share procedure without a boost.
An expanded classifier defaults to this physical sample-share procedure. Pretraining records the
training and validation cross-entropy by epoch and the selected epoch in `pretrain_info.json`.
Set `pretrain.preprocessing` to `frozen_physical` to keep the standardisation fitted with
the original absolute physical training weights fixed during supervised optimisation. The
`frozen_class_balanced` setting fits the standardisation with the supervised sample-balanced
weights and freezes the resulting transform. The historical default `legacy_trainable_physical`
is available for reproduction. All settings keep the transform fixed during likelihood training.
For features with a documented additional missing sentinel, `pretrain.missing_values` maps the
feature name to the stored value. Those values contribute to the missing indicators and are
excluded from the standardisation. Checkpoint layouts preserve the same mask for region evaluation.
Set `lumi_fb` to the luminosity already stored in the sample weights and task records.
The fit diagnostics include the background-only saturated deviance on weighted simulation and
Jensen–Shannon divergences of the QCD pass spectrum against the fail and inclusive spectra.

`finetune.qcd_shape_weight` optionally adds a QCD pass-shape closure term during optimisation
and hard checkpoint selection. It compares each SR's lower sideband, mass window and upper
sideband to the pooled QCD pass spectrum. Observed sample-weight covariance accounts for soft
region overlap and correlations through the shared spectrum. The loss uses the covariance-weighted
squared residual per independent contrast. The covariance is fixed when differentiating this term.
The Asimov and spurious-signal terms, physical templates and Combine model use their usual inputs.
The optional `finetune.qcd_support_weight` adds a training and validation penalty for QCD
effective counts below `min_region_events` in each of the three mass bands per SR.
It uses the squared observed sampling weights and records the counts for every region and band.
Set `numerical_profile.qcd_ranges` to `combine` to use the finite QCD parameter domains of
the fitted-QCD datacard for JAX optimisation. The fail-bin scales, SR normalisations and
transfer covariance eigenmodes then have the card's declared bounds. The optimiser checks
first-order boundary conditions and positive curvature on the free coordinates.

```bash
PYTHONPATH=src python -m vvv_diffopt prepare <study-config> boosted3 --purpose train
PYTHONPATH=src python -m vvv_diffopt pretrain <study-config> boosted3 --fold 0
PYTHONPATH=src python -m vvv_diffopt finetune <study-config> boosted3 --fold 0
PYTHONPATH=src python -m vvv_diffopt evaluate <study-config> boosted3 --fold 0
PYTHONPATH=src python -m vvv_diffopt combine-inputs <study-config> boosted3 --fold 0 --run
```

Use a fresh output directory for a new run. Complete the configured folds before evaluating the
full category.

Study inputs (`vvv_diffopt.production`, `configs/diffopt/production.json`): fit-region skims of the
three categories with the unchanged `AnalysisProcessor` and the training config's thresholds as the
skim cut (as `vvv run --skim-cut`). QCD HT < 400 GeV is excluded and QCD gets the nominal only; the
other classes get the eight jet variations and the theory-weight columns. `plan` splits each sample
into tasks of about `events_per_task` events. `run-task` writes the per-chunk skims of one task to
node-local disk and merges them into `<out>/<sample>/<category>/<configuration>/files_<start>_<stop>.parquet`.
The study processor consumes one jet configuration at a time and prepares the weight variations for
the nominal selection. The merge writes Parquet in batches of up to 65,536 rows and validates their
total before publishing the file.
It checks the rows against the chunk files and the cutflow, writes the task record
`<out>/<sample>/_tasks/files_<start>_<stop>.json` (files, cutflow, rows, commit, input hashes and
processing settings) and
removes its own node-local files. `status` lists the tasks without a record.

```bash
PYTHONPATH=src pixi run --frozen python -m vvv_diffopt.production plan configs/diffopt/production.json --tasks tasks.json
PYTHONPATH=src pixi run --frozen python -m vvv_diffopt.production run-task configs/diffopt/production.json \
    --tasks tasks.json --index 0 --tmp-dir /tmp/$USER/task0 --output-dir <out> --workers 8
PYTHONPATH=src pixi run --frozen python -m vvv_diffopt.production status configs/diffopt/production.json \
    --tasks tasks.json --output-dir <out>
```

## Event and jet treatment

The event-by-event comparison with legacy is frozen at 45bb03e (the validation table below); the
following changes are deliberate and make the port differ from legacy.

- **Trigger paths per category** (`AnalysisConfig.triggers`). boosted3, boosted2_resolved and
  boosted2_unresolved: `DST_PFScouting_JetHT`; boosted2_leptonic_1lep and 2lep: JetHT or
  `DST_PFScouting_SingleMuon`. The preselection takes the OR of all paths, each category then
  requires its own. Every path must be in `DATA_PRODUCTION_TRIGGERS`, the data production filter
  (JetHT or SingleMuon, plus >= 1 AK8): MC is produced without a trigger filter, so a path outside
  it would select MC events that cannot exist in data. The configured trigger decisions are
  written to the skims. Measured on 2026-11-10 (a few files of www, wwz, ttbar, WZ and data): JetHT
  fires for >= 99.3 % of the events of every category, and SingleMuon adds <= 0.3 %; the
  SingleMuon efficiency of 1-lepton muon events is 0.31 in data and 0.39-0.44 in MC. Target for the
  lepton categories, with a production that keeps their events: JetHT or the single-lepton paths
  (SingleMuon, SinglePhotonEB) for 1lep, JetHT or the dilepton paths (DoubleMuon, DoubleEG) for 2lep.
- **Jet ID.** AK4 jets use the official 2024 scouting jet ID `ScoutingPFJetRecluster_TightLeptonVeto`
  (JMAR; CAT payload), with charged multiplicity = charged hadrons + electrons + muons, neutral =
  neutral hadrons + photons + HF hadrons + HF EM. Compared with the legacy cuts it counts muons in
  the charged multiplicity.
- **Lepton subtraction** (`corrections/jets.py: subtract_leptons`). Following the JERC prescription
  for jets containing prompt leptons, each identified lepton (veto ID and isolation, before any
  cleaning) is subtracted from the raw four-momentum of its closest eligible AK4 jet (dR < 0.4) and
  AK8 jet (dR < 0.8) before JEC and JER, and not added back. Every jet is eligible for an electron;
  for a muon only jets that contain a muon candidate are, so a muon goes to the closest such jet.
  Scouting jets contain no electron candidates: the HLT particle flow
  takes an electron as a charged hadron and photons, which stay in the jet around it (for
  99.8 % of the identified electrons with pT > 20 GeV an AK4 jet within 0.4 has a raw pT above 0.9 x
  the electron pT). The JEC of a subtracted AK4 jet is re-evaluated on the remainder; Type-1 MET uses
  the remainders. A remainder without positive energy or pT, or pointing beyond |eta| = 5.191 (the
  range of the JME payloads; only remainders of a few GeV get there), is removed. The AK8
  soft-drop mass is not subtracted: no soft-drop subjets are stored. The categories keep the
  jet-priority cleaning (leptons within 0.8 of the V-candidate AK8 jets are not counted), with
  the axes of the subtracted jets: subtraction moves a jet axis away from the lepton (dR grows
  roughly as dR / (1 - pT(lepton)/pT(jet))), and an AK8 jet that falls below 175 GeV is no V
  candidate, so some leptons near V candidates now count. Which axes the cleaning uses is to be
  discussed (to-do).
- **JER.** The hybrid method of JERC: a generator jet matches if dR < R/2 and
  |pT - pT_gen| < 3 sigma_JER pT (pT after the nominal JEC), then the jet is scaled, otherwise
  smeared stochastically (`JERSmear` of 2026-09-18, smeared pT >= 0.01 GeV). No scouting JER exists:
  AK4 jets use the offline `Summer24Prompt24_JRV2_MC` AK4PFPuppi JER, AK8 jets the AK8PFPuppi one
  (ScaleFactor and fractional SFUncertainty). AK4 jets are matched to `GenJet` through
  `genJetIdx`. The productions store no AK8 generator jets (`genJetAK8Idx` points into a collection
  that is not written), so every AK8 jet is smeared stochastically.
- **Jet veto map** (`selection.JetVetoMap`, `Summer24Prompt24_RunBCDEFGHI_V1`, key `jetvetomap`).
  An event is rejected if any AK4 jet with corrected pT > 15 GeV, passing the jet ID and with
  chEmEF + neEmEF < 0.9 lies in a vetoed (eta, phi) bin; per jet configuration, for data and MC,
  in the analysis categories and the ttbar CR. The cutflows of `vvv run`, `vvv ttbar-cr` and
  `vvv trigger-efficiency` record `jet_veto_rejected`. The stored AK4 jets have raw pT >= ~20 GeV
  (the clustering threshold; the inputs drop raw pT < 19.9 GeV), so the effective veto threshold is
  the corrected pT of such jets, about 20-30 GeV, not 15 GeV. The map was derived with offline jets;
  its effect on scouting jets needs the (eta, phi) occupancy check.
- **K-fold models.** `CategoryModel.load` requires exactly the directories fold0..fold<K-1>, with K
  the recorded kfold of the training (`config.json` or legacy `test_ranges.json`), and the fold
  index recorded in each directory.

Products made before these changes (skims, trainings, signal regions, QCD transfer factors,
systematic yields, the JMS/JMR fit) use the previous jet treatment and selection and have to be
remade.

Known limitations, kept for later work:

- The AK8 soft-drop mass takes the AK8 jet-level JEC and JER, and the JMS/JMR measured in the ttbar
  CR. The JMAR recipe (soft-drop subjets with AK4 JEC/JER, no dedicated JMS/JMR, residual JMS 1 %
  and JMR 2 %) is for offline jets and needs the subjets in the production.
- JMR: with JMR <= 1 (the adopted measurement is 0.887 +- 0.297) the nominal has no extra smearing
  and `jmr_down` equals the nominal, because smearing can only widen the distribution: the JMR
  nuisance is one-sided (`jmr_up` smears with JMR + its uncertainty, 1.184). The latest JMAR
  recommendation treats JMR as a width variation of the nominal mass templates.
- MET noise filters cannot be applied: the scouting data store no `Flag_*` (the MC ones come from
  the offline MiniAOD). There is no unclustered-energy MET uncertainty.
- The next ScoutingNano production should keep ZeroBias, DoubleMuon, DoubleEG and SinglePhotonEB
  events in data and store the AK8 generator jets, the soft-drop subjets (reconstructed and
  generated) and rho.

## Status

### Implemented and validated against legacy

The validations below hold for the code at 45bb03e; the later changes of
[Event and jet treatment](#event-and-jet-treatment) are deliberate differences from legacy.

| Stage | Code | Validation |
|---|---|---|
| Schema, samples, file lists, metadata | `schema.py`, `samples.py`, `processors/metadata.py` | event counts, genweight means, pileup weights identical to legacy (pileup to 5e-11) |
| Objects and the 5 categories (boosted3, boosted2 resolved/unresolved, leptonic 1lep/2lep), nominal + 8 jet variations | `objects.py`, `selection.py` | 100% event-by-event agreement with legacy batch `www_0` (76,712 events) in all 9 configurations, and with 2 files of 2024G data |
| Jet corrections: JEC, rho recovery, JER, JMS/JMR, Type-1 MET | `corrections/jets.py` | AK8 pT/msd, MET and ISR score bit-identical (float32), incl. JER-smeared MC |
| Pileup and theory weights | `corrections/pileup.py`, `weights.py` | per-event pileup weight 2e-7, genWeight exact |
| ~110 classifier/threshold/decorrelation variables | `variables.py` | within 1e-5 x max(\|ref\|, 1), most bit-identical |
| K-fold inference | `ml/inference.py` | legacy boosters on coffea features reproduce legacy scores to 1e-7 |
| Analysis processor: skims, scores, SR assignment, mass histograms with jet/pileup/theory variations, blinding | `processors/analysis.py`, `cli.py` | plumbing-tested; per-SR yields not yet synced (see to-do) |
| K-fold mass-decorrelated BDT training on Ray GPUs, diagnostics | `ml/train.py`, `ml/ray_driver.py`, `ml/plots.py` | AUCs match legacy; QCD score-mass correlation +0.04 vs legacy +0.02 (see to-do) |
| SR optimisation | `sr/optimise.py`, `scripts/optimise_signal_regions.py` | legacy mode bit-identical to legacy on all production points; deterministic tie-break mode for new SRs |
| QCD mass-fit inputs (TF_MC fit, templates, transfer factors) | `background/qcd_massfit.py`, `scripts/estimate_qcd.py` | closure with legacy to 2e-12 on all 5 production points |
| ttbar CR (probe selection, CR branches, histograms, skims) and JMS/JMR tag-and-probe fit | `processors/ttbar_cr.py`, `corrections/jms_fit.py`, `scripts/fit_jms_jmr.py`, `scripts/sync_ttbar_cr.py` | 100% event-by-event selection agreement with legacy `convert_branch` on 2 ttbar_semilep files (19,521 of 132,677 preselected events) and 1 data_2024 file (400 of 1,118); all 128 (MC) / 100 (data) branches within 1e-5, 115 / 87 bit-identical; the fit reproduces the legacy results JSON bit for bit on the same trees |
| Data skims (fit region and 1/40 plot skim), staged drain to /depot | `scripts/drain_skims.py` | row counts against cutflow, duplicate check |
| Systematic inputs of combine.C (theory, pileup, JES/JER/JMS/JMR `*_syst_yields.json`) from the histograms | `stats/systematics.py`, `scripts/make_syst_yields.py`, `scripts/sync_syst_yields.py` | every field (n_events aside) equal to the legacy producers' own entry functions run on the event-level skims of the same pass (2 files each of www, ttbar_semilep; 46 entries per systematic): jets and pileup to 1e-15, theory to 3e-12; read by combine.C with all nuisances enabled |
| QCD mass-fit inputs from the histograms (`estimate_qcd.py --hists`) | `background/hists.py` | identical to `--skim-dir` on the same events (all yields, sumw2, smoothed templates to 1e-12), all 5 categories; n_entries / mean_event_weight approximated |
| Datacard writer and Combine runs in Python (port of `combine.C`'s mass-fit cards) | `stats/datacards.py`, `stats/combine_run.py`, `scripts/write_datacards.py`, `scripts/run_combine.py`, `scripts/sync_datacards.py` | 28 cases (5 legacy production points and their combination, the coffea baseline, every nuisance, observed with blinded bins, Bernstein/constrained TF_MC/slopes): cards, shape histograms and combined cards identical to `combine.C`, Asimov Z and r95 differences exactly 0 (before the signal `xsec` rows were removed on 2026-11-19; the comparison now removes them from the `combine.C` cards, and Z and r95 differ by their effect) |
| Blinded data in the mass fit (data scored with the baseline models, SR window masked) | `scripts/rescore_skims.py`, `scripts/check_data_scores.py`, `scripts/check_blinded_massfit.py` | data scores equal a fresh `CategoryModel.predict` bit for bit; row counts equal the cutflow; blinded bins empty and flagged in every file |
| Blinded data/MC comparisons | `validation/blinding.py`, `scripts/plot_data_mc.py` | blinding cut asserted on every data batch and on every SR histogram, with the window of each category's msoftdrop_1 threshold in the training config; unit tests at the window edges |
| Workflow tools: BDT configuration suite (Ray, NRP/Purdue), reference transfer factors, msd sculpting check, mass-fit sensitivity check | `scripts/bdt_suite/`, `scripts/reference_tf.py`, `scripts/sculpting_check.py`, `scripts/fitcheck_massfit.py` | fit check reproduces two legacy production points' Z and r95 |

### Baseline (2026-11-13)

- Models (`configs/training/baseline.json`): boosted3, resolved and unresolved mass-decorrelated
  (legacy budgets); 1lep and 2lep without decorrelation (QCD from MC there).
- SRs (`configs/signal_regions/*.json`, deterministic): ABCD categories with region-independent
  transfer factors from the loosened SR boxes (`scripts/reference_tf.py --loosen`).
- JMS 1.049 +- 0.043, JMR 1 +- 0.52 (the coffea ttbar CR fit of 2026-11-10; replaced in
  `data/corrections/jms_jmr_results.json` on 2026-11-23).
- This baseline was made with the event and jet treatment before
  [Event and jet treatment](#event-and-jet-treatment) (triggers, jet ID, lepton subtraction, JER, jet
  veto map); its products and numbers have to be remade with the current code.
- Expected sensitivity (`combine.C` mass fit, Asimov, 255.8 fb^-1, all nuisances): Z = 2.36,
  r95 = 0.86 for the five categories combined (1lep 1.69, 2lep 1.03, unresolved 1.11, boosted3 0.84,
  resolved 0.51); outputs in `${VVV_WORK}/fit/baseline/summary.md`.
- Blinded data checks: `${VVV_WORK}/data_check/report.md` and `${VVV_WORK}/data_mc_plots/README.md`.
  Data in the boosted2_unresolved SR1 sidebands is ~4.5x the MC prediction, in events with a
  boosted jet against large MET; no Z(->nunu)+jets sample exists in the MC (nor in legacy).

## To do

Before unblinding:

- [ ] Add Z(->nunu)+jets MC (missing in legacy too) and recheck the unresolved SR1 sideband excess;
      retrain/re-optimise if the background changes.
- [ ] boosted3 SR4 sideband excess (data/MC ~1.7, mostly top MC): top normalisation from a control region.
- [x] Data mass-fit inputs: MC at the data's luminosity (54.2 fb^-1) by default when data is included
      (`estimate_qcd.py --data-skim-dir`, also with `--hists`; `--lumi` overrides). Final inputs:
      `${VVV_WORK}/qcd_est/baseline_hists_data/`.
- [ ] Decide per-mass-bin (`make_syst_yields.py --mass-fit`) vs SR-window kappas on every mass bin (legacy).
- [ ] Phase-5 per-SR yield sync against a legacy production with the same SRs (the legacy
      theory/pileup outputs are for older SRs; JES/JER/JMS/JMR were never produced in legacy).

Physics and validation:

- [ ] Scouting-specific JECs: the AK8 JEC applied to the groomed mass puts the W peak at ~98 GeV;
      the JMS/JMR fit window (60-140 GeV) is an interim fix.
- [x] ttbar control-region processor and JMS/JMR fit (`vvv ttbar-cr`, `scripts/fit_jms_jmr.py`).
- [x] Full-statistics CR production and JMS/JMR refit with the lepton subtraction, the Summer24 JER
      and the jet veto map of the CR (2026-11-23): JMS 1.057 +- 0.028 and JMR 0.887 +- 0.297
      adopted as measured in `data/corrections/jms_jmr_results.json`. JMR is statistics-limited:
      more data would help.
- [ ] JMR uncertainty as a width variation of the nominal mass templates (JMAR), instead of the
      one-sided smearing.
- [ ] JES: one correlated set of sources for AK4 and AK8 (JERC), the soft-drop mass scale defined
      together with JMS; 10 % (the HLT-JEC closure of ScoutingPFJetRecluster) until scouting JES
      sources exist.
- [x] Remove the cross-section uncertainty of the signal processes (scaled by r) from the cards
      (`xsec_<process>` rows for the backgrounds only).
- [ ] Jet veto map: (eta, phi) occupancy of scouting AK4 jets before and after the veto, data and MC.
- [ ] Trigger efficiencies in data with the ZeroBias reference (needs a production that keeps the
      ZeroBias events) and the data/MC scale factors.
- [ ] Lepton-jet overlap: lepton priority (categories by the number of identified leptons, jets
      cleaned against leptons) or the current jet priority, and whether the cleaning uses the
      stored or the lepton-subtracted jet axes (the subtraction moves ~17-21 % of the hadronic VVV
      signal out of the hadronic categories, <= 2 % of data).
- [ ] Unclustered-energy MET uncertainty; a replacement for the offline MET noise filters.
- [ ] Data/MC plots from the plot skim.
- [ ] Remaining decorrelation gap to legacy (QCD p(VVV)-msd1 correlation ~+0.04 vs ~+0.02). The
      stage-2 penalty is still falling at the 1496-round cap.
- [ ] Switch from reconstructed rho to the stored branch once the next ScoutingNano production
      has it.
- [ ] 2lep: statistics-limited training and SRs (QCD MC tiny).

Infrastructure:

- [x] Configs without user paths (`${VVV_WORK}`, `${VVV_DEPOT}`, `${VVV_CMSSW}`, `${VVV_LEGACY}`; `vvv.paths`).
- [x] CI for the unit tests (`.github/workflows/tests.yml`).
- [ ] A 1% smoke production on Dask Gateway; a watchdog for Dask tasks that hang without error.
- [ ] Cut-over: freeze legacy at a tag and document how each legacy result is reproduced with the `vvv` CLI.

## Legacy behaviours reproduced on purpose

- Leptons are massless. Kinematic cuts use the pT/eta of a `TLorentzVector` rebuilt from (pT,
  eta, phi, m), which moves stored |eta| = 2.5 values to either side of the cut.
- Track-less electrons carry charge 2147483647. Legacy casts it through float to int (INT_MIN),
  so they pair "opposite-sign" with any charged electron in the 2-lepton SFOS search.
  `ObjectConfig.legacy_electron_charge = False` switches to physical charges (95 -> 88 2-lepton
  WWW events on one file).
- Inputs are truncated to 30 AK4 / 20 AK8 / 30 leptons, and AK4 jets with raw pT < 19.9 GeV are
  dropped, before any correction.
- JMR <= 1 gives no smearing: with the current `jms_jmr_results.json` (JMR = 1) the nominal and
  `jmr_down` equal the unsmeared mass and only `jmr_up` smears (see the known limitations above).

### ttbar CR: deliberate differences from legacy

- Data is `data_2024` (2024G-I, the SR data sample) instead of the legacy `2024G_UParT_v6`.
- The diboson samples are those of the analysis VV class (the Powheg samples and the aMC@NLO FXFX
  WZto4Q/ZZto4Q), instead of the legacy inclusive `ww`, `wz`, `zz`, which had no events
  (raw_entries = 0) and were skipped by the legacy fit.
- MC weights in the fit are the analysis weights (signed genWeight, w_PU / <w_PU>, Runs-tree
  sums). The legacy fit used weight_pu x lumi x xsec / raw_entries, without genWeight, so
  negative-weight events (genWeight = -337 in ttbar) counted as positive.
- The legacy theory-weight and gen-level index branches are not written. Gen pdgIds of the matched
  particles and topWCategory/partonFlavour are.

## Layout

```
src/vvv/schema.py              NanoEvents schema for the ScoutingNano collections
src/vvv/corrections/jets.py    JEC, rho recovery, JER, JMS/JMR, Type-1 MET
src/vvv/corrections/jms_fit.py JMS/JMR tag-and-probe fit of the W peak
src/vvv/corrections/pileup.py  pileup weights (correctionlib export, legacy CSV import)
src/vvv/objects.py             objects, ISR score, cleaning, categories
src/vvv/variables.py           per-category classifier and selection variables
src/vvv/selection.py           inputs -> corrected objects -> categories, per jet configuration
src/vvv/weights.py             normalisation, pileup and theory weight variations
src/vvv/ml/                    K-fold inference, training (Ray driver), diagnostic plots
src/vvv/sr/                    SR box optimisation (inputs from skims or legacy BDT outputs)
src/vvv/background/            QCD mass-fit transfer factors and templates (legacy cache, skims, histograms)
src/vvv/stats/                 systematic yield ratios for combine.C (*_syst_yields.json)
src/vvv/processors/            metadata, analysis, ttbar CR and trigger-efficiency processors
src/vvv/cli.py                 `vvv` command line
configs/                       training, skim prescale, SR and JMS/JMR fit configs
scripts/                       production, training, SR/QCD tools, sync_*.py legacy comparisons
data/, metadata/               samples, file lists, corrections, derived sample metadata
tests/                         pytest unit tests
src/vvv_diffopt/               differentiable-optimisation study (JAX likelihood, network, study production)
src/vvv_diffopt/cvm.py         smooth multi-variable Cramer-von Mises mass decorrelation
src/vvv_diffopt/joint_stats.py simultaneous multi-channel profile likelihood with correlated nuisances
src/vvv_diffopt/sr_init.py     multi-start two-sided SR initialization and hard-cut coordinate polish
src/vvv_diffopt/gbdt_track.py  fold-aligned CvM-decorrelated GBDT reference trainer
src/vvv_diffopt/v2_train.py    dual-track training, quantile score calibration, and joint SR optimization
configs/diffopt/               study production config
tests_diffopt/                 study checks (plain scripts, JAX environment)
studies/paradigm_ab/           model study: Event ParT, neural and GBDT models, DiffOpt fit, Combine evaluation
```

### Paradigm A/B model study (`studies/paradigm_ab/`)

The study compares event classifiers on one hadronic pre-selection and the same five folds.
Paradigm A trains a classifier per channel on tabular features or object tokens. Paradigm B
trains one unified or two channel classifiers on symmetric inputs with mass decorrelation. The arms
are defined in `ml/stage2_arms.yaml`.

```
skim/      skim production (run_v26_skim_v2.py), task lists, blinded data products
ml/        arrays (build_v26_arrays.py), features, Event Particle Transformer (event_part_v26.py),
           neural (PLR, Event ParT), GBDT (XGBoost, LightGBM, CatBoost) and blend backends,
           one arm and fold (stage2_run_arm.py), Slurm planner (submit_stage2_prod.py),
           fold aggregation and screening
stage34/   model loading and score caches, templates, SR threshold optimisation with
           vvv_diffopt (v26_diffopt_fit.py), fail-region edge scan, Combine evaluation
plotting/  CMS figure style, figure functions and a figure checker
```

`ml/locations.py` sets the locations. `VVV_PARADIGM_AB` is the study data directory (default
`${VVV_WORK}/paradigm_ab`), `VVV_PY` the Python of the repository environment and `VVV_ML_JAX_PY` the
Python of the JAX environment. The data file list and luminosity mask are read from
`20261201_data_v6_skim/`, and the reference task list from `20261123_diffopt_prod/`, both next to
the study data directory.

```bash
cd studies/paradigm_ab
export VVV_PARADIGM_AB=<study data directory>
$VVV_PY ml/build_v26_arrays.py --out-dir $VVV_PARADIGM_AB/arrays_v2
$VVV_PY ml/stage2_run_arm.py --arm <arm> --test-fold 0            # neural arms: $VVV_ML_JAX_PY
$VVV_PY ml/submit_stage2_prod.py --phase phase1 --dry-run         # plan the Slurm jobs
$VVV_PY stage34/score_cache_builder.py --help                     # MC and data score caches
$VVV_ML_JAX_PY stage34/v26_diffopt_fit.py --help                  # threshold fit of one test fold
$VVV_PY stage34/v26_combine_eval.py --fold-dirs <five fold directories> --out-dir <out>
```

The tests are next to the code (`test_*.py`). The `stage34` tests run with pytest in the repository
environment and as scripts in the JAX environment. Tests that compare with earlier versions or
pilot outputs read them from the study data directory.

### Differentiable optimisation v2 overhaul (`src/vvv_diffopt/`)

The v2 extensions in `src/vvv_diffopt/` add:

- **Frozen class-balanced preprocessing and missingness masking** (`Preprocessor.fit_balanced` in `model.py`): masks `< -990` and configured/slot fill values (`-99`), emits missingness indicators strictly for partial missing columns, standardizes valid entries with class-balanced sample weights, and freezes scale statistics under gradient updates.
- **Regularized residual architecture and pure-JAX GBDT scorer** (`Network`, `TabularResMLP`, `XGBTreeEnsemble`, `BlendedClassifier` in `model.py`): LayerNorm residual blocks with dropout and cosine AdamW scheduling alongside standard SiLU MLPs, plus an XLA-compiled JSON tree evaluator for fold-aligned GBDT benchmarks.
- **Explicit multi-variable mass decorrelation** (`cvm.py`): `float64`-accumulated variance-normalized binned efficiency flatness over `ScoutingFatPFJetRecluster_{msoftdrop_1,sphere_mass,mass_fraction_1}` on QCD with automatic initial `ce / cvm` scale calibration (`calibrate_cvm_scale`).
- **Out-of-fold score calibration and two-sided interval boxes** (`ScoreCalibrator`, `IntervalBoxNetwork` in `model.py`, `sr_init.py`): monotonic quantile calibration across rotations and exclusive two-sided `[lo, hi)` intervals over calibrated 6-class + signal log-odds scores (`gate_mode="product"` default, `"smooth_min"` optional).
- **Correlated 3-channel end-to-end differentiable profile likelihood** (`joint_stats.py`, `v2_train.py`): unifies shared global nuisance parameters across hadronic categories under `-Z_joint + sum lambda_spur * Z_spur^2` (plus optional auxiliary MC supervised CE+CvM regularization in `finetune_joint_end_to_end`).
