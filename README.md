# Supplementary Material (revised version)

Companion code and results for:

> N. H. Ansari, N. Kafi Khan, S. Wasi, and M. S. Siddiqui, "The Human Factor: A
> Behavior- and Workload-Aware Risk-Scoring Agent for IT Administrators in
> Multiagent Cyber Risk Assessment," IEEE Access (revised manuscript Access-2026-49168).

This package matches the revised paper: **9 figures, 13 tables**, plus supplementary Table S1 and Fig. S1 (`supplement/Supplement_S1.pdf`). It contains
(i) the original simulation pipeline (`code/`, `data/`), unchanged, and (ii) the
analyses added in the revision (`revision/`): validation on two public ITSM logs,
new baselines and learning curves, the leakage diagnostic and correction, the
planted-cause test of attribution on real ticket timelines, the executed LangGraph prototype, and the
rationale-faithfulness study. All randomness is seeded.

## Licenses

* Code: **MIT License** (`LICENSE`).
* Result files, figures and documentation: **CC BY 4.0** (`LICENSE-DATA`).
* The two public datasets are **not redistributed**; obtain them from their sources (below).

## Quick start (read first)

All commands are run from the unzipped `ABW_Supplementary_v2` folder unless a `cd` says otherwise.
The commands are shown for **Windows (Command Prompt)**; on macOS or Linux use `python3.12` / `python3.13`
instead of `py -3.12` / `py -3.13`, and `source .venv-sim/bin/activate` instead of `.venv-sim\Scripts\activate`.
The two parts need **separate virtual environments** because their pinned SciPy versions differ
(see Environment, at the end). Do not install both requirements files into one environment.

| Step | What | Time (measured on a 4-core machine) |
|---|---|---|
| 1 | Original simulation, `code/` | about 1.5 min |
| 2 | Revision analyses, `revision/` (needs the two public datasets) | about 10 min |
| 3 | Consistency check of the paper and response letter against the results | seconds |

## 1. Original simulation (Sections VII and VIII-A to VIII-M)

    py -3.12 -m venv .venv-sim
    .venv-sim\Scripts\activate
    python -m pip install -r requirements-sim.txt
    cd code
    python reproduce_all.py
    cd ..
    deactivate

`reproduce_all.py` runs the seven scripts in the required order and regenerates every file in `data/`
and Figs. 3-7 in `figures/`. Figs. 1-2 are conceptual diagrams with no underlying data.
The regenerated `data/` files are identical to the shipped ones. The figure images can differ by a
few pixels between computers because the installed fonts differ; the plotted values are the same.

## 2. Revision analyses (Sections VIII-L, VIII-N, VIII-O, IX, X)

Python version: the results were produced with Python 3.13, but the same pinned versions also install on
Python 3.12. If Python 3.13 is not installed, the first command below stops with "No suitable Python runtime
found" (or a similar message). This is expected and not a fault in the package:
use `py -3.12 -m venv .venv-rev` instead, then continue with the other two commands.

Start from the `ABW_Supplementary_v2` folder, with the section 1 environment deactivated:

    py -3.13 -m venv .venv-rev
    .venv-rev\Scripts\activate
    python -m pip install -r requirements-revision.txt

### 2a. Place the raw data (not included)

| Put this file | Where it comes from |
|---|---|
| `revision/raw/incident_event_log.csv` | UCI Machine Learning Repository, "Incident management process enriched event log" (Amaral, Fantinato and Peres), doi:10.24432/C57S4H. The download contains `incident_event_log.csv`. |
| `revision/raw/mendeley/issues_snapshot.csv` and `revision/raw/mendeley/issues_snapshot_sample.xlsx` | Mendeley Data, "Help Desk Tickets" (Abdellatif), version 1, doi:10.17632/btm76zndnt.1. The download unzips to a folder `Help Desk Tickets/`; copy these two files from it into `revision/raw/mendeley/` (the folder is already in the package). The other files in the download are not used. |

If a file is missing, `build_features.py` or `mendeley_turns.py` stops with a message naming the file and its source.

### 2b. Run the scripts, in this order

Each script reads files written by the scripts above it, so keep the order.

    cd revision
    python build_features.py           # UCI time-ordered features, one row per ticket -> out/uci_feat.pkl
    python mendeley_turns.py           # Mendeley per engineer turn (main Mendeley analysis) -> out/men_turn_feat.pkl, out/final_turn_*.json
    python mendeley_turns_extra.py     # Mendeley per turn: leakage estimate and fairness audit -> out/men_turn_extra.json
    python uci_single_handler.py       # UCI single-handler check -> out/uci_single_handler.json
    python e1_analysis.py              # UCI: Sections IX-B, IX-D, IX-E -> out/e1_uci.json, out/e1_uci_learning_curve.csv   (about 1.5 min)
    python make_fig_same_severity.py   # Fig. 9 (same-severity AUC) -> ../figures/fig_same_severity.png
    python mendeley_turns_lc.py        # Mendeley per-turn learning curves (supplementary Fig. S1) -> out/men_turn_learning_curve.csv
    python e34_sim.py e3 e4            # Sections VIII-L and VIII-N (simulation) -> out/e3_*, out/e4_*   (about 4 min)
    python e4_robust.py                # Section VIII-N (nonlinear leakage) -> out/e4b_robust.csv
    python e2_semisynth.py             # Section VIII-O -> out/e2_semisynth.csv/.json   (about 1 min)
    python make_figures_rev.py         # Fig. 8 and supplementary Fig. S1 -> ../figures/
    python llm_breakdown.py            # Section X-C breakdown of the rationale checks -> out/e6/llm_breakdown.json
    python make_supplement.py          # supplementary Table S1 and Fig. S1 -> ../supplement/Supplement_S1.tex (optional: compile with pdflatex)
    cd prototype
    python run_benchmark.py --n 2000 --out ../out/e5_prototype_rerun.json   # Section X-B, see note below   (about 1.5 min)
    python rationale_study.py --provider template   # Section X-C, template run -> rationale_template.jsonl, rationale_template_summary.json (here)
    python validate_checker.py                      # Section X-C checker sensitivity -> checker_validation.json (here)
    cd ..

`e34_sim.py` and `e4_robust.py` import the generator from `../code/abw_sim2.py`; nothing else from step 1 is needed.
All randomness is seeded: the regenerated `out/` files are identical to the shipped ones.

Note on the prototype benchmark (Table 12): the table reports one run. The benchmark measures wall-clock
time and injects connector faults while requests run in parallel, so a rerun does not repeat it exactly.
Five reruns are shipped in `out/e5_reruns/` (`e5_prototype_rerun1.json` to `e5_prototype_rerun5.json`) and
are summarized in Section X-B of the paper:
* Throughput and latency depend on the computer and its load.
* Without injected faults, every outcome repeated exactly (attribution withheld 4.9%, decision and contributor
  agreement, 54/54 escalations, audit replay 100%), apart from two retries in each of two runs with eight workers.
* With injected faults and eight workers, which requests time out depends on thread timing. At 20% faults the
  five reruns gave: 4-15 requests failed after retry, attribution withheld for 12.25-13.10% of items, decisions
  matched the reference for 99.9-100% and the contributor for 91.6-92.5%, and 52-54 escalations
  (reported run, Table 12: 12, 12.8%, 100%, 92.0%, 54).

The command above therefore writes to `out/e5_prototype_rerun.json` and keeps the reported run in
`out/e5_prototype.json`, which the consistency check reads.

The template rationale run and the checker validation write into `revision/prototype/`. Compared with the
reported copies in `out/e6/`, the rationale texts and every check are identical; only the timing field
`latency_ms` differs, and the current script also writes an `empty_text` share (0.0) that the shipped
template summary predates.

## 3. Consistency check (paper and response letter against the results)

From `revision/`, with the revision environment active:

    python check_consistency.py PATH\TO\main.tex PATH\TO\Response_to_Reviewers.docx

* First argument: `main.tex` of the manuscript LaTeX source (`Manuscript_LaTeX.zip`).
* Second argument: the response letter. The `.docx` file can be given directly. A plain-text export also
  works: in Word, File > Save As > Plain Text (`.txt`), any encoding; or `pdftotext Response_to_Reviewers.pdf resp.txt`.
* It recomputes 70 key numbers from `out/` and `data/severity_stratified.csv`, looks for each one in the
  paper (and, where marked, in the response letter), prints one line per check, and ends with
  `70 checks, 0 failed`.

## 4. Language-model rationale study (Section X-C; optional, needs an API key)

`rationale_study.py` supports `--provider template|openai|gemini|anthropic`
and `--model <name>`. API keys are read only from the environment variables
`OPENAI_API_KEY`, `GEMINI_API_KEY` or `ANTHROPIC_API_KEY` and are never written
to disk. The reported run used (from `revision/prototype/`): `set GEMINI_API_KEY=...` on Windows (`export GEMINI_API_KEY=...` on macOS/Linux), then `python rationale_study.py --provider gemini --model gemini-3.1-flash-lite --delay 7`. A new run will not reproduce the reported rationales word for word, because the provider's model can change; the reported run is shipped in full.
The shipped results are in `out/e6/`: the template run, the checker validation, and the language-model run
(`rationale_gemini_gemini-3.1-flash-lite.jsonl` and `_summary.json`; gemini-3.1-flash-lite via the Google Gemini API,
temperature 0, run on 28 November 2026). The run is resumable and uses a 30-second timeout per request.

## Units of analysis (revision decisions)

* Naming note: in the prototype code and its result files, *driver* means the dominant modeled contributor.
* Severity: s is the technical risk supplied by the other agents; it is fixed for each item and the ABW agent does not modify it. The public logs have no auditor severity, so each ticket's priority is used as s (0.9, 0.7, 0.5, 0.3).

* UCI: one row per ticket, because the SLA outcome is recorded once per ticket.
* Mendeley: one row per engineer turn (each engineer's own segment of a ticket), because the dataset records
  each engineer's turn and own active time; the outcome is active time above the 75th percentile of the same
  ticket type and priority (percentile from the training period). This is the only Mendeley analysis.
* The checklist indicator C is not recorded in either log: B = (0.40 L + 0.25 E) / 0.65.
* A file-by-file map from every reported number to its script and output is in `TRACKING.md`.

## Figures mapped to the paper

| File | Paper figure | Section | Produced by |
|---|---|---|---|
| `fig1_architecture.png` | Fig. 1 | IV | conceptual |
| `fig2_workflow.png` | Fig. 2 | V | conceptual |
| `fig3_severity.png` | Fig. 3 | VIII-C | `code/make_figures2.py` |
| `fig4_attribution.png` | Fig. 4 | VIII-D | `code/make_figures2.py` |
| `fig5_misspecification.png` | Fig. 5 | VIII-I | `code/make_figures2.py` |
| `fig6_representation.png` | Fig. 6 | VIII-L | `code/make_figures_extra.py` |
| `fig7_confounding.png` | Fig. 7 | VIII-M | `code/make_figures_extra.py` |
| `fig8_confounding_correction.png` | Fig. 8 | VIII-N | `revision/make_figures_rev.py` |
| `fig_same_severity.png` | **Fig. 9** | IX-B | `revision/make_fig_same_severity.py` |
| `figS1_learning_curves.png` | Fig. S1 (supplement) | VIII-L, IX-B | `revision/make_figures_rev.py` |

## Tables mapped to the paper

| Table | Section | Data file |
|---|---|---|
| 1. Node reference | V | specification |
| 2. Construct mapping | VI-B | specification |
| 3. Generative constants | VII | defined in `code/abw_sim2.py` |
| 4. Ground-truth hazard functions | VII-A | defined in `code/abw_sim2.py` |
| 5. Attribution performance | VIII-D | `data/attribution.csv`, `data/rev_attribution.csv` |
| 6. Misspecification results | VIII-I | `data/misspecification.csv`, `data/rev_variants.csv` |
| 7. Representation comparison (with new baselines) | VIII-L | `data/e1_representation.csv`, `data/rev_gbm.csv`, `revision/out/e3_sim_models.csv` |
| 8. Confounding | VIII-M | `data/e2_confounding.csv`, `data/e2_confounding_detail.csv` |
| 9. Simulation assumptions | VII | specification |
| 10. Input mapping to the public logs | IX-A | specification (`revision/realdata.py`, `revision/mendeley_turns.py`) |
| 11. Human-factor multiplier with severity held fixed | IX-B | `data/severity_stratified.csv` (synthetic), `revision/out/e1_uci.json`, `revision/out/final_turn_Ticket_HDService_Service_p75.json` |
| 12. Prototype measurements | X-B | `revision/out/e5_prototype.json` |
| 13. Governance: concern, control, evidence | XI-B | specification (evidence cites Sections IX-X) |
| S1. Planted cause on real UCI timelines | VIII-O | `revision/out/e2_semisynth.json` |

Note on the previous version: its README mapped Table 7 to the cross-population
results. Table 7 is the representation comparison; the cross-population results
(Section VIII-K) are reported in the text only, from `data/cross_population.csv`.

## Results stated in the text only

| File(s) | Supports the text of |
|---|---|
| `data/main_run_raw.csv`, `data/multiseed.csv` | VIII-B |
| `data/cost_analysis.csv` | VIII-E |
| `data/reliability_curve.csv` | VIII-F |
| `data/threshold_sweep.csv`, `data/weight_sweep.csv` | VIII-G |
| `data/ablation.csv` | VIII-H |
| `data/ticket_sensitivity.csv`, `data/noise_sensitivity.csv` | VIII-J |
| `data/cross_population.csv` | VIII-K |
| `data/e1_equivalence.json` | VIII-L |
| `revision/out/e3_sim_learning_curve.csv` | VIII-L (learning curves in simulation) |
| `revision/out/e4_sim_uncertainty.csv`, `e4b_robust.csv` | VIII-N |
| `revision/out/e5_reruns/` (five reruns of the prototype benchmark) | X-B |
| `revision/out/final_turn_Ticket_HDService_Service_p75.json` (manager) | IX-C (manager ratings, matched per turn) |
| `revision/out/e1_uci.json` (confounding, discriminant), `uci_single_handler.json`, `men_turn_extra.json` | IX-C, IX-D (leakage, blocking, complexity) |
| `revision/out/e1_uci.json` (fairness), `men_turn_extra.json` (fairness) | IX-E |
| `revision/out/e6/` (including `llm_breakdown.json`) | X-C |
| `data/results.json`, `data/revision_results.json` | summary statistics of the original version |

## Environment

Original simulation: Python 3.12.3, versions pinned in `requirements-sim.txt`.
Revision analyses: Python 3.13, versions pinned in `requirements-revision.txt`.
The two environments pin different SciPy versions (pyGAM requires SciPy below 1.17), so install them in separate virtual environments. `requirements.txt` explains this and, on its own, installs only the revision environment.
