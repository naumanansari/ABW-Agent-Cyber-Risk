# Tracking: every reported number -> script -> output file

Package ABW_Supplementary_v2, revised manuscript Access-2026-49168. All items below are approved by the
authors and inserted in the manuscript and the response letter. `revision/check_consistency.py` recomputes
each key number from the result files and confirms that it appears in both texts (62 checks, 0 failures at release).

| Paper location | Number(s) | Script (revision/) | Output (revision/out/) |
|---|---|---|---|
| IX-A, Table 10 | UCI inputs, per ticket | realdata.py, build_features.py | uci_feat.pkl (not shipped; regenerate) |
| IX-A, Table 10 | Mendeley inputs, per engineer turn (50,471 turns, 220 engineers) | mendeley_turns.py | men_turn_feat.pkl (not shipped; regenerate) |
| IX-B, Table 11, Fig. 9 | Same-severity AUC: synthetic 0.552 -> 0.627; UCI 0.500 -> 0.691; Mendeley 0.500 -> 0.727 | code/ (original); e1_analysis.py; mendeley_turns.py; make_fig_same_severity.py | ../data/severity_stratified.csv; e1_uci.json (heldout.*.band_auc); final_turn_Ticket_HDService_Service_p75.json |
| IX-B, Table 11 | Overall AUC: UCI 0.571 / 0.732; Mendeley 0.425 / 0.510 | e1_analysis.py; mendeley_turns.py | e1_uci.json; final_turn json |
| VI-B, IX-B, Table 11 | Fitted behavior share: UCI 0.68 (0.58-0.76); Mendeley 0.80 | e1_analysis.py; mendeley_turns.py | e1_uci.json (calibration.wb_hat); final_turn json (fitted_behavior_share) |
| IX-B, Table 11 | Fitted models: UCI logistic 0.775, GAM 0.768, tuned GBM 0.776 (40 candidates); Mendeley 0.801 / 0.801 / 0.808 (same 40-candidate search) | e1_analysis.py; mendeley_turns.py | e1_uci.json; final_turn json |
| IX-B | Mendeley L alone 0.79; W 0.48 | mendeley_turns.py | final_turn json |
| Fig. S1 (figS1_learning_curves.png) | Learning curves (UCI per ticket; Mendeley per turn) | e1_analysis.py; mendeley_turns_lc.py; make_figures_rev.py | e1_uci_learning_curve.csv; men_turn_learning_curve.csv |
| IX-C | Manager ratings vs B: rho -0.52 (zeros excluded, 265 turns, 49 engineers); -0.27 (kept, 321 turns) | mendeley_turns.py | final_turn json (manager) |
| IX-C | UCI blocked-ticket check: B AUC 0.65 blocked vs 0.78 unblocked | e1_analysis.py | e1_uci.json (discriminant) |
| IX-C | UCI single-handler check: 0.779 on 4,810 tickets (0.732 all) | uci_single_handler.py | uci_single_handler.json |
| IX-D | UCI blocking +36.4 pp; complexity +18.6 pp per log unit; load excess 0.065 (0.027-0.103) | e1_analysis.py | e1_uci.json (confounding) |
| IX-D, VIII-N | Mendeley load excess 0.040 (0.026-0.055) = 4.0 points | mendeley_turns_extra.py | men_turn_extra.json |
| IX-E | UCI fairness: B 0.31 vs 0.18; flags 28.5% vs 11.6%; AUC 0.65 vs 0.77; adjusted gap 0.052 | e1_analysis.py | e1_uci.json (fairness) |
| IX-E | Mendeley fairness: B 0.17 vs 0.13; adjusted gap 0.009; flags 40% vs 36%; interaction p = 0.19 | mendeley_turns_extra.py | men_turn_extra.json |
| VIII-O, Table S1 | Planted cause: design 0.574; refitted 0.604 / 0.688 / 0.730; EBM 0.688; GBM 0.663; corrected recall 0.90 vs 0.46 | e2_semisynth.py; make_supplement.py | e2_semisynth.json |
| VIII-N, Fig. 8 (fig8_confounding_correction.png) | Leakage check (simulation): gamma-hat 0.001 / 0.096 / 0.190 / 0.283 / 0.469; recall 4.9% -> 76.5% | e34_sim.py e4; e4_robust.py; make_figures_rev.py | e4_sim_uncertainty.csv; e4b_robust.csv |
| VIII-L, Table 7 | Simulation baselines (30 seeds) | e34_sim.py e3 | e3_sim.json; e3_sim_models.csv |
| X-B, Table 12 | Prototype: 92 / 112 items/s; p50 10.4 ms; 12.8% withheld at 20% faults; 54 escalations, all reviewed; 100% audit replay | prototype/run_benchmark.py | e5_prototype.json |
| X-B (text after Table 12) | Five reruns: 4-15 failed after retry, withheld 12.25-13.10%, decisions 99.9-100%, contributor 91.6-92.5%, 52-54 escalations at 20% faults | prototype/run_benchmark.py | e5_reruns/e5_prototype_rerun1-5.json |
| X-C | LLM (gemini-3.1-flash-lite, temperature 0, 250 cases, 28 Nov 2026): 24.8% pass all; 74.4% no correct R'; 3.6% contributor wrong/missing; 4.4% severity called "risk score"; 0 invented numbers / wrong decisions / personal judgments; 40/40 counterfactual pairs consistent | prototype/rationale_study.py; llm_breakdown.py | e6/rationale_gemini_gemini-3.1-flash-lite.jsonl, _summary.json, llm_breakdown.json |
| X-C | Checker validation 99.6-100% | prototype/validate_checker.py | e6/checker_validation.json |

Notes
* The 4.4% counts rationales that used the phrase "risk score" for the severity value where R' differs from it. A further 1.6% used "risk level" for the severity value; `llm_breakdown.json` reports both.
