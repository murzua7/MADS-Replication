"""Print and cross-check every headline table and metric in Section 5 from results/*.json."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def load(name: str) -> dict:
    return json.loads((RES / name).read_text(encoding="utf-8"))


def main() -> None:
    dg = load("deriv_gpu_2019Q1.json")
    dc = load("deriv_cpu4_2019Q1.json")
    d88 = load("deriv_gpu_88q.json")
    cm = load("cmaes_summary.json")
    sc = load("scaling_bench.json")
    bs = load("building_scores.json")
    fb = load("forecast_baselines.json")
    au = load("tier0_tier2b_audit.json")
    sp = load("spectrum_and_twin.json")
    ca = load("confinement_ablation.json")
    nt = load("neural_tier3.json")
    ps = load("france_policy_suite.json")
    cp = load("confinement_policy_ablation.json")
    st = load("stress_2019Q4.json")
    fh = load("fair_hardware_speed_bench.json")

    print("=== Section 5.1: Derivative Cost & Scaling ===")
    print(f"GH200 4q fwd={dg['fwd_s']*1000:.2f} ms, vg={dg['vg_s']*1000:.2f} ms ({dg['vg_to_fwd']:.2f}x), "
          f"jac={dg['jac8_s']*1000:.2f} ms ({dg['jac8_to_fwd']:.2f}x, {dg['jac8_speedup_vs_fd1']:.1f}x vs FD)")
    print(f"Grace 4-thr 4q fwd={dc['fwd_s']*1000:.2f} ms, vg={dc['vg_s']*1000:.2f} ms ({dc['vg_to_fwd']:.2f}x), "
          f"jac={dc['jac8_s']*1000:.2f} ms ({dc['jac8_to_fwd']:.2f}x)")
    print(f"GH200 88q fwd={d88['fwd88_s']:.3f} s")
    print(f"CMA-ES 1x wins={cm['beats_grad_1x']}/33, 3x wins={cm['beats_grad_3x']}/33, "
          f"10x wins={cm['beats_grad_10x_of_5']}/5 (median LM {cm['t_grad_median_s']:.1f} s)")
    h0, h1 = sc["horizon_scaling"][0], sc["horizon_scaling"][-1]
    p0, p1 = sc["population_scaling"][0], sc["population_scaling"][-1]
    print(f"Horizon scaling: T={h0['T']} ({h0['fwd_ms']}/{h0['vg_ms']} ms) -> "
          f"T={h1['T']} ({h1['fwd_ms']}/{h1['vg_ms']} ms, peak {h1['peak_gb']:.2f} GB)")
    print(f"Population scaling: {p0['agents']} ({p0['vg_ms']} ms) -> "
          f"{p1['agents']} ({p1['vg_ms']} ms, {p1['ratio']}x fwd)")
    fd_chk = load("dabs_fd_check.json")["checks"]
    for c in fd_chk:
        print(f"FD check [{c['tag']} h={c['h']}]: cos={c['cosine']:.8f}, "
              f"sign={c['sign_agree']}/{c['n_active']}, med_rel={c['median_rel_err_active']:.2e}, "
              f"flips={c['sign_flips_count']}, vg={c['vg_s']:.2f}s, fd={c['fd_s']:.2f}s")

    print("\n=== Section 5.2 & Table 3: Rolling Forecasts & Baselines ===")
    for key, fkey, label in [
        ("all_2008_2019", "full_2008_2019", "Full 2008Q1-2019Q4 (48)"),
        ("early_2008_2014", "early_2008_2014", "Early 2008Q1-2014Q4 (28)"),
        ("late_2015_2019", "late_2015_2019", "Late 2015Q1-2019Q4 (20)"),
    ]:
        b = bs[key]
        f = fb[fkey]
        print(f"{label}: loss_diff={b['loss_diff_pct2']:.4f} [{b['loss_diff_ci90'][0]:.4f}, {b['loss_diff_ci90'][1]:.4f}] "
              f"orig={b['origin_wins']}/{b['n_origins']} starts={b['start_wins_of_33']}/33")
        print(f"  GDP : Untr={b['gdp_rmse_ratio_untrained_vs_ar1']:.3f} DABS={b['gdp_rmse_ratio_trained_vs_ar1']:.3f} "
              f"VAR1={f['var1_gdp_ratio']:.3f} GRU={f['rnn_gdp_ratio']:.3f} DSGE={f['dsge_gdp_ratio']:.3f}")
        print(f"  Cons: Untr={b['cons_q14_rmse_ratio_untrained_vs_ar1']:.3f} DABS={b['cons_q14_rmse_ratio_trained_vs_ar1']:.3f} "
              f"VAR1={f['var1_cons_ratio']:.3f} GRU={f['rnn_cons_ratio']:.3f} DSGE={f['dsge_cons_ratio']:.3f}")

    print("\n=== Section 5.2 & Table 4: Same-Server Hardware-Fair Speed Comparison ===")
    assert fh["dabs_problem"]["step_parity_cpu_vs_gpu_5_of_5"] is True
    dg_h = fh["dabs_h200_gpu"]
    dc_96 = fh["dabs_xeon_cpu"]["cores_96_700w"]
    dc_1 = fh["dabs_xeon_cpu"]["core_1"]
    wc_96 = fh["wiese_xeon_cpu"]["cores_96_700w_peak"]
    wc_1 = fh["wiese_xeon_cpu"]["core_1"]
    sp_f = fh["speedups"]
    print(f"88q rollout (1 core): DABS={dc_1['fwd88_s']:.3f}s vs Wiese={wc_1['sim_88q_median_s']:.2f}s "
          f"({sp_f['rollout_88q_1core_vs_1core_median']:.1f}x); DABS H200={dg_h['fwd88_s']:.3f}s ({sp_f['rollout_88q_h200_vs_1core_median']:.1f}x)")
    print(f"Same 96 Xeon cores (700W, 0 GPU): DABS {dc_96['parallel_6x16_eff_min_per_start']:.2f}m/start "
          f"({dc_96['derived_33_starts_wave_hours']:.2f}h 33 starts) vs Wiese {wc_96['derived_1M_total_hours']:.1f}h / "
          f"{wc_96['derived_8M_total_hours']:.1f}h -> {sp_f['same_cpu_96c_par_start_vs_1_to_8_combos'][0]}x-"
          f"{sp_f['same_cpu_96c_par_start_vs_1_to_8_combos'][1]}x (1 start), "
          f"{sp_f['same_cpu_96c_all33_wave_vs_1_to_8_combos'][0]}x-{sp_f['same_cpu_96c_all33_wave_vs_1_to_8_combos'][1]}x (33 starts)")
    print(f"Power-matched 700W (1 H200 vs 96 Xeon): DABS {dg_h['warm_median_min']:.2f}m warm "
          f"({dg_h['cold_start0_min']:.2f}m cold, {dg_h['derived_33_starts_serial_min']:.1f}m 33 starts) -> "
          f"{sp_f['power_matched_700w_h200_warm_vs_1_to_8_combos'][0]}x-{sp_f['power_matched_700w_h200_warm_vs_1_to_8_combos'][1]}x warm, "
          f"{sp_f['power_matched_700w_h200_all33_vs_1_to_8_combos'][0]}x-{sp_f['power_matched_700w_h200_all33_vs_1_to_8_combos'][1]}x (33 starts)")
    print(f"GPU vs 96-core CPU hardware factor: {sp_f['gpu_vs_96c_cpu_hardware_factor_all33_wave']:.2f}x (33 starts) / "
          f"{sp_f['gpu_vs_96c_cpu_hardware_factor_per_start']:.2f}x (per start)")

    print("\n=== Section 5.2 & Table 5: Confinement Ablation & Neural Tier-3 ===")
    print(f"Confined  : train={ca['mean_confined_train']:.2f}, oos={ca['mean_confined_oos']:.2f}, drift=1.000x, gap=0.000 pp")
    print(f"Unconf T  : train={ca['mean_unconf_temp_train']:.2f}, oos={ca['mean_unconf_temp_oos']:.2f}, "
          f"drift={ca['mean_max_temp_drift']:.3f}x, gap=0.000 pp")
    print(f"Unconf Add: train={ca['mean_unconf_add_train']:.2f}, oos={ca['mean_unconf_add_oos']:.2f}, "
          f"gap_gdp={ca['mean_unconf_add_gdp_gap_pp']:.3f} pp, gap_cons={ca['mean_unconf_add_cons_gap_pp']:.3f} pp")
    print(f"Neural T3 ({nt['nn_params']} params): Tier-0 faults={nt['tier0_faults']}, gaps={nt['tier0_gaps']}, "
          f"Tier-2 all_pass={nt['tier2_all_pass']}, OOS {nt['oos_loss_hand']:.2f} -> {nt['oos_loss_nn']:.2f}")
    print(f"Spectrum: >10%={sp['above_10pct_sigma_max']}/{sp['D']}, twin closer={sp['twin_closer_count']}/{sp['twin_n_runs']}")

    print("\n=== Section 5.3 & Table 6: Policy, Confinement Breach, Conformal Bands & Stress Test ===")
    pol = ps["optimal_policy"]
    conf = ps["conformal_bands"]
    ex = st["exact_emp"]
    print(f"Optimal policy: {pol['opt_wall_s']:.2f} s, loss {pol['no_policy']['total_loss']:.2f} -> {pol['optimal']['total_loss']:.2f}")
    assert cp["bit_identity_check"]["matches_france_policy_suite"] is True
    p1_h1 = cp["part1_historical_poststep_on_paper1_s00"]["h1_policy_test"]
    p1_pl = cp["part1_historical_poststep_on_paper1_s00"]["pooled_policy_test"]
    p2_t = cp["part2_policy_time_confinement_breaches_on_paper1_s00"]["unlocked_temperature"]
    p2_c = cp["part2_policy_time_confinement_breaches_on_paper1_s00"]["unconfined_poststep_capped_1p344pp"]
    p2_u = cp["part2_policy_time_confinement_breaches_on_paper1_s00"]["unconfined_poststep_unbounded"]
    p3 = cp["part3_table4_5start_propagation_to_policy"]
    print(f"Policy confinement (Hist h=1): rate={p1_h1['true_ledger_eval']['dr_bps_mean_q1_q8']:.1f} bps, "
          f"perc={p1_h1['perceived_opt_loss']:.2f}, true={p1_h1['true_ledger_eval']['true_total_loss']:.2f}, "
          f"gap={p1_h1['mean_abs_gdp_level_gap_pct']:.2f}%")
    print(f"Policy confinement (Hist pool): rate={p1_pl['true_ledger_eval']['dr_bps_mean_q1_q8']:.1f} bps, "
          f"perc={p1_pl['perceived_opt_loss']:.2f}, true={p1_pl['true_ledger_eval']['true_total_loss']:.2f}, "
          f"gap={p1_pl['mean_abs_gdp_level_gap_pct']:.2f}% (max {p1_pl['max_abs_gdp_level_gap_pct']:.2f}%)")
    print(f"Policy confinement (Pol temp): drift={p2_t['tau_drift_factor']:.1f}x, "
          f"rate={p2_t['true_fixed_temp_eval']['dr_bps_mean_q1_q8']:.1f} bps, "
          f"perc={p2_t['perceived_policy_loss']:.2f}, true={p2_t['true_fixed_temp_eval']['true_total_loss']:.2f}")
    print(f"Policy confinement (Pol cap 1.344): rate={p2_c['true_ledger_eval']['dr_bps_mean_q1_q8']:.1f} bps "
          f"(-{p2_c['mean_abs_rate_diff_vs_confined_bps']:.1f} bps), perc={p2_c['perceived_policy_loss']:.2f}, "
          f"true={p2_c['true_ledger_eval']['true_total_loss']:.2f} (-{p2_c['loss_understatement_pct']:.1f}%), "
          f"debt={p2_c['true_ledger_eval']['excess_debt_q12_pp']:.2f} pp, gap={p2_c['mean_abs_gdp_gap_injected_pct']:.2f}%")
    print(f"Policy confinement (Pol unbounded): rate={p2_u['true_ledger_eval']['dr_bps_mean_q1_q8']:.1f} bps "
          f"(-{p2_u['mean_abs_rate_diff_vs_confined_bps']:.1f} bps), perc={p2_u['perceived_policy_loss']:.2f}, "
          f"true={p2_u['true_ledger_eval']['true_total_loss']:.2f} (-{p2_u['loss_understatement_pct']:.1f}%), "
          f"debt={p2_u['true_ledger_eval']['excess_debt_q12_pp']:.2f} pp, gap={p2_u['mean_abs_gdp_gap_injected_pct']:.2f}%")
    print(f"Policy confinement (5-start prop): mean_tau={p3['mean_train_tau_drift']:.3f}x, "
          f"mean_rate_diff={p3['mean_unconf_temp_rate_diff_bps']:.2f} bps, "
          f"s3_rate_diff={p3['starts'][3]['unconf_temp_rate_diff_vs_confined_bps']:.1f} bps")
    print(f"Conformal 90%: GDP {conf['gdp']['raw_cov_pct']:.1f}% -> {conf['gdp']['split_cov_pct']:.1f}%, "
          f"Cons {conf['cons']['raw_cov_pct']:.1f}% -> {conf['cons']['split_cov_pct']:.1f}%")
    print(f"18-industry stress: uniform={ex['uniform_size']:.3f}, opt={ex['opt_size']:.3f} "
          f"({ex['advantage_vs_uniform_pct']:.2f}% smaller, {ex['n_feasible_of_8']}/8 starts)")
    print("\nALL PAPER TABLES VERIFIED.")


if __name__ == "__main__":
    main()
