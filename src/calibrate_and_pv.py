"""
Pixel-to-meter calibration, deterministic & 10,000-trial Monte Carlo error propagation
(Table 12, Fig. 15), parametric usability sensitivity (Table 13, Fig. 16), and
2D morphological setback & discrete rectangular PV module packing (Table 14, Fig. 17).
Runs on CPU without requiring GPU training.
"""

import argparse
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

L_REF = 66.24          # Longitudinal reference roof length from Google Maps (m)
W_REF = 14.94          # Reference roof width from Google Maps (m)
A_GMAPS = 989.63       # Google Maps reference area (m^2)
PANEL_L = 1.762        # Module length (m)
PANEL_W = 1.134        # Module width (m)
PANEL_AREA = PANEL_L * PANEL_W
PANEL_P_WP = 485.0     # Nominal DC peak rating per module (Wp)

CASES = {
    "40 m (Image Stitching)": {"N_p": 207236, "W_p": 936},
    "45 m (Single Image)": {"N_p": 1994950, "W_p": 2996},
}


def pack_pv_panels_on_mask(binary_mask, m_per_px, setback_m=0.5, row_gap_m=0.30, col_gap_m=0.05, orientation="landscape"):
    mask_u8 = (binary_mask > 0).astype(np.uint8)
    setback_px = max(1, int(round(setback_m / m_per_px)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * setback_px + 1, 2 * setback_px + 1))
    safe_mask = cv2.erode(mask_u8, kernel)

    contours, _ = cv2.findContours(safe_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0, safe_mask, []

    largest = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(largest)
    (cx, cy), (rw, rh), angle = rect
    if rw < rh:
        angle += 90.0

    h, w = safe_mask.shape
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    M_inv = cv2.invertAffineTransform(M)
    rot_safe = cv2.warpAffine(safe_mask, M, (w, h), flags=cv2.INTER_NEAREST)

    ys, xs = np.where(rot_safe > 0)
    if len(xs) == 0:
        return 0, safe_mask, []
    x_min, x_max, y_min, y_max = xs.min(), xs.max(), ys.min(), ys.max()

    if orientation == "landscape":
        pw_px, ph_px = int(round(PANEL_L / m_per_px)), int(round(PANEL_W / m_per_px))
    else:
        pw_px, ph_px = int(round(PANEL_W / m_per_px)), int(round(PANEL_L / m_per_px))

    gx_px = max(1, int(round(col_gap_m / m_per_px)))
    gy_px = max(1, int(round(row_gap_m / m_per_px)))

    placed_polys = []
    y = y_min
    while y + ph_px <= y_max:
        x = x_min
        while x + pw_px <= x_max:
            patch = rot_safe[y : y + ph_px, x : x + pw_px]
            if patch.shape == (ph_px, pw_px) and patch.all():
                corners = np.array(
                    [[x, y, 1], [x + pw_px, y, 1], [x + pw_px, y + ph_px, 1], [x, y + ph_px, 1]], dtype=np.float32
                )
                placed_polys.append((M_inv @ corners.T).T.astype(np.int32))
                x += pw_px + gx_px
            else:
                x += max(2, pw_px // 4)
        y += ph_px + gy_px

    return len(placed_polys), safe_mask, placed_polys


def main():
    parser = argparse.ArgumentParser(description="Run calibration uncertainty, usability sensitivity, and 2D PV packing.")
    parser.add_argument("--out-dir", default="./outputs", help="Output directory for CSVs and 300 DPI PNGs.")
    parser.add_argument("--seg-sigma", type=float, default=0.069169, help="1-sigma relative segmentation area std.")
    parser.add_argument("--mc-trials", type=int, default=10000, help="Number of Monte Carlo trials.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for Monte Carlo simulation.")
    args = parser.parse_args()

    table_dir = os.path.join(args.out_dir, "tables")
    fig_dir = os.path.join(args.out_dir, "figures_300dpi")
    os.makedirs(table_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    # 1. Deterministic Calibration Sensitivity
    det_rows = []
    for case_name, vals in CASES.items():
        N_p, W_p = vals["N_p"], vals["W_p"]
        A_nom = N_p * (L_REF / W_p) ** 2
        for dL_pct in [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]:
            A_pert = N_p * ((L_REF * (1 + dL_pct / 100.0)) / W_p) ** 2
            det_rows.append(
                {
                    "Case": case_name,
                    "Source": "Ref Length L (%)",
                    "Perturbation": f"{dL_pct:+.1f}%",
                    "Area_m2": round(A_pert, 2),
                    "Delta_from_Nominal_%": round((A_pert - A_nom) / A_nom * 100, 2),
                    "Rel_Dev_vs_GMaps_%": round(abs(A_pert - A_GMAPS) / A_GMAPS * 100, 2),
                }
            )
        for dW_px in [-20, -10, -5, 5, 10, 20]:
            A_pert = N_p * (L_REF / (W_p + dW_px)) ** 2
            det_rows.append(
                {
                    "Case": case_name,
                    "Source": "Mask Width Wp (px)",
                    "Perturbation": f"{dW_px:+d} px",
                    "Area_m2": round(A_pert, 2),
                    "Delta_from_Nominal_%": round((A_pert - A_nom) / A_nom * 100, 2),
                    "Rel_Dev_vs_GMaps_%": round(abs(A_pert - A_GMAPS) / A_GMAPS * 100, 2),
                }
            )
        for tilt_deg in [2, 5, 8, 10]:
            A_pert = A_nom * np.cos(np.deg2rad(tilt_deg))
            det_rows.append(
                {
                    "Case": case_name,
                    "Source": "Off-Nadir Tilt (deg)",
                    "Perturbation": f"{tilt_deg} deg",
                    "Area_m2": round(A_pert, 2),
                    "Delta_from_Nominal_%": round((A_pert - A_nom) / A_nom * 100, 2),
                    "Rel_Dev_vs_GMaps_%": round(abs(A_pert - A_GMAPS) / A_GMAPS * 100, 2),
                }
            )
    pd.DataFrame(det_rows).to_csv(os.path.join(table_dir, "exp4b_calibration_sensitivity.csv"), index=False)

    # 2. Monte Carlo Joint Uncertainty
    rng = np.random.default_rng(args.seed)
    mc_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=300)
    for idx, (case_name, vals) in enumerate(CASES.items()):
        N_p, W_p = vals["N_p"], vals["W_p"]
        A_nom = N_p * (L_REF / W_p) ** 2
        N_sim = N_p * rng.normal(1.0, args.seg_sigma, args.mc_trials)
        L_sim = L_REF * rng.normal(1.0, 0.01, args.mc_trials)
        W_sim = W_p + rng.normal(0.0, 5.0, args.mc_trials)
        tilt_sim = np.abs(rng.normal(0.0, 2.0, args.mc_trials))
        A_sim = N_sim * (L_sim / W_sim) ** 2 * np.cos(np.deg2rad(tilt_sim))

        ci_lo, ci_hi = np.percentile(A_sim, [2.5, 97.5])
        p_u5 = float((np.abs(A_sim - A_GMAPS) / A_GMAPS * 100.0 < 5.0).mean() * 100.0)
        mc_rows.append(
            {
                "Case": case_name,
                "Nominal_Area_m2": round(A_nom, 2),
                "MC_Mean_m2": round(float(A_sim.mean()), 2),
                "MC_Std_m2": round(float(A_sim.std()), 2),
                "CI_95%_Low_m2": round(float(ci_lo), 2),
                "CI_95%_High_m2": round(float(ci_hi), 2),
                "Prob_Error_Under_5%": round(p_u5, 1),
            }
        )
        axes[idx].hist(A_sim, bins=45, color="#2b5c8f" if idx == 0 else "#2e8b57", alpha=0.75, edgecolor="white")
        axes[idx].axvline(A_GMAPS, color="#dc2626", lw=2, ls="--", label=f"Google Maps Ref ({A_GMAPS:.2f} m²)")
        axes[idx].axvline(A_nom, color="black", lw=1.8, label=f"Nominal Est. ({A_nom:.2f} m²)")
        axes[idx].axvspan(ci_lo, ci_hi, color="gold", alpha=0.2, label=f"95% CI [{ci_lo:.1f}, {ci_hi:.1f}]")
        axes[idx].set_xlabel(r"Simulated Rooftop Area ($\mathrm{m}^2$)")
        axes[idx].set_ylabel(f"Frequency ({args.mc_trials:,} trials)")
        axes[idx].set_title(f"{case_name}\nP(|Dev.| < 5%) = {p_u5:.1f}%")
        axes[idx].legend(fontsize=8)
        axes[idx].grid(True, alpha=0.3)

    pd.DataFrame(mc_rows).to_csv(os.path.join(table_dir, "exp4b_monte_carlo_uncertainty.csv"), index=False)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig_exp4b_calibration_monte_carlo_300dpi.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # 3. Usability Sensitivity (kWp)
    area_est = {"Google Maps (Ref)": A_GMAPS, "40 m (Stitched)": 1037.90, "45 m (Single Image)": 975.19}
    usab_rows = []
    for u in [0.60, 0.65, 0.70, 0.75, 0.80, 0.85]:
        row = {"Usability_Ratio": u}
        for name, area in area_est.items():
            usable = area * u
            n_p = int(np.floor(usable / PANEL_AREA))
            row[f"{name}_Usable_m2"] = round(usable, 2)
            row[f"{name}_Panels"] = n_p
            row[f"{name}_kWp"] = round(n_p * PANEL_P_WP / 1000.0, 2)
        usab_rows.append(row)
    pd.DataFrame(usab_rows).to_csv(os.path.join(table_dir, "exp5a_usability_ratio_sensitivity.csv"), index=False)

    # 4. 2D Geometric Panel Packing on V7@UTP footprint (66.24 m x 14.94 m)
    m_per_px = 0.05
    w_sim, h_sim = int(round(L_REF / m_per_px)) + 80, int(round(W_REF / m_per_px)) + 80
    mask = np.zeros((h_sim, w_sim), dtype=np.uint8)
    mask[40 : 40 + int(round(W_REF / m_per_px)), 40 : 40 + int(round(L_REF / m_per_px))] = 1

    pack_rows = []
    for sb in [0.5, 1.0]:
        for rg in [0.05, 0.30, 0.60]:
            for orient in ["landscape", "portrait"]:
                n_p, _, _ = pack_pv_panels_on_mask(mask, m_per_px, setback_m=sb, row_gap_m=rg, col_gap_m=0.05, orientation=orient)
                pack_rows.append(
                    {
                        "Setback_m": sb,
                        "Row_Gap_m": rg,
                        "Orientation": orient,
                        "Packed_Panels": n_p,
                        "Effective_Usability_%": round((n_p * PANEL_AREA) / A_GMAPS * 100, 1),
                        "PV_Capacity_kWp": round(n_p * PANEL_P_WP / 1000.0, 2),
                    }
                )
    pd.DataFrame(pack_rows).to_csv(os.path.join(table_dir, "exp5b_geometric_panel_packing.csv"), index=False)
    print(f"Saved calibration, Monte Carlo, usability, and 2D panel-packing outputs -> {args.out_dir}")


if __name__ == "__main__":
    main()
