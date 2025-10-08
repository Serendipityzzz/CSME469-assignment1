
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, sys
import argparse
import math
from dataclasses import dataclass
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from utils import load_mrclam_ds0, sample_mrclam_dataset
from utils import rectify_pi, step_integration
from utils import Pose2D, MotionNoise, MeasNoise


from filters import pf_step
from filters import estimate_process_noise, estimate_measurement_noise
"""
Usage:
    python run.py \
        --control ./ds0/ds0_Control.dat \
        --groundtruth ./ds0/ds0_Groundtruth.dat \
        --landmarks ./ds0/ds0_Landmark_Groundtruth.dat \
        --barcodes ./ds0/ds0_Barcodes.dat \
        --measurements ./ds0/ds0_Measurement.dat \
        --outdir ./output \
"""

def simulate_test_commands(outdir: str):
    """Run the example commands in Q2"""
    init = Pose2D(0.0, 0.0, 0.0)
    cmds = [
        {"v": 0.5, "omega": 0.0, "t": 1.0},
        {"v": 0.0, "omega": -0.5/math.pi, "t": 1.0},
        {"v": 0.5, "omega": 0.0, "t": 1.0},
        {"v": 0.0, "omega": 0.5/math.pi, "t": 1.0},
        {"v": 0.5, "omega": 0.0, "t": 1.0},
    ]

    poses = [init]
    p = init
    for c in cmds:
        p = step_integration(p, c["v"], c["omega"], c["t"])
        p = Pose2D(p.x, p.y, rectify_pi(p.theta))
        poses.append(p)

    df = pd.DataFrame(
        {
            "step": [0, 1, 2, 3, 4, 5],
            "v(m/s)": [0.0] + [c["v"] for c in cmds],
            "omega(rad/s)": [0.0] + [c["omega"] for c in cmds],
            "t(s)": [0.0] + [c["t"] for c in cmds],
            "x(m)": [p.x for p in poses],
            "y(m)": [p.y for p in poses],
            "theta(rad)": [p.theta for p in poses],
        }
    )
    print("\n=== Motion model test results ===")
    print(df.to_string(index=False))
    
    # Plot the trajectory
    plt.figure()
    # plt.plot(df["x(m)"], df["y(m)"], marker='o')
    plt.plot(df["x(m)"], df["y(m)"], marker='o', linestyle='-', label='Trajectory')
    arrow_length = 0.2

    x_old = math.nan
    y_old = math.nan
    for i, row in df.iterrows():
        x = row["x(m)"]
        y = row["y(m)"]
        theta = row["theta(rad)"]
        step = int(row["step"])

        if x == x_old and y == y_old:
            plt.text(x, y - 0.05, str(step), fontsize=9, ha='center', va='bottom')
        else:
            plt.text(x, y + 0.05, str(step), fontsize=9, ha='center', va='bottom')
        
        dx = arrow_length * np.cos(theta)
        dy = arrow_length * np.sin(theta)
        
        plt.arrow(x, y, dx, dy, head_width=0.08, head_length=0.1, fc='red', ec='red')
        x_old = x
        y_old = y

    os.makedirs(outdir, exist_ok=True)    
    plt.axis("equal")
    plt.title("Robot Trajectory with Orientation")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.grid(True)
    plt.legend()
    fig_name = f"{outdir}/motion_model_trajectory.png"
    plt.savefig(fig_name, dpi=200, bbox_inches="tight")
    print(f"\nSaved trajectory plot to: {fig_name}")
    plt.show(block=False)
    # plt.close()
    return df


def dead_reckon_vs_groundtruth(dataset_dir: str, outdir: str, sample_time: float = 0.02):
    """
    Load ds0 via utils, synchronize to a uniform grid, propagate controls only,
    and compare the dead-reckoned path to ground truth.
    """
    os.makedirs(outdir, exist_ok=True)

    # 1. Load + synchronize
    barcodes, landmarks, Robots = load_mrclam_ds0(dataset_dir)
    Robots_s, T, t_grid = sample_mrclam_dataset(Robots, sample_time=sample_time)

    G = Robots_s["G"]  # [t, x, y, theta] on grid, G means Groundtruth
    O = Robots_s["O"]  # [t, v, w] on grid, O means Odometry (controls)

    # 2. Initialize from the first GT pose
    x0, y0, th0 = G[0, 1], G[0, 2], G[0, 3]
    p = Pose2D(float(x0), float(y0), float(th0))

    # 3. Propagate using piecewise-constant controls per grid step
    xs = np.zeros((T, 4), dtype=float)  # [time, x, y, theta]
    xs[0, :] = [t_grid[0], p.x, p.y, p.theta]
    for k in range(1, T):
        dt = float(t_grid[k] - t_grid[k-1])  # should equal sample_time
        v = float(O[k, 1])
        w = float(O[k, 2])
        p = step_integration(p, v, w, dt)
        p = Pose2D(p.x, p.y, rectify_pi(p.theta))
        xs[k, :] = [t_grid[k], p.x, p.y, p.theta]

    DR = pd.DataFrame(xs, columns=["time", "x_dr", "y_dr", "theta_dr"])
    GT = pd.DataFrame(G, columns=["time", "x", "y", "theta"])

    cmp = GT.merge(DR, on="time", how="inner")
    dx = cmp["x_dr"] - cmp["x"]
    dy = cmp["y_dr"] - cmp["y"]
    pos_err = np.sqrt(dx**2 + dy**2)
    rmse = float(np.sqrt(np.mean(pos_err**2)))
    mean_err = float(np.mean(pos_err))
    max_err = float(np.max(pos_err))

    metrics = {
        "timesteps": int(T),
        "sample_time": float(sample_time),
        "RMSE_position_m": rmse,
        "Mean_position_error_m": mean_err,
        "Max_position_error_m": max_err,
    }

    cmp.to_csv(f"{outdir}/dead_reckon_vs_gt.csv", index=False)
    pd.DataFrame([metrics]).to_csv(f"{outdir}/dead_reckon_metrics.csv", index=False)

    # 5. Plot the paths
    plt.figure()
    plt.plot(cmp["x"], cmp["y"], label="Ground Truth")
    plt.plot(cmp["x_dr"], cmp["y_dr"], label="Dead-Reckoned")
    plt.axis("equal")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.title("Dead-Reckoned vs Ground Truth (ds0)")
    plt.legend()
    plt.grid(True)
    fig_path = f"{outdir}/dead_reckoned_vs_groundtruth.png"
    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close()

    print("\n=== Dead-Reckoning vs Ground Truth (controls only) ===")
    print(pd.DataFrame([metrics]).to_string(index=False))
    print(f"\nSaved: {fig_path}")
    print(f"       {outdir}/dead_reckon_vs_gt.csv")
    print(f"       {outdir}/dead_reckon_metrics.csv")
    return metrics


def test_measurement_model(dataset_dir: str, outdir: str):
    """
    Predict (range, bearing) to specific landmarks from given poses using
    Landmark_Groundtruth and (optionally) Barcodes mapping.
    Saves a CSV of results to `outdir`.
    """
    os.makedirs(outdir, exist_ok=True)

    barcodes, landmarks, Robots = load_mrclam_ds0(dataset_dir)

    # landmarks: [subject_id, x, y, x_sd, y_sd]
    lm_xy = {int(row[0]): (float(row[1]), float(row[2])) for row in landmarks}
    # barcodes: [subject_id, barcode_id]  (normalized by loader)
    barcode_to_subject = {int(b): int(s) for s, b in barcodes}
    subject_to_barcode = {int(s): int(b) for s, b in barcodes}

    def predict_range_bearing_pose(pose_xyz, lm_xy_tuple):
        x, y, th = float(pose_xyz[0]), float(pose_xyz[1]), float(pose_xyz[2])
        lx, ly = float(lm_xy_tuple[0]), float(lm_xy_tuple[1])
        dx, dy = lx - x, ly - y
        r = float(np.hypot(dx, dy))
        phi = float(rectify_pi(np.arctan2(dy, dx) - th))
        return r, phi

    tests = [
        ((2.0, 3.0, 0.0), 6),
        ((0.0, 3.0, 0.0), 13),
        ((1.0, -2.0, 0.0), 17),
    ]

    rows = []
    for (x, y, th), ident in tests:
        subj = int(ident)
        # If ident were a barcode, map to subject:
        if subj not in lm_xy and subj in barcode_to_subject:
            subj = barcode_to_subject[subj]
        if subj not in lm_xy:
            raise ValueError(f"Identifier {ident} cannot be mapped to a known landmark subject.")
        r_hat, phi_hat = predict_range_bearing_pose((x, y, th), lm_xy[subj])
        rows.append({
            "pose_x": x,
            "pose_y": y,
            "pose_theta_rad": th,
            "input_id": int(ident),
            "subject_id": int(subj),
            "landmark_x": lm_xy[subj][0],
            "landmark_y": lm_xy[subj][1],
            "pred_range_m": r_hat,
            "pred_bearing_rad": phi_hat,
            "pred_bearing_deg": float(np.degrees(phi_hat)),
            "subject_barcode": subject_to_barcode.get(int(subj), None),
        })

    df = pd.DataFrame(rows)
    print("\n=== Measurement model predictions (ds0) ===")
    print(df.to_string(index=False))

    csv_path = os.path.join(outdir, "measurement_model_predictions.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved predictions to: {csv_path}")

    return df


def run_particle_filter(dataset_dir: str,
                        sample_time: float,
                        N: int,
                        Q: MotionNoise,
                        R: MeasNoise,
                        ess_thresh: float = 0.5,
                        seed: int = 0):
    rng = np.random.default_rng(seed)
    barcodes, landmarks, Robots = load_mrclam_ds0(dataset_dir)
    Robots_s, T, t_grid = sample_mrclam_dataset(Robots, sample_time=sample_time)
    G, O, M = Robots_s["G"], Robots_s["O"], Robots_s["M"]
    from collections import defaultdict
    meas_per_t = defaultdict(list)
    t_to_idx = {round(float(t), 6): i for i, t in enumerate(G[:, 0])}
    for (t, subj, r, phi) in M:
        idx = t_to_idx.get(round(float(t), 6))
        if idx is not None:
            meas_per_t[idx].append((int(subj), float(r), float(phi)))
    measurements = [meas_per_t.get(i, []) for i in range(T)]
    subj_to_row = {int(row[0]): row for row in landmarks}
    x0 = G[0, 1:4]
    P0 = np.diag([0.05**2, 0.05**2, np.deg2rad(2.0)**2])
    particles = rng.multivariate_normal(mean=x0, cov=P0, size=N)
    particles[:,2] = rectify_pi(particles[:,2])
    weights = np.full(N, 1.0/N, dtype=float)
    est = np.zeros((T,3), dtype=float)
    for t in range(T):
        u = (O[t,1], O[t,2])
        particles, weights = pf_step(particles, weights, u, sample_time,
                                     measurements[t], landmarks, subj_to_row,
                                     Q, R, ess_thresh)
        est_x = float(np.sum(weights * particles[:,0]))
        est_y = float(np.sum(weights * particles[:,1]))
        s = np.sum(weights * np.sin(particles[:,2]))
        c = np.sum(weights * np.cos(particles[:,2]))
        est_th = float(np.arctan2(s, c))
        est[t] = [est_x, est_y, est_th]
    return est, particles, weights, Robots_s, t_grid


def compare_models_on_simulated_commands(outdir: str,
                                         dt: float = 0.1,
                                         N_particles: int = 200,
                                         rng_seed: int = 0):
    """
    Compare dead-reckoning vs. particle filter on a short synthetic trajectory.
    We simulate a small map (taken from ds0 landmarks), inject motion/measurement noise,
    and generate noisy range-bearing observations, then run:
       - Dead-reckoning (controls only)
       - Particle filter (controls + the noisy measurements)
    Saves plots & CSVs to `outdir` and returns (metrics_dr, metrics_pf).
    """
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(rng_seed)

    # Command sequence 
    cmds = [
        {"v": 0.5, "omega": 0.0,          "T": 1.0},
        {"v": 0.0, "omega": -0.5/math.pi, "T": 1.0},
        {"v": 0.5, "omega": 0.0,          "T": 1.0},
        {"v": 0.0, "omega":  0.5/math.pi, "T": 1.0},
        {"v": 0.5, "omega": 0.0,          "T": 1.0},
    ]
    controls = []
    for c in cmds:
        steps = max(1, int(round(c["T"]/dt)))
        for _ in range(steps):
            controls.append((c["v"], c["omega"]))
    controls = np.asarray(controls, dtype=float)  # shape [T,2]
    T = controls.shape[0]

    barcodes, landmarks, _Robots = load_mrclam_ds0("./ds0")
    lm_list = [(int(row[0]), float(row[1]), float(row[2])) for row in landmarks]
    lm_list = lm_list[:8]
    lm_dict = {sid: (x, y) for sid, x, y in lm_list}

    R = MeasNoise(sigma_r=0.08, sigma_phi=np.deg2rad(0.5))
    Q = MotionNoise(sigma_x=0.05, sigma_y=0.05, sigma_theta=np.deg2rad(2.0))

    true_states = np.zeros((T, 3), dtype=float)
    dead_states = np.zeros((T, 3), dtype=float)

    # initial truth & DR state
    true_pose = Pose2D(0.0, 0.0, 0.0)
    dr_pose   = Pose2D(0.0, 0.0, 0.0)

    true_states[0] = [true_pose.x, true_pose.y, true_pose.theta]
    dead_states[0] = [dr_pose.x,   dr_pose.y,   dr_pose.theta]

    max_range = 9.0
    fov = math.radians(180)  # +/-90 deg FOV around robot x-axis
    measurements = [[] for _ in range(T)]

    def sim_measurements(pose: Pose2D):
        zs = []
        for sid, (lx, ly) in lm_dict.items():
            dx, dy = lx - pose.x, ly - pose.y
            r = math.hypot(dx, dy)
            phi = rectify_pi(math.atan2(dy, dx) - pose.theta)
            if r <= max_range and abs(phi) <= fov/2:
                # Add measurement noise
                z_r = r + rng.normal(0.0, R.sigma_r)
                z_phi = rectify_pi(phi + rng.normal(0.0, R.sigma_phi))
                zs.append((sid, z_r, z_phi))
        return zs

    # Rollout
    for k in range(1, T):
        v_nom, w_nom = controls[k]
        # simulate some execution noise
        v_sim = v_nom + rng.normal(0.0, 0.05 * abs(v_nom))
        w_sim = w_nom + rng.normal(0.0, np.deg2rad(1.0))
        # true next state
        true_pose = step_integration(true_pose, v_sim, w_sim, dt)
        true_pose = Pose2D(true_pose.x, true_pose.y, rectify_pi(true_pose.theta))
        true_states[k] = [true_pose.x, true_pose.y, true_pose.theta]
        # dead-reckoning (no noise)
        dr_pose = step_integration(dr_pose, v_nom, w_nom, dt)
        dr_pose = Pose2D(dr_pose.x, dr_pose.y, rectify_pi(dr_pose.theta))
        dead_states[k] = [dr_pose.x, dr_pose.y, dr_pose.theta]
        # measurements at k (from true state)
        measurements[k] = sim_measurements(true_pose)

    N = N_particles
    P0 = np.diag([0.05**2, 0.05**2, np.deg2rad(2.0)**2])
    particles = rng.multivariate_normal(mean=true_states[0], cov=P0, size=N)
    weights = np.full(N, 1.0/N, dtype=float)

    # Landmarks table as array rows [subject,x,y,x_sd,y_sd] (sd zeros to keep interface simple)
    lm_rows = []
    for sid, (x, y) in lm_dict.items():
        lm_rows.append([sid, x, y, 0.0, 0.0])
    lm_rows = np.asarray(lm_rows, dtype=float)
    subj_to_row = {int(r[0]): r for r in lm_rows}

    est_states = np.zeros((T, 3), dtype=float)
    for k in range(T):
        v, w = controls[k]
        particles, weights = pf_step(particles, weights, (v, w), dt,
                                     measurements[k], lm_rows, subj_to_row,
                                     Q, R, ess_thresh=0.5)
        # state estimate
        est_x = float(np.sum(weights * particles[:, 0]))
        est_y = float(np.sum(weights * particles[:, 1]))
        s = np.sum(weights * np.sin(particles[:, 2]))
        c = np.sum(weights * np.cos(particles[:, 2]))
        est_th = float(np.arctan2(s, c))
        est_states[k] = [est_x, est_y, est_th]

    def pos_err(a, b):
        dx, dy = a[:, 0] - b[:, 0], a[:, 1] - b[:, 1]
        return np.sqrt(dx*dx + dy*dy)

    e_dr  = pos_err(dead_states, true_states)
    e_pf  = pos_err(est_states,  true_states)
    rmse_dr = float(np.sqrt(np.mean(e_dr**2)))
    rmse_pf = float(np.sqrt(np.mean(e_pf**2)))

    metrics = pd.DataFrame([{
        "T": T, "dt": dt,
        "RMSE_pos_DR": rmse_dr,
        "RMSE_pos_PF": rmse_pf,
        "Mean_pos_DR": float(np.mean(e_dr)),
        "Mean_pos_PF": float(np.mean(e_pf)),
        "Max_pos_DR": float(np.max(e_dr)),
        "Max_pos_PF": float(np.max(e_pf)),
    }])
    metrics.to_csv(os.path.join(outdir, "sim_compare_metrics.csv"), index=False)

    # Plot trajectories
    plt.figure()
    plt.plot(true_states[:,0], true_states[:,1], label="True", lw=2)
    plt.plot(dead_states[:,0], dead_states[:,1], label="Dead-Reckoning")
    plt.plot(est_states[:,0],  est_states[:,1],  label="Particle Filter")
    plt.axis("equal"); plt.grid(True)
    plt.xlabel("x (m)"); plt.ylabel("y (m)")
    plt.title("Simulated Commands: True vs DR vs PF")
    plt.legend()
    plt.savefig(os.path.join(outdir, "sim_compare_paths.png"), dpi=200, bbox_inches="tight")
    plt.close()

    plt.figure()
    plt.plot(e_dr, label="DR pos error")
    plt.plot(e_pf, label="PF pos error")
    plt.xlabel("step"); plt.ylabel("error (m)"); plt.grid(True)
    plt.title("Position error over time")
    plt.legend()
    plt.savefig(os.path.join(outdir, "sim_compare_errors.png"), dpi=200, bbox_inches="tight")
    plt.close()

    print("\n=== Simulated commands: DR vs PF (position RMSE) ===")
    print(metrics.to_string(index=False))
    return metrics



def compare_models_on_dataset(dataset_dir: str,
                              outdir: str,
                              sample_time: float = 0.02,
                              N_particles: int = 1000,
                              rng_seed: int = 0,
                              use_data_driven_noise: bool = True):
    """
    Compare dead-reckoning vs. particle filter on ds0.
    - Dead-reckoning: integrate controls only (step_integration) from the first GT pose.
    - PF: uses ds0 measurements (barcode->subject already handled by loader),
          known landmark map, and either data-driven or default noise.
    Saves plots & CSVs to `outdir` and returns (metrics_dr, metrics_pf).
    """
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(rng_seed)

    barcodes, landmarks, Robots = load_mrclam_ds0(dataset_dir)
    Robots_s, T, t_grid = sample_mrclam_dataset(Robots, sample_time=sample_time)
    print(f"\nDataset ds0: T={T}, dt={sample_time}, landmarks={landmarks.shape[0]}, barcodes={barcodes.shape[0]}")
    G = Robots_s["G"]                      # [t,x,y,theta]
    O = Robots_s["O"][:, 1:3]             # controls [v,w]
    M = Robots_s["M"]                      # [t_rounded, subject, r, phi]

    t_to_idx = {round(float(t), 6): i for i, t in enumerate(G[:, 0])}
    measurements = [[] for _ in range(T)]
    for (t, subj, r, phi) in M:
        idx = t_to_idx.get(round(float(t), 6))
        if idx is not None:
            measurements[idx].append((int(subj), float(r), float(phi)))

    lm_rows = landmarks  # [L,5] [subject, x, y, x_sd, y_sd]
    subj_to_row = {int(row[0]): row for row in lm_rows}

    dr_states = np.zeros((T, 3), dtype=float)
    p = Pose2D(float(G[0, 1]), float(G[0, 2]), float(G[0, 3]))
    dr_states[0] = [p.x, p.y, p.theta]
    for k in range(1, T):
        v, w = float(O[k, 0]), float(O[k, 1])
        p = step_integration(p, v, w, sample_time)
        p = Pose2D(p.x, p.y, rectify_pi(p.theta))
        dr_states[k] = [p.x, p.y, p.theta]

    #    Choose noise: either data-driven (recommended) or mannually specified
    if use_data_driven_noise:
        R = estimate_measurement_noise(dataset_dir, sample_time)
        Q = estimate_process_noise(dataset_dir, sample_time)
    else:
        # R = MeasNoise(sigma_r=0.09538, sigma_phi=0.007477)
        # Q = MotionNoise(sigma_x=0.18331, sigma_y=0.01966, sigma_theta=0.001945)
        
        ### increase motion noise a bit to see effect
        # R = MeasNoise(sigma_r=0.09538, sigma_phi=0.007477)
        # Q = MotionNoise(sigma_x=0.18331 * 5.0, sigma_y=0.01966 * 5.0, sigma_theta=0.001945 * 5.0)
        
        # ### increase Measurement noise a bit to see effect
        R = MeasNoise(sigma_r=0.09538 * 5.0, sigma_phi=0.007477 * 5.0)
        Q = MotionNoise(sigma_x=0.18331, sigma_y=0.01966, sigma_theta=0.001945)

    # PF init around GT[0]
    N = N_particles
    P0 = np.diag([0.05**2, 0.05**2, np.deg2rad(2.0)**2])
    particles = rng.multivariate_normal(mean=G[0, 1:4], cov=P0, size=N)
    weights = np.full(N, 1.0 / N, dtype=float)
    est_states = np.zeros((T, 3), dtype=float)

    for k in range(T):
        if k % 1000 == 0:
            print(f"PF step {k}/{T}")
        v, w = float(O[k, 0]), float(O[k, 1])
        particles, weights = pf_step(particles, weights, (v, w), sample_time,
                                     measurements[k], lm_rows, subj_to_row,
                                     Q, R, ess_thresh=0.5)
        # state estimate
        est_x = float(np.sum(weights * particles[:, 0]))
        est_y = float(np.sum(weights * particles[:, 1]))
        s = np.sum(weights * np.sin(particles[:, 2]))
        c = np.sum(weights * np.cos(particles[:, 2]))
        est_th = float(np.arctan2(s, c))
        est_states[k] = [est_x, est_y, est_th]

    def pos_err(a, b):
        dx, dy = a[:, 0] - b[:, 0], a[:, 1] - b[:, 1]
        return np.sqrt(dx*dx + dy*dy)

    gt_states = G[:, 1:4]
    e_dr = pos_err(dr_states, gt_states)
    e_pf = pos_err(est_states, gt_states)

    metrics = pd.DataFrame([{
        "T": T, "dt": sample_time,
        "RMSE_pos_DR": float(np.sqrt(np.mean(e_dr**2))),
        "RMSE_pos_PF": float(np.sqrt(np.mean(e_pf**2))),
        "Mean_pos_DR": float(np.mean(e_dr)),
        "Mean_pos_PF": float(np.mean(e_pf)),
        "Max_pos_DR": float(np.max(e_dr)),
        "Max_pos_PF": float(np.max(e_pf)),
    }])
    # metrics.to_csv(os.path.join(outdir, "ds0_compare_metrics.csv"), index=False)
    file_name = os.path.join(outdir, "ds0_compare_metrics" + "_noise_params_" +
                             f"Q[{Q.sigma_x:.3f},{Q.sigma_y:.3f},{np.degrees(Q.sigma_theta):.2f}]_" +
                             f"R[{R.sigma_r:.3f},{np.degrees(R.sigma_phi):.2f}].csv")
    metrics.to_csv(file_name, index=False)

    # Path trajectories
    plt.figure()
    plt.plot(gt_states[:,0], gt_states[:,1], label="Ground Truth", lw=2)
    plt.plot(dr_states[:,0], dr_states[:,1], label="Dead-Reckoning")
    plt.plot(est_states[:,0], est_states[:,1], label="Particle Filter")
    plt.axis("equal"); plt.grid(True)
    plt.xlabel("x (m)"); plt.ylabel("y (m)")
    plt.title("ds0: GT vs DR vs PF")
    plt.legend()
    # plt.savefig(os.path.join(outdir, "ds0_compare_paths.png"), dpi=200, bbox_inches="tight")
    fig_name = os.path.join(outdir, "ds0_compare_paths" + "_noise_params_" +
                            f"Q[{Q.sigma_x:.3f},{Q.sigma_y:.3f},{np.degrees(Q.sigma_theta):.2f}]_" +
                            f"R[{R.sigma_r:.3f},{np.degrees(R.sigma_phi):.2f}].png")
    plt.savefig(fig_name, dpi=200, bbox_inches="tight")
    plt.close()

    # Error time series
    plt.figure()
    plt.plot(e_dr, label="DR pos error")
    plt.plot(e_pf, label="PF pos error")
    plt.xlabel("step"); plt.ylabel("error (m)"); plt.grid(True)
    plt.title("ds0: Position error over time")
    plt.legend()
    # plt.savefig(os.path.join(outdir, "ds0_compare_errors.png"), dpi=200, bbox_inches="tight")
    fig_name = os.path.join(outdir, "ds0_compare_errors" + "_noise_params_" +
                            f"Q[{Q.sigma_x:.3f},{Q.sigma_y:.3f},{np.degrees(Q.sigma_theta):.2f}]_" +
                            f"R[{R.sigma_r:.3f},{np.degrees(R.sigma_phi):.2f}].png")
    plt.savefig(fig_name, dpi=200, bbox_inches="tight")
    plt.close()

    print("\n=== ds0: DR vs PF (position errors) ===")
    print(metrics.to_string(index=False))
    return metrics


def compare_models_diagnostics(dataset_dir: str,
                               outdir: str,
                               sample_time: float = 0.02,
                               N_particles: int = 1000,
                               rng_seed: int = 0,
                               use_data_driven_noise: bool = True,
                               fov_deg: float = 180.0,
                               max_range_m: float = 9.0,
                               window_s: float = 2.0):
    """
    Deeper evaluation of DR vs PF over ds0 with measurement-availability diagnostics.

    - Marks steps where a landmark is EXPECTED (within range/FOV from GT) but NOT observed.
    - Reports per-step errors and sliding-window summaries.
    - Saves:
        * ds0_diagnostics_per_step.csv
        * ds0_diagnostics_windows.csv
        * ds0_diag_paths.png
        * ds0_diag_errors.png
        * ds0_diag_pf_advantage_by_bins.png
    """
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(rng_seed)

    barcodes, landmarks, Robots = load_mrclam_ds0(dataset_dir)
    Robots_s, T, t_grid = sample_mrclam_dataset(Robots, sample_time=sample_time)
    G = Robots_s["G"]                      # [t, x, y, theta]
    O = Robots_s["O"][:, 1:3]             # [v, w]
    M = Robots_s["M"]                      # [t, subject, r, phi]

    t_to_idx = {round(float(t), 6): i for i, t in enumerate(G[:, 0])}
    meas_per_t = [[] for _ in range(T)]
    for (t, subj, r, phi) in M:
        idx = t_to_idx.get(round(float(t), 6))
        if idx is not None:
            meas_per_t[idx].append((int(subj), float(r), float(phi)))

    subj_to_row = {int(row[0]): row for row in landmarks}            # full row [subj, x, y, x_sd, y_sd]
    subj_to_xy  = {int(row[0]): (float(row[1]), float(row[2])) for row in landmarks}

    dr_states = np.zeros((T, 3), dtype=float)
    p = Pose2D(float(G[0, 1]), float(G[0, 2]), float(G[0, 3]))
    dr_states[0] = [p.x, p.y, p.theta]
    for k in range(1, T):
        v, w = float(O[k, 0]), float(O[k, 1])
        p = step_integration(p, v, w, sample_time)
        p = Pose2D(p.x, p.y, rectify_pi(p.theta))
        dr_states[k] = [p.x, p.y, p.theta]

    if use_data_driven_noise:
        try:
            from run import estimate_measurement_noise, estimate_process_noise
            R = estimate_measurement_noise(dataset_dir, sample_time)
            Q = estimate_process_noise(dataset_dir, sample_time)
        except Exception:
            # Fallback if helpers are not present
            R = MeasNoise(sigma_r=0.09, sigma_phi=np.deg2rad(0.45))
            Q = MotionNoise(sigma_x=0.05, sigma_y=0.05, sigma_theta=np.deg2rad(2.0))
    else:
        R = MeasNoise(sigma_r=0.09, sigma_phi=np.deg2rad(0.45))
        Q = MotionNoise(sigma_x=0.05, sigma_y=0.05, sigma_theta=np.deg2rad(2.0))

    N = N_particles
    P0 = np.diag([0.05**2, 0.05**2, np.deg2rad(2.0)**2])
    particles = rng.multivariate_normal(mean=G[0, 1:4], cov=P0, size=N)
    particles[:, 2] = rectify_pi(particles[:, 2])
    weights = np.full(N, 1.0 / N, dtype=float)
    pf_states = np.zeros((T, 3), dtype=float)

    lm_rows = landmarks  # [L,5]
    for k in range(T):
        v, w = float(O[k, 0]), float(O[k, 1])
        particles, weights = pf_step(particles, weights, (v, w), sample_time,
                                     meas_per_t[k], lm_rows, subj_to_row,
                                     Q, R, ess_thresh=0.5)
        # state estimate
        wx = float(np.sum(weights * particles[:, 0]))
        wy = float(np.sum(weights * particles[:, 1]))
        s = np.sum(weights * np.sin(particles[:, 2]))
        c = np.sum(weights * np.cos(particles[:, 2]))
        wth = float(np.arctan2(s, c))
        pf_states[k] = [wx, wy, wth]

    gt_states = G[:, 1:4]

    def pos_err(a, b):
        dx, dy = a[:, 0] - b[:, 0], a[:, 1] - b[:, 1]
        return np.sqrt(dx * dx + dy * dy)

    err_dr = pos_err(dr_states, gt_states)
    err_pf = pos_err(pf_states, gt_states)

    fov = math.radians(fov_deg)
    half_fov = 0.5 * fov

    # Build quick lookup of actually observed subjects at each k
    obs_sets = [set(int(s) for (s, _, _) in meas_per_t[k]) for k in range(T)]

    expected_counts = np.zeros(T, dtype=int)
    observed_counts = np.zeros(T, dtype=int)
    missing_counts  = np.zeros(T, dtype=int)
    missing_flag    = np.zeros(T, dtype=int)
    time_since_last_meas = np.zeros(T, dtype=int)

    last_meas_idx = -1
    for k in range(T):
        x, y, th = gt_states[k]
        # Identify *expected* visible landmarks using GT pose
        exp_set = set()
        for sid, (lx, ly) in subj_to_xy.items():
            dx, dy = lx - x, ly - y
            r = math.hypot(dx, dy)
            if r > max_range_m:
                continue
            phi = rectify_pi(math.atan2(dy, dx) - th)
            if abs(phi) <= half_fov:
                exp_set.add(sid)
        expected_counts[k] = len(exp_set)
        observed_counts[k] = len(obs_sets[k])
        # Missing = expected but not observed (intersection with subjects set)
        missing = len([sid for sid in exp_set if sid not in obs_sets[k]])
        missing_counts[k] = missing
        missing_flag[k] = 1 if missing > 0 else 0

        # Time since last measurement
        if observed_counts[k] > 0:
            time_since_last_meas[k] = 0
            last_meas_idx = k
        else:
            time_since_last_meas[k] = (k - last_meas_idx) if last_meas_idx >= 0 else k + 1

    per_step = pd.DataFrame({
        "time": G[:, 0],
        "gt_x": gt_states[:, 0], "gt_y": gt_states[:, 1], "gt_theta": gt_states[:, 2],
        "dr_x": dr_states[:, 0], "dr_y": dr_states[:, 1],
        "pf_x": pf_states[:, 0], "pf_y": pf_states[:, 1],
        "err_dr": err_dr, "err_pf": err_pf,
        "n_observed": observed_counts,
        "n_expected": expected_counts,
        "n_missing": missing_counts,
        "missing_flag": missing_flag,
        "steps_since_last_meas": time_since_last_meas
    })
    per_step.to_csv(os.path.join(outdir, "ds0_diagnostics_per_step.csv"), index=False)

    # 8) Sliding-window summaries
    W = max(1, int(round(window_s / sample_time)))
    win_rows = []
    for start in range(0, T, W):
        end = min(T, start + W)
        win = per_step.iloc[start:end]
        if len(win) == 0:
            continue
        win_rows.append({
            "time_start": float(win["time"].iloc[0]),
            "time_end": float(win["time"].iloc[-1]),
            "N": int(len(win)),
            "mean_err_dr": float(win["err_dr"].mean()),
            "mean_err_pf": float(win["err_pf"].mean()),
            "pf_advantage": float(win["err_dr"].mean() - win["err_pf"].mean()),
            "mean_n_observed": float(win["n_observed"].mean()),
            "mean_n_expected": float(win["n_expected"].mean()),
            "missing_rate": float((win["missing_flag"] > 0).mean()),
            "mean_steps_since_last_meas": float(win["steps_since_last_meas"].mean()),
        })
    win_df = pd.DataFrame(win_rows)
    win_df.to_csv(os.path.join(outdir, "ds0_diagnostics_windows.csv"), index=False)

    plt.figure()
    plt.plot(gt_states[:,0], gt_states[:,1], label="Ground Truth", lw=2)
    plt.plot(dr_states[:,0], dr_states[:,1], label="Dead-Reckoning")
    plt.plot(pf_states[:,0], pf_states[:,1], label="Particle Filter")
    # Mark times with missing expected measurements
    idx_missing = np.where(missing_flag > 0)[0]
    if idx_missing.size > 0:
        plt.scatter(gt_states[idx_missing,0], gt_states[idx_missing,1], s=12, c="red", label="Missing expected meas")
    plt.axis("equal"); plt.grid(True)
    plt.xlabel("x (m)"); plt.ylabel("y (m)")
    plt.title("ds0: Paths with Missing-Expected-Meas markers")
    plt.legend()
    plt.savefig(os.path.join(outdir, "ds0_diag_paths.png"), dpi=200, bbox_inches="tight")
    plt.close()

    plt.figure()
    plt.plot(per_step["time"], err_dr, label="DR pos error")
    plt.plot(per_step["time"], err_pf, label="PF pos error")
    if idx_missing.size > 0:
        plt.vlines(per_step["time"].iloc[idx_missing], ymin=0, ymax=max(err_dr.max(), err_pf.max()),
                   colors="red", linestyles="dotted", alpha=0.3, label="Missing expected meas")
    plt.xlabel("time (s)"); plt.ylabel("error (m)"); plt.grid(True)
    plt.title("ds0: Position error over time (missing-expected markers)")
    plt.legend()
    plt.savefig(os.path.join(outdir, "ds0_diag_errors.png"), dpi=200, bbox_inches="tight")
    plt.close()

    pf_adv = per_step["err_dr"] - per_step["err_pf"]
    bins = pd.cut(per_step["n_observed"], bins=[-1,0,1,2,3,10], labels=["0","1","2","3","4+"])
    adv_df = pd.DataFrame({"bin_n_obs": bins, "pf_adv": pf_adv, "missing_flag": per_step["missing_flag"]})
    grp = adv_df.groupby(["bin_n_obs","missing_flag"])["pf_adv"].mean().reset_index()
    # Pivot for grouped bar
    pivot = grp.pivot(index="bin_n_obs", columns="missing_flag", values="pf_adv").fillna(0.0)
    # columns 0=no missing, 1=missing
    plt.figure()
    bar_width = 0.35
    x = np.arange(len(pivot.index))
    plt.bar(x - bar_width/2, pivot.get(0, pd.Series(0, index=pivot.index)), width=bar_width, label="no missing")
    plt.bar(x + bar_width/2, pivot.get(1, pd.Series(0, index=pivot.index)), width=bar_width, label="missing expected")
    plt.xticks(x, pivot.index.astype(str))
    plt.axhline(0, color="black", linewidth=0.8)
    plt.ylabel("PF advantage (DR - PF) [m]")
    plt.xlabel("#observed landmarks bin")
    plt.title("PF Advantage vs. Measurement Availability")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.savefig(os.path.join(outdir, "ds0_diag_pf_advantage_by_bins.png"), dpi=200, bbox_inches="tight")
    plt.close()

    print("\n=== Diagnostics complete ===")
    print(f"Per-step CSV:   {os.path.join(outdir, 'ds0_diagnostics_per_step.csv')}")
    print(f"Windows CSV:    {os.path.join(outdir, 'ds0_diagnostics_windows.csv')}")
    print(f"Plots:          ds0_diag_paths.png, ds0_diag_errors.png, ds0_diag_pf_advantage_by_bins.png")

    return per_step, win_df



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", type=str, default="./output")
    ap.add_argument("--dataset", type=str, default="./ds0")
    ap.add_argument("--sample_time", type=float, default=0.02, help="Sampling period (s), default 0.02 (50 Hz)")
    args = ap.parse_args()

    print("Q2: Implement motion model in code, and observe the movements it generates for the following sequence of commands.")
    simulate_test_commands(args.outdir)

    print("\nQ3: Dead-reckoning on ds0 using controls only, compared to ground truth.")
    dead_reckon_vs_groundtruth(args.dataset, args.outdir, sample_time=args.sample_time)

    print("\nQ6: Test the measurement model on predicting the range and heading of the following landmarks.")
    test_measurement_model(args.dataset, args.outdir)
    
    print("\nQ7: Compare dead-reckoning vs. particle filter on a short simulated trajectory.")
    compare_models_on_simulated_commands(args.outdir, dt=0.1, N_particles=200, rng_seed=0)
    
    print("\nQ8: Compare dead-reckoning vs. particle filter on ds0.")
    compare_models_on_dataset(args.dataset, args.outdir, sample_time=args.sample_time,
                              N_particles=500, rng_seed=0, use_data_driven_noise=True)
    
    # compare_models_on_dataset(args.dataset, args.outdir, sample_time=args.sample_time,
    #                           N_particles=500, rng_seed=0, use_data_driven_noise=False)
    
    print("\nQ9: Evaluation of DR vs PF over ds0 with measurement-availability diagnostics.")
    compare_models_diagnostics(args.dataset, args.outdir, sample_time=args.sample_time,
                               N_particles=500, rng_seed=0, use_data_driven_noise=True,
                               fov_deg=180.0, max_range_m=9.0, window_s=2.0)

if __name__ == "__main__":
    main()