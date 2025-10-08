

import os, sys
import argparse
import math
from dataclasses import dataclass
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


from utils import load_mrclam_ds0, sample_mrclam_dataset
from utils import step_integration, rectify_pi
from utils import Pose2D, MotionNoise, MeasNoise

# (prediction step) state transition of the particle filter
def predict_particles(particles: np.ndarray,
                      u: Tuple[float, float],
                      dt: float,
                      noise: MotionNoise) -> np.ndarray:
    N = particles.shape[0]
    out = np.empty_like(particles)
    v, w = float(u[0]), float(u[1])
    scale = max(1e-9, abs(v) * dt)
    sx = noise.sigma_x * scale
    sy = noise.sigma_y * scale
    sth = noise.sigma_theta
    n_xy = np.random.normal(0.0, [sx, sy], size=(N, 2))
    n_th = np.random.normal(0.0, sth, size=(N, 1))
    for i in range(N):
        pose = Pose2D(particles[i,0], particles[i,1], particles[i,2])
        pose2 = step_integration(pose, v, w, dt)
        out[i,0] = pose2.x
        out[i,1] = pose2.y
        out[i,2] = rectify_pi(pose2.theta)
    out[:,0:2] += n_xy
    out[:,2] = rectify_pi(out[:,2] + n_th[:,0])
    return out


# (update step) predict measurement for a given particle and landmark
def predict_range_bearing(state: np.ndarray, lm_xy: Tuple[float,float]) -> Tuple[float,float]:
    x, y, th = float(state[0]), float(state[1]), float(state[2])
    lx, ly = float(lm_xy[0]), float(lm_xy[1])
    dx, dy = lx - x, ly - y
    r = float(np.hypot(dx, dy))
    phi = rectify_pi(np.arctan2(dy, dx) - th)
    return r, phi


def meas_loglik_particles(z: Tuple[float,float],
                          particles: np.ndarray,
                          lm_row: np.ndarray,
                          R: MeasNoise) -> np.ndarray:
    z_r, z_phi = float(z[0]), float(z[1])
    lx, ly = float(lm_row[1]), float(lm_row[2])
    xsd, ysd = float(lm_row[3]), float(lm_row[4])
    have_sd = np.isfinite(xsd) and np.isfinite(ysd)
    N = particles.shape[0]
    ll = np.empty(N, dtype=float)
    for i in range(N):
        r_hat, phi_hat = predict_range_bearing(particles[i], (lx, ly))
        er = z_r - r_hat
        ephi = rectify_pi(z_phi - phi_hat)
        if have_sd:
            dx = lx - particles[i,0]
            dy = ly - particles[i,1]
            d2 = max(1e-9, dx*dx + dy*dy)
            r = math.sqrt(d2)
            Jrx, Jry = dx/r, dy/r
            Jpx, Jpy = -dy/d2, dx/d2
            var_r_map = (Jrx**2)*(xsd**2) + (Jry**2)*(ysd**2)
            var_p_map = (Jpx**2)*(xsd**2) + (Jpy**2)*(ysd**2)
        else:
            var_r_map = 0.0
            var_p_map = 0.0
        sr_eff = math.sqrt(R.sigma_r**2 + var_r_map)
        sp_eff = math.sqrt(R.sigma_phi**2 + var_p_map)
        c = -math.log(2.0 * math.pi * sr_eff * sp_eff)
        q = -0.5 * ((er / sr_eff)**2 + (ephi / sp_eff)**2)
        ll[i] = c + q
    return ll


def effective_sample_size(weights: np.ndarray) -> float:
    return 1.0 / np.sum(np.square(weights))


def systematic_resample(particles: np.ndarray, weights: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    N = len(weights)
    positions = (np.arange(N) + np.random.uniform()) / N
    cumsum = np.cumsum(weights)
    idx = np.searchsorted(cumsum, positions)
    new_particles = particles[idx].copy()
    new_weights = np.full(N, 1.0 / N, dtype=float)
    return new_particles, new_weights


def pf_step(particles: np.ndarray,
            weights: np.ndarray,
            u: Tuple[float,float],
            dt: float,
            meas_list: List[Tuple[int,float,float]],
            landmarks_arr: np.ndarray,
            subj_to_row: Dict[int, np.ndarray],
            Q: MotionNoise,
            R: MeasNoise,
            ess_thresh: float = 0.5) -> Tuple[np.ndarray,np.ndarray]:
    particles = predict_particles(particles, u, dt, Q)
    if len(meas_list) > 0:
        logw = np.log(weights + 1e-300)
        for subj, rng, brg in meas_list:
            lm_row = subj_to_row.get(int(subj), None)
            if lm_row is None:
                continue
            ll = meas_loglik_particles((rng, brg), particles, lm_row, R)
            logw += ll
        logw -= np.max(logw)
        w = np.exp(logw); w /= np.sum(w)
    else:
        w = weights.copy()
    ess = effective_sample_size(w)
    if ess < ess_thresh * len(w):
        particles, w = systematic_resample(particles, w)
    return particles, w


# noise estimation from the dataset (Data-driven tuning)
def _robust_std(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    return 1.4826 * mad


def estimate_measurement_noise(dataset_dir: str, sample_time: float = 0.02) -> MeasNoise:
    barcodes, landmarks, Robots = load_mrclam_ds0(dataset_dir)
    Robots_s, T, t_grid = sample_mrclam_dataset(Robots, sample_time=sample_time)
    G, M = Robots_s["G"], Robots_s["M"]
    t_to_idx = {round(float(t), 6): i for i, t in enumerate(G[:,0])}
    lm_xy = {int(row[0]): (float(row[1]), float(row[2])) for row in landmarks}
    res_r = []; res_b = []
    for (t, subj, r, phi) in M:
        idx = t_to_idx.get(round(float(t), 6))
        if idx is None or int(subj) not in lm_xy:
            continue
        x, y, th = G[idx,1], G[idx,2], G[idx,3]
        rr, pp = predict_range_bearing(np.array([x,y,th]), lm_xy[int(subj)])
        res_r.append(float(r - rr))
        res_b.append(float(rectify_pi(phi - pp)))
    res_r = np.array(res_r); res_b = np.array(res_b)
    sr0 = _robust_std(res_r); sp0 = _robust_std(res_b)
    keep = (np.abs(res_r) <= 3*max(sr0,1e-9)) & (np.abs(res_b) <= 3*max(sp0,1e-9))
    res_r = res_r[keep]; res_b = res_b[keep]
    sigma_r = _robust_std(res_r)
    sigma_phi = _robust_std(res_b)
    return MeasNoise(sigma_r=float(sigma_r), sigma_phi=float(sigma_phi))


def estimate_process_noise(dataset_dir: str, sample_time: float = 0.02) -> MotionNoise:
    barcodes, landmarks, Robots = load_mrclam_ds0(dataset_dir)
    Robots_s, T, t_grid = sample_mrclam_dataset(Robots, sample_time=sample_time)
    G, O = Robots_s["G"], Robots_s["O"]
    errs_x = []; errs_y = []; errs_th = []; dists = []
    for k in range(T-1):
        dt = float(t_grid[k+1] - t_grid[k])
        v, w = float(O[k,1]), float(O[k,2])
        pose = Pose2D(float(G[k,1]), float(G[k,2]), float(G[k,3]))
        pred = step_integration(pose, v, w, dt)
        ex = float(G[k+1,1] - pred.x)
        ey = float(G[k+1,2] - pred.y)
        eth = float(rectify_pi(G[k+1,3] - pred.theta))
        errs_x.append(ex); errs_y.append(ey); errs_th.append(eth)
        dists.append(abs(v)*dt)
    errs_x = np.array(errs_x); errs_y = np.array(errs_y); errs_th = np.array(errs_th)
    dists = np.array(dists)
    mask = dists > 1e-4
    d = dists[mask]; ex = errs_x[mask]; ey = errs_y[mask]; eth = errs_th[mask]
    ax = np.median(np.abs(ex)) / max(np.median(d), 1e-6)
    ay = np.median(np.abs(ey)) / max(np.median(d), 1e-6)
    s_th = _robust_std(eth)
    return MotionNoise(sigma_x=float(ax), sigma_y=float(ay), sigma_theta=float(s_th))

if __name__ == "__main__":
    R = estimate_measurement_noise("./ds0", sample_time=0.02)  # -> MeasNoise
    Q = estimate_process_noise("./ds0", sample_time=0.02)      # -> MotionNoise
    print(R, Q)
    
    R = MeasNoise(sigma_r=0.08, sigma_phi=np.deg2rad(0.5))
    Q = MotionNoise(sigma_x=0.05, sigma_y=0.05, sigma_theta=np.deg2rad(2.0))
    print(R, Q)
