

# utils.py
# Python re-implementation from the MRCLAM website:
#   - loadMRCLAMdataSet.m  --> load_mrclam_ds0(data_dir)
#   - sampleMRCLAMdataSet.m --> sample_mrclam_dataset(robots, sample_time=0.02)
#
# ds0 file names (single-robot case):
#   ds0_Barcodes.dat
#   ds0_Landmark_Groundtruth.dat
#   ds0_Groundtruth.dat        (== Robot[3]_Groundtruth.dat)
#   ds0_Control.dat            (== Robot[3]_Odometry.dat)
#   ds0_Measurement.dat        (== Robot[3]_Measurement.dat)
#
# Returned 'Robots' dict mimics MATLAB's Robots{n} fields (here 1 robot):
#   Robots = {
#     "G": ndarray [N,4]  -> [time, x, y, theta], Groundtruth
#     "O": ndarray [N,3]  -> [time, v, w], Odometry/Controls
#     "M": ndarray [K,4]  -> [time, subject_id, range, bearing]  (subject IDs, not barcodes), Measurements
#     "meta": {
#         "barcode_to_subject": dict,
#         "subject_to_barcode": dict,
#     }
#   }

from __future__ import annotations
import os
import math
from typing import Tuple, Dict, Any
import numpy as np

from dataclasses import dataclass


@dataclass
class Pose2D:
    x: float
    y: float
    theta: float  # radians
    

@dataclass
class MotionNoise:
    sigma_x: float      # [m] per step (base), scaled by |v|*dt in prediction
    sigma_y: float      # [m] per step (base), scaled by |v|*dt in prediction
    sigma_theta: float  # [rad] per step (absolute)


@dataclass
class MeasNoise:
    sigma_r: float      # [m]
    sigma_phi: float    # [rad]


def _read_numeric_table(path: str, max_cols: int | None = None) -> np.ndarray:
    """Read a whitespace-delimited file, skipping comment/blank lines, return float ndarray."""
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s[0] in ("#", "%", ";"):
                continue
            rows.append(s)
    if not rows:
        return np.zeros((0, 0), dtype=float)
    # Split manually for speed and robustness (avoid pandas dependency)
    table = []
    for r in rows:
        toks = r.split()
        if max_cols is not None:
            toks = toks[:max_cols]
        try:
            table.append([float(t) for t in toks])
        except ValueError:
            # Drop any non-numeric line silently (mirrors MATLAB 'commentstyle','shell')
            continue
    if not table:
        return np.zeros((0, 0), dtype=float)
    # Ragged protection
    L = min(len(row) for row in table)
    table = [row[:L] for row in table]
    return np.asarray(table, dtype=float)


def rectify_pi(a: np.ndarray | float) -> np.ndarray | float:
    return (np.array(a) + np.pi) % (2.0 * np.pi) - np.pi


def load_mrclam_ds0(data_dir: str) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Reimplementation of loadMRCLAMdataSet.m for the ds0 single-robot dataset.

    Parameters
    ----------
    data_dir : str
        Directory containing ds0_*.dat files.

    Returns
    -------
    Barcodes : np.ndarray, shape [N,2]
        Columns: [subject_id, barcode_id]  (order normalized even if file is reversed)
    Landmark_Groundtruth : np.ndarray, shape [L,5]
        Columns: [subject_id, x, y, x_sd, y_sd]; if std-devs unavailable, filled with NaN.
    Robots : dict
        Robots["G"]: [T,4]  -> [time, x, y, theta]
        Robots["O"]: [U,3]  -> [time, v, w]
        Robots["M"]: [K,4]  -> [time, subject_id, range, bearing]
        Robots["meta"]: dict with mappings and paths
    """
    # ---- Paths (ds0 naming) ----
    p_barcodes = os.path.join(data_dir, "ds0_Barcodes.dat")
    p_lm = os.path.join(data_dir, "ds0_Landmark_Groundtruth.dat")
    p_gt = os.path.join(data_dir, "ds0_Groundtruth.dat")   # Robot3_Groundtruth
    p_od = os.path.join(data_dir, "ds0_Control.dat")       # Robot3_Odometry
    p_meas = os.path.join(data_dir, "ds0_Measurement.dat") # Robot3_Measurement

    # ---- Landmark groundtruth (handle 4 or 5 columns) ----
    lm_raw = _read_numeric_table(p_lm, max_cols=5)
    if lm_raw.shape[1] == 5:
        # [subject, x, y, x_sd, y_sd]
        lm = lm_raw.copy()
    elif lm_raw.shape[1] == 4:
        # Some ds0 dumps provide [subject, x, y, something_small]; keep x,y, set sd as NaN
        subj, x, y = lm_raw[:, 0], lm_raw[:, 1], lm_raw[:, 2]
        x_sd = np.full_like(x, np.nan, dtype=float)
        y_sd = np.full_like(y, np.nan, dtype=float)
        lm = np.column_stack([subj, x, y, x_sd, y_sd])
    else:
        raise RuntimeError(f"Unexpected Landmark_Groundtruth columns: {lm_raw.shape}")
    landmark_subjects = set(int(s) for s in lm[:, 0].tolist())

    # ---- Barcodes (normalize to [subject, barcode]) ----
    bc_raw = _read_numeric_table(p_barcodes, max_cols=2)
    if bc_raw.shape[1] != 2:
        raise RuntimeError(f"Unexpected Barcodes columns: {bc_raw.shape}")
    c1, c2 = bc_raw[:, 0].astype(int), bc_raw[:, 1].astype(int)
    # Heuristic: whichever column matches landmark subjects is the subject column
    # If both match (or neither), default to original spec [subject, barcode].
    c1_in = sum(int(v in landmark_subjects) for v in c1)
    c2_in = sum(int(v in landmark_subjects) for v in c2)
    if c1_in >= c2_in:
        barcodes = np.column_stack([c1, c2]).astype(int)  # [subject, barcode]
    else:
        barcodes = np.column_stack([c2, c1]).astype(int)  # swap to [subject, barcode]
    subject_to_barcode = {int(s): int(b) for s, b in barcodes}
    barcode_to_subject = {int(b): int(s) for s, b in barcodes}

    # ---- Groundtruth -> [time, x, y, theta] ----
    gt = _read_numeric_table(p_gt, max_cols=4)
    if gt.shape[1] != 4:
        raise RuntimeError(f"Unexpected Groundtruth columns: {gt.shape}")
    gt = gt[np.argsort(gt[:, 0])]  # sort by time

    # ---- Odometry/Controls -> [time, v, w] ----
    od = _read_numeric_table(p_od, max_cols=3)
    if od.shape[1] != 3:
        raise RuntimeError(f"Unexpected Control (Odometry) columns: {od.shape}")
    od = od[np.argsort(od[:, 0])]

    # ---- Measurements -> [time, *id*, r, phi] ; convert to subject IDs ----
    meas_raw = _read_numeric_table(p_meas, max_cols=4)
    if meas_raw.shape[1] != 4:
        raise RuntimeError(f"Unexpected Measurement columns: {meas_raw.shape}")
    meas_raw = meas_raw[np.argsort(meas_raw[:, 0])]
    # Column 1 might be barcode or subject depending on dump; map to subject using barcodes table.
    id_col = meas_raw[:, 1].astype(int)
    subj_col = np.array([barcode_to_subject.get(int(b), int(b)) for b in id_col], dtype=int)
    meas = np.column_stack([meas_raw[:, 0], subj_col, meas_raw[:, 2], meas_raw[:, 3]])

    Robots = {
        "G": gt.copy(),
        "O": od.copy(),
        "M": meas.copy(),
        "meta": {
            "barcode_to_subject": barcode_to_subject,
            "subject_to_barcode": subject_to_barcode,
            "paths": {
                "barcodes": p_barcodes, "landmarks": p_lm, "groundtruth": p_gt,
                "controls": p_od, "measurements": p_meas
            }
        },
    }
    return barcodes, lm, Robots


def sample_mrclam_dataset(Robots: Dict[str, Any], sample_time: float = 0.02) -> Tuple[Dict[str, Any], int, np.ndarray]:
    """
    Reimplementation of sampleMRCLAMdataSet.m (single-robot).
    - Time-shifts all streams so that first GT timestamp is t=0.
    - Resamples G and O onto a uniform grid via interpolation.
      * G: linear interp of x,y; unwrap->interp->wrap for theta. Edge rows set to zeros (as in MATLAB).
      * O: linear interp for v,w; edges hold-nearest (as in MATLAB).
    - Rounds M times to the nearest grid time (no interpolation of values).
    
    Parameters
    ----------
    Robots : dict as returned by load_mrclam_ds0
    sample_time : float
        Grid spacing in seconds (default 0.02 => 50 Hz)
    
    Returns
    -------
    Robots_s : dict
        Same structure as Robots but with resampled G, O and rounded M times.
    timesteps : int
        Number of time steps in the resampled grid.
    t_grid : np.ndarray
        Uniform time grid [0, sample_time, ..., max_time].
    """
    G = Robots["G"].copy()
    O = Robots["O"].copy()
    M = Robots["M"].copy()

    # ----- Shift times so that min(G time) -> 0 -----
    t0 = float(G[0, 0])
    G[:, 0] = G[:, 0] - t0
    O[:, 0] = O[:, 0] - t0
    M[:, 0] = M[:, 0] - t0
    max_time = float(G[-1, 0])

    timesteps = int(math.floor(max_time / sample_time) + 1)
    t_grid = np.linspace(0.0, sample_time * (timesteps - 1), timesteps)

    # ----- interpolate a time series -----
    def _interp_series(old: np.ndarray, out_cols: int, angular_cols: Tuple[int, ...] = ()) -> np.ndarray:
        """
        old: [N, C], first col is time (sorted)
        out_cols: total columns in output (must match C)
        angular_cols: indices (0-based w.r.t. 'old') of columns to treat as angles.
        """
        N, C = old.shape
        new = np.zeros((timesteps, out_cols), dtype=float)
        # For convenience, keep id columns behavior from MATLAB sc logic (not needed here).
        # Fill time column:
        new[:, 0] = t_grid

        # Edge handling: for G -> zeros; for O -> hold-nearest. We'll control via a flag.
        def interpolate_column(c: int, angular: bool, hold_nearest: bool):
            x_old = old[:, 0]
            y_old = old[:, c]
            if angular:
                # unwrap, interpolate, wrap
                y_old_u = np.unwrap(y_old)
                y_new = np.interp(t_grid, x_old, y_old_u, left=np.nan, right=np.nan)
                y_new = rectify_pi(y_new)
            else:
                y_new = np.interp(t_grid, x_old, y_old, left=np.nan, right=np.nan)
            if hold_nearest:
                # replace NaNs (outside) with nearest neighbor values
                # left side:
                left_idx = np.where(~np.isnan(y_new))[0]
                if left_idx.size > 0:
                    first = left_idx[0]
                    y_new[:first] = y_new[first]
                    last = left_idx[-1]
                    y_new[last + 1:] = y_new[last]
                else:
                    y_new[:] = 0.0
            else:
                # replace NaNs with zeros (MATLAB behavior for G)
                y_new = np.nan_to_num(y_new, nan=0.0)
            return y_new

        return new, interpolate_column

    # ----- Interpolate G: columns [time, x, y, theta] -----
    newG, col_interp = _interp_series(G, out_cols=G.shape[1], angular_cols=(3,))
    # x, y linear; theta angular; edges -> zeros (MATLAB did zeros for G edges)
    newG[:, 1] = col_interp(1, angular=False, hold_nearest=False)
    newG[:, 2] = col_interp(2, angular=False, hold_nearest=False)
    newG[:, 3] = col_interp(3, angular=True, hold_nearest=False)

    # ----- Interpolate O: columns [time, v, w] -----
    newO, col_interp_O = _interp_series(O, out_cols=O.shape[1], angular_cols=())
    # v, w linear; edges -> hold nearest (MATLAB sets edge rows to oldData(i,2:end))
    newO[:, 1] = col_interp_O(1, angular=False, hold_nearest=True)
    newO[:, 2] = col_interp_O(2, angular=False, hold_nearest=True)

    # ----- Round M times to nearest grid (no interpolation) -----
    newM = M.copy()
    newM[:, 0] = np.round(newM[:, 0] / sample_time) * sample_time

    Robots_s = {
        "G": newG,
        "O": newO,
        "M": newM,
        "meta": Robots.get("meta", {}).copy(),
    }
    Robots_s["meta"]["sample_time"] = float(sample_time)
    Robots_s["meta"]["t0_shift"] = float(t0)
    Robots_s["meta"]["timesteps"] = int(timesteps)
    return Robots_s, timesteps, t_grid


def step_integration(pose: Pose2D, v: float, omega: float, dt: float) -> Pose2D:
    """
    Integrate kinematics with constant (v, omega) over [t, t+dt].
    x_dot = v*cos(theta), y_dot = v*sin(theta), theta_dot = omega
    """
    if abs(omega) < 1e-9: # Straight line motion
        dx = v * dt * math.cos(pose.theta)
        dy = v * dt * math.sin(pose.theta)
        return Pose2D(pose.x + dx, pose.y + dy, pose.theta)
    else:
        theta_new = pose.theta + omega * dt
        dx = (v / omega) * (math.sin(theta_new) - math.sin(pose.theta))
        dy = (v / omega) * (-math.cos(theta_new) + math.cos(pose.theta))
        return Pose2D(pose.x + dx, pose.y + dy, theta_new)


# demo usage
if __name__ == "__main__":
    dataset_path = "./ds0"  # replace with your path
    barcodes, landmarks, Robots = load_mrclam_ds0(dataset_path)
    Robots_s, T, t_grid = sample_mrclam_dataset(Robots, sample_time=0.02)
    print("Barcodes (subject, barcode):\n", barcodes[:5])
    print("Landmarks [subject,x,y,x_sd,y_sd]:\n", landmarks[:5])
    print("First 5 rows of Robot Groundtruth [time,x,y,theta]:\n", Robots["G"][:5])
    print("First 5 rows of Robot Odometry [time,v,w]:\n", Robots["O"][:5])
    print("First 5 rows of Robot Measurements [time,subject_id,range,bearing]:\n", Robots["M"][:5])
    # print("G shape:", Robots_s["G"].shape, "O shape:", Robots_s["O"].shape, "M shape:", Robots_s["M"].shape)
    
