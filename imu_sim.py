"""
Single-axis IMU simulator.

Generates a ground-truth tilt angle over time and simulates what a real
gyroscope and accelerometer would report while the board follows it.

Conventions (chosen to match MPU-6050):
    angle      : degrees, rotation about the sensor's Y axis (pitch)
    gyro rate  : degrees per second
    accel      : units of g (1 g = 9.81 m/s^2), per axis

Sensor models
-------------
Gyro:   measured_rate = true_rate + bias + white_noise
        - Accurate short-term, but the bias integrates into an ever-growing
          angle error (drift).

Accel:  the board is assumed to be held still-ish, so the only acceleration
        it sees is gravity. Gravity is split between the X and Z axes by the
        tilt angle; each axis gets its own white noise. The angle is recovered
        with atan2(ax, az) -- exactly what the firmware will do.
        - No drift (gravity is an absolute reference), but very noisy.

Everything is seeded so a given config always produces the same data,
which makes it easy to compare filter implementations later (including the
C port, by replaying the CSV).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

@dataclass
class SimConfig:
    sample_rate_hz: float = 100.0
    duration_s: float = 60.0
    profile: str = "tilts"            # "sine" or "tilts"
    seed: int = 42

    # Sine profile
    sine_amplitude_deg: float = 30.0
    sine_period_s: float = 10.0

    # Tilt profile: list of (target_angle_deg, move_duration_s, hold_duration_s)
    tilt_segments: list[tuple[float, float, float]] = field(default_factory=lambda: [
        (0.0,   0.0, 3.0),   # start level, hold
        (30.0,  2.0, 5.0),   # tilt to +30 over 2 s, hold 5 s
        (-20.0, 3.0, 5.0),   # swing to -20 over 3 s, hold
        (45.0,  4.0, 6.0),   # big tilt to +45
        (0.0,   2.5, 8.0),   # back to level
        (-40.0, 1.5, 6.0),   # quick tilt
        (10.0,  3.0, 10.0),
    ])

    # Gyro model
    gyro_bias_dps: float = 0.5         # constant bias (deg/s)
    gyro_noise_std_dps: float = 0.1    # white noise std per sample (deg/s)

    # Accelerometer model
    accel_noise_std_g: float = 0.03    # white noise std per axis per sample (g)

    @property
    def dt(self) -> float:
        return 1.0 / self.sample_rate_hz


# --------------------------------------------------------------------------
# Ground truth
# --------------------------------------------------------------------------

def _sine_truth(t: np.ndarray, cfg: SimConfig) -> tuple[np.ndarray, np.ndarray]:
    w = 2.0 * np.pi / cfg.sine_period_s
    angle = cfg.sine_amplitude_deg * np.sin(w * t)
    rate = cfg.sine_amplitude_deg * w * np.cos(w * t)   # analytic derivative
    return angle, rate


def _tilts_truth(t: np.ndarray, cfg: SimConfig) -> tuple[np.ndarray, np.ndarray]:
    """
    Piecewise motion: smooth cosine-shaped moves between targets, with holds.
    A cosine ramp has zero velocity at both ends, so the rate is continuous
    (no infinite-acceleration steps that a real board couldn't do).
    """
    angle = np.zeros_like(t)
    rate = np.zeros_like(t)

    current = cfg.tilt_segments[0][0]
    t0 = 0.0
    for target, move_s, hold_s in cfg.tilt_segments:
        # Move phase
        if move_s > 0:
            m = (t >= t0) & (t < t0 + move_s)
            s = (t[m] - t0) / move_s                       # 0 -> 1
            delta = target - current
            angle[m] = current + delta * (1 - np.cos(np.pi * s)) / 2
            rate[m] = delta * np.pi / (2 * move_s) * np.sin(np.pi * s)
            t0 += move_s
        current = target
        # Hold phase
        m = (t >= t0) & (t < t0 + hold_s)
        angle[m] = current
        rate[m] = 0.0
        t0 += hold_s

    # Anything past the scripted segments just holds the last angle
    angle[t >= t0] = current
    return angle, rate


def generate_truth(cfg: SimConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (t, true_angle_deg, true_rate_dps)."""
    n = int(round(cfg.duration_s * cfg.sample_rate_hz))
    t = np.arange(n) * cfg.dt
    if cfg.profile == "sine":
        angle, rate = _sine_truth(t, cfg)
    elif cfg.profile == "tilts":
        angle, rate = _tilts_truth(t, cfg)
    else:
        raise ValueError(f"unknown profile: {cfg.profile!r}")
    return t, angle, rate


# --------------------------------------------------------------------------
# Sensor models
# --------------------------------------------------------------------------

def simulate_gyro(true_rate_dps: np.ndarray, cfg: SimConfig,
                  rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(0.0, cfg.gyro_noise_std_dps, size=true_rate_dps.shape)
    return true_rate_dps + cfg.gyro_bias_dps + noise


def simulate_accel(true_angle_deg: np.ndarray, cfg: SimConfig,
                   rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return raw (ax, az) in g, as the accelerometer registers would report."""
    theta = np.radians(true_angle_deg)
    ax = np.sin(theta) + rng.normal(0.0, cfg.accel_noise_std_g, size=theta.shape)
    az = np.cos(theta) + rng.normal(0.0, cfg.accel_noise_std_g, size=theta.shape)
    return ax, az


def accel_to_angle(ax: np.ndarray, az: np.ndarray) -> np.ndarray:
    """Tilt angle (deg) from the gravity vector. Same formula the firmware will use."""
    return np.degrees(np.arctan2(ax, az))


# --------------------------------------------------------------------------
# Top-level
# --------------------------------------------------------------------------

@dataclass
class SimData:
    t: np.ndarray
    true_angle: np.ndarray       # deg
    true_rate: np.ndarray        # deg/s
    gyro_rate: np.ndarray        # deg/s, measured
    accel_x: np.ndarray          # g, measured
    accel_z: np.ndarray          # g, measured
    accel_angle: np.ndarray      # deg, derived from accel_x/accel_z
    cfg: SimConfig


def simulate(cfg: SimConfig | None = None) -> SimData:
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(cfg.seed)
    t, angle, rate = generate_truth(cfg)
    gyro = simulate_gyro(rate, cfg, rng)
    ax, az = simulate_accel(angle, cfg, rng)
    return SimData(t, angle, rate, gyro, ax, az, accel_to_angle(ax, az), cfg)


def save_csv(data: SimData, path: str) -> None:
    """Dump one row per sample -- handy for replaying through the C filter later."""
    cols = np.column_stack([data.t, data.true_angle, data.true_rate,
                            data.gyro_rate, data.accel_x, data.accel_z,
                            data.accel_angle])
    header = "t_s,true_angle_deg,true_rate_dps,gyro_rate_dps,accel_x_g,accel_z_g,accel_angle_deg"
    np.savetxt(path, cols, delimiter=",", header=header, comments="", fmt="%.6f")
