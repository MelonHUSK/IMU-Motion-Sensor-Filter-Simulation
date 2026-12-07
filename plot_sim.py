"""
Run the single-axis IMU simulation and plot what each sensor tells you.

    python plot_sim.py                    # smooth-tilts profile
    python plot_sim.py --profile sine     # slow sine wave
    python plot_sim.py --csv data.csv     # also dump the raw samples
    python plot_sim.py --save sim.png     # save the figure instead of showing it
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from imu_sim import SimConfig, save_csv, simulate


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profile", choices=["tilts", "sine"], default="tilts")
    p.add_argument("--duration", type=float, default=60.0, help="seconds")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--csv", help="write raw samples to this CSV file")
    p.add_argument("--save", help="save the figure to this path instead of showing it")
    args = p.parse_args()

    cfg = SimConfig(profile=args.profile, duration_s=args.duration, seed=args.seed)
    d = simulate(cfg)

    if args.csv:
        save_csv(d, args.csv)
        print(f"wrote {len(d.t)} samples to {args.csv}")

    # Naive gyro-only angle: just integrate the rate. Shows the bias drift.
    gyro_angle = d.true_angle[0] + np.cumsum(d.gyro_rate) * cfg.dt

    accel_err = d.accel_angle - d.true_angle
    gyro_err = gyro_angle - d.true_angle
    print(f"samples: {len(d.t)} @ {cfg.sample_rate_hz:.0f} Hz, profile={cfg.profile}")
    print(f"accel angle error : mean {accel_err.mean():+.2f} deg, std {accel_err.std():.2f} deg")
    print(f"gyro-integrated   : final drift {gyro_err[-1]:+.2f} deg "
          f"(expected ~{cfg.gyro_bias_dps * cfg.duration_s:+.1f} from bias)")

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

    ax = axes[0]
    ax.plot(d.t, d.accel_angle, lw=0.6, alpha=0.6, label="accel angle (noisy, no drift)")
    ax.plot(d.t, gyro_angle, lw=1.2, label="gyro integrated (smooth, drifts)")
    ax.plot(d.t, d.true_angle, "k", lw=1.5, label="true angle")
    ax.set_ylabel("angle (deg)")
    ax.set_title("Single-axis IMU simulation: what each sensor says about the angle")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(d.t, d.gyro_rate, lw=0.6, alpha=0.7, label="gyro measured rate")
    ax.plot(d.t, d.true_rate, "k", lw=1.2, label="true rate")
    ax.set_ylabel("rate (deg/s)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)

    ax = axes[2]
    ax.plot(d.t, accel_err, lw=0.6, alpha=0.6, label="accel angle error")
    ax.plot(d.t, gyro_err, lw=1.2, label="gyro integrated error")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("error (deg)")
    ax.set_xlabel("time (s)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    if args.save:
        fig.savefig(args.save, dpi=120)
        print(f"saved figure to {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
