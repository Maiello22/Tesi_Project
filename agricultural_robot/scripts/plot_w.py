#!/usr/bin/env python3
"""Grafico della manipolabilita' w durante un'ispezione, da una registrazione rosbag2.

Registrazione (prima di lanciare l'ispezione, in un terminale con l'ambiente ROS caricato):
    ros2 bag record --use-sim-time -o ispezione_w /clik/error /inspection/state /joint_states

Grafico (dopo l'ispezione):
    python3 plot_w.py ispezione_w                 # w da /clik/error/data[8], quella del CLIK
    python3 plot_w.py ispezione_w --from-joints   # w ricalcolata da /joint_states (formula chiusa del UR5e)

Uscita: ispezione_w_w.png nella cartella corrente (o il percorso dato con --out).
"""
import argparse
import math
import re

import numpy as np

# Parametri UR5e (DH standard), gli stessi di ur5e_select.py
A2, A3, D5 = -0.425, -0.3922, 0.0997
JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
          "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]

W_MIN = 0.03      # soglia del DLS (manipulability_threshold)
W_REF = 0.08      # sel_w_ref
W_MAX = 0.1207    # massimo teorico del UR5e (|elbow_joint| = 72,4 gradi, |wrist_2_joint| = 90 gradi)

PHASES = [("SCAN", "#cfe8ff", "scansione"), ("PLAN", "#eeeeee", "piano"),
          ("STAGE", "#d6f0d0", "avvicinamento"), ("OBL", "#ffe8c2", "viste oblique"),
          ("HOME", "#ead6f5", "ritorno"), ("NEXT", "#ffffff", ""), ("DONE", "#ffffff", ""),
          ("INIT", "#ffffff", "")]


def manipulability(q):
    """w = |det J| in forma chiusa (come ur5e_select.manipulability); indipendente dal punto utensile."""
    f3, f5 = math.sin(q[2]), math.sin(q[4])
    fs = A2 * math.cos(q[1]) + A3 * math.cos(q[1] + q[2]) + D5 * math.sin(q[1] + q[2] + q[3])
    return abs(A2 * A3 * f3 * f5 * fs)


def read_bag(path):
    """Restituisce {topic: [(t_secondi, messaggio), ...]} dalla registrazione."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id=""),
                rosbag2_py.ConverterOptions("", ""))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    classes = {n: get_message(t) for n, t in types.items()}
    out = {n: [] for n in types}
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        out[topic].append((t_ns * 1e-9, deserialize_message(data, classes[topic])))
    return out


def w_from_error(msgs, index=8):
    t = np.array([m[0] for m in msgs])
    w = np.array([m[1].data[index] if len(m[1].data) > index else np.nan for m in msgs])
    return t, w


def w_from_joints(msgs):
    t, w = [], []
    for ts, m in msgs:
        try:
            q = [m.position[m.name.index(n)] for n in JOINTS]
        except ValueError:
            continue
        t.append(ts)
        w.append(manipulability(q))
    return np.array(t), np.array(w)


def states_from(msgs):
    """[(t, testo dello stato)] da /inspection/state."""
    return [(ts, m.data) for ts, m in msgs]


def plot(t, w, states, out_png, title="Manipolabilità w durante l'ispezione"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t0 = t[0] if len(t) else 0.0
    fig, ax = plt.subplots(figsize=(11, 4.8))
    used = set()
    for i, (ts, txt) in enumerate(states):
        t_end = states[i + 1][0] if i + 1 < len(states) else (t[-1] if len(t) else ts)
        for key, color, label in PHASES:
            if txt.startswith(key):
                ax.axvspan(ts - t0, t_end - t0, color=color, alpha=0.8, lw=0,
                           label=label if label and label not in used else None)
                if label:
                    used.add(label)
                break
    ax.plot(t - t0, w, color="#1f3a5f", lw=1.4, label="w")
    ax.axhline(W_MIN, color="#c0392b", ls="--", lw=1, label=f"soglia DLS {W_MIN}")
    ax.axhline(W_REF, color="#27ae60", ls=":", lw=1, label=f"w di riferimento {W_REF}")
    ax.axhline(W_MAX, color="#7f8c8d", ls="-.", lw=1, label=f"massimo teorico {W_MAX}")
    ax.set_xlabel("tempo dall'inizio della registrazione [s]")
    ax.set_ylabel("w = |det J|")
    ax.set_ylim(0, max(0.14, float(np.nanmax(w)) * 1.05 if len(w) else 0.14))
    ax.set_xlim(0, (t[-1] - t0) if len(t) else 1)
    ax.set_title(title)
    ax.legend(loc="lower right", ncol=3, fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)

    if len(w):
        below = float(np.mean(w < W_MIN)) * 100
        print(f"w minima {np.nanmin(w):.4f}, massima {np.nanmax(w):.4f}; "
              f"{below:.1f}% dei campioni sotto {W_MIN}")
    print(f"grafico salvato in {out_png}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("bag", help="cartella della registrazione rosbag2")
    ap.add_argument("--from-joints", action="store_true", help="ricalcola w da /joint_states")
    ap.add_argument("--index", type=int, default=8, help="indice di w in /clik/error (default 8)")
    ap.add_argument("--out", default=None, help="file PNG di uscita")
    a = ap.parse_args()

    bag = read_bag(a.bag)
    if a.from_joints:
        t, w = w_from_joints(bag.get("/joint_states", []))
    else:
        t, w = w_from_error(bag.get("/clik/error", []), a.index)
    if len(t) == 0:
        raise SystemExit("nessun campione: controlla i topic registrati")
    out = a.out or re.sub(r"[/\\]+$", "", a.bag) + "_w.png"
    plot(t, w, states_from(bag.get("/inspection/state", [])), out)


if __name__ == "__main__":
    main()