"""
N-body simulation of the virial theorem for a "star".

This is a simplified simulation, so we neglect gas
pressure and fusion. We also neglect stochastic 
processes like thermal motion.
Also for computational complexity purposes, we have
[G] = [M] = [R] = 1.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

N = 500            # number of particles
G = 1.0
EPS = 0.05         # Plummer softening length (cf. https://en.wikipedia.org/wiki/Plummer_model)
DT = 0.005         # time step
T_END = 20.0
Q0 = 0.5           # initial 2T/|V|
SAVE_EVERY = 20    # steps between animation frames

rng = np.random.default_rng(196)
m = np.full(N, 1.0 / N)
upper = np.triu_indices(N, k=1)


def forces(pos):
    """
    Return accelerations and softened potential energy.
    """
    d = pos[None, :, :] - pos[:, None, :]          # d[i, j] = r_j - r_i
    r2 = np.einsum("ijk,ijk->ij", d, d) + EPS**2
    inv_r = 1.0 / np.sqrt(r2)
    inv_r3 = inv_r / r2
    np.fill_diagonal(inv_r3, 0.0)
    acc = G * np.einsum("ij,ijk->ik", inv_r3 * m[None, :], d)
    V = -G * np.sum(m[upper[0]] * m[upper[1]] * inv_r[upper])
    return acc, V


def kinetic(vel):
    # return KE
    return 0.5 * np.sum(m[:, None] * vel**2)


# initial conditions: uniform sphere with random velocities
direction = rng.normal(size=(N, 3))
direction /= np.linalg.norm(direction, axis=1)[:, None]
pos = direction * rng.random(N)[:, None] ** (1 / 3)
pos -= pos.mean(axis=0)

vel = rng.normal(size=(N, 3))
vel -= vel.mean(axis=0)
acc, V = forces(pos)
vel *= np.sqrt(Q0 * abs(V) / (2 * kinetic(vel)))

# leapfrog integration (cf. https://en.wikipedia.org/wiki/Leapfrog_integration)
steps = int(round(T_END / DT))
t = np.arange(steps + 1) * DT
T_hist = np.empty(steps + 1)
V_hist = np.empty(steps + 1)
T_hist[0], V_hist[0] = kinetic(vel), V
frames, frame_idx = [pos.copy()], [0]

for n in range(1, steps + 1):
    vel += 0.5 * DT * acc
    pos += DT * vel
    acc, V = forces(pos)
    vel += 0.5 * DT * acc
    T_hist[n], V_hist[n] = kinetic(vel), V
    if n % SAVE_EVERY == 0:
        frames.append(pos.copy())
        frame_idx.append(n)

E_hist = T_hist + V_hist
count = np.arange(1, steps + 1 + 1)
T_avg = np.cumsum(T_hist) / count
V_avg = np.cumsum(V_hist) / count
ratio = 2 * T_hist / np.abs(V_hist)
ratio_avg = 2 * T_avg / np.abs(V_avg)

late = t >= 5.0   # skip the initial collapse
late_ratio = 2 * T_hist[late].mean() / abs(V_hist[late].mean())
drift = np.max(np.abs((E_hist - E_hist[0]) / E_hist[0]))
print(f"2<T>/|<V>| over whole run: {ratio_avg[-1]:.3f}")
print(f"2<T>/|<V>| for t >= 5:     {late_ratio:.3f}")
print(f"Max relative energy error: {drift:.2e}")

# static plots
fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
a1.plot(t, T_hist, label="T (kinetic)", color="tab:red")
a1.plot(t, V_hist, label="V (potential)", color="tab:blue")
a1.plot(t, E_hist, label="E = T + V", color="black")
a1.set_ylabel("Energy")
a1.legend(ncol=3)
a1.set_title("Energies over time")
a2.plot(t, ratio, label="instantaneous 2T/|V|", color="tab:purple", alpha=0.5)
a2.plot(t, ratio_avg, label="running 2⟨T⟩/|⟨V⟩|", color="tab:purple", lw=2)
a2.axhline(1, ls="--", color="gray", label="virial theorem")
a2.set_xlabel("Time")
a2.set_ylabel("Virial ratio")
a2.legend()
fig.tight_layout()
fig.savefig("virial_energies.png", dpi=160)
plt.close(fig)

# animation/gif
fig = plt.figure(figsize=(10, 4.8))
ax = fig.add_subplot(1, 2, 1)
en = fig.add_subplot(1, 2, 2)
scat = ax.scatter(frames[0][:, 0], frames[0][:, 1], s=6, color="darkorange")
ax.set_xlim(-2, 2)
ax.set_ylim(-2, 2)
ax.set_aspect("equal")
ax.set_title("Star (x-y projection)")
label = ax.text(0.03, 0.97, "", transform=ax.transAxes, va="top",
                family="monospace", fontsize=9)

lines = [en.plot([], [], color=c, label=s)[0]
         for c, s in (("tab:red", "T"), ("tab:blue", "V"), ("black", "E"))]
en.set_xlim(0, T_END)
en.set_ylim(V_hist.min() * 1.1, T_hist.max() * 1.3)
en.set_xlabel("Time")
en.set_title("Energies")
en.legend(loc="upper right", ncol=3)
fig.tight_layout()


def update(k):
    n = frame_idx[k]
    scat.set_offsets(frames[k][:, :2])
    for line, data in zip(lines, (T_hist, V_hist, E_hist)):
        line.set_data(t[:n + 1], data[:n + 1])
    label.set_text(f"t = {t[n]:5.2f}\nT = {T_hist[n]: .3f}\n"
                   f"V = {V_hist[n]: .3f}\nE = {E_hist[n]: .3f}\n"
                   f"2<T>/|<V>| = {ratio_avg[n]:.3f}")
    return [scat, label, *lines]


anim = FuncAnimation(fig, update, frames=len(frames))
anim.save("virial_star.gif", writer=PillowWriter(fps=20), dpi=80)
plt.close(fig)
