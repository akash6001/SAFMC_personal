"""2.4 GHz radio model and message protocols.

Channel (per packet, per receiver)
  PL = PL0 + 10 n log10(d) + sum(wall losses)            COST-231 multi-wall model
     + shadowing (log-normal, temporally correlated)      ITU-R P.1238 style
     + per-drone antenna loss, + landed-antenna loss (near the floor)
  small-scale fading: Rician (LOS, K dB) or Rayleigh (NLOS), drawn per packet
  PER: logistic around the ESP32-S3 sensitivity for the PHY rate (PER = 8 % at sensitivity)
MAC (per scheduler tick)
  CSMA/CA fair sharing of the airtime left by other 2.4 GHz users, a small residual
  collision probability among nodes that hear each other, and ALOHA-style collisions
  from hidden terminals whose signal at the receiver is within SIR of the wanted one.
Protocols
  espnow       connectionless broadcast, no ACK/retries (default 1 Mbps, <=250 B v1.0)
  espnow_mesh  as espnow + flooding relay with TTL and duplicate suppression
  wifi_ap      star via an access point/GCS: unicast uplink with retries, AP rebroadcast
  none         no radio (implicit coordination only)
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from .dynamics import LANDED, CRASHED

# ESP32-S3 typical RX sensitivity [ESP32-S3 datasheet, Table 6-4]
SENS = {1.0: -98.4, 2.0: -95.4, 5.5: -93.0, 11.0: -88.6, 6.0: -93.2, 54.0: -76.5,
        6.5: -92.6, 65.0: -74.2}
TTL_DEFAULT = {"beacon": 0, "map": 0, "keyframe": 0}


def sensitivity(rate):
    if rate in SENS:
        return SENS[rate]
    ks = sorted(SENS)
    k = min(ks, key=lambda r: abs(r - rate))
    return SENS[k]


class Msg:
    __slots__ = ("kind", "src", "origin", "seq", "size", "payload", "ttl", "t0")

    def __init__(self, kind, src, origin, seq, size, payload, ttl, t0):
        self.kind, self.src, self.origin, self.seq = kind, src, origin, seq
        self.size, self.payload, self.ttl, self.t0 = size, payload, ttl, t0


class Network:
    def __init__(self, cfg, arena, n_drones, rng):
        self.cfg = cfg
        c = cfg.comms
        self.c = c
        self.arena = arena
        self.N = n_drones
        self.n = n_drones + 1                  # + GCS / access point node
        self.gcs = n_drones
        self.rng = rng
        self.protocol = c.protocol
        self.queues = [deque() for _ in range(self.n)]
        self.inbox = [[] for _ in range(self.n)]
        self.seen = [set() for _ in range(self.n)]
        self.seq = np.zeros(self.n, int)
        self.ant = rng.normal(0, c.antenna_sigma_db, self.n)
        self.ant[self.gcs] = 2.0                # GCS/AP antenna gain
        self.shadow = np.zeros((self.n, self.n))
        self.PL = np.full((self.n, self.n), 200.0)
        self.nwalls = np.zeros((self.n, self.n), int)
        self.next_pl = 0.0
        self.last_pl_t = 0.0
        self.next_tx_ok = np.zeros(self.n)
        self.gcs_active = (self.protocol == "wifi_ap") or (cfg.tasks.allocation == "central")
        self.associated = np.ones(self.n, bool)
        if self.protocol == "wifi_ap":
            self.associated[:] = False
            self.associated[: min(self.N, c.ap_max_clients)] = True
            self.associated[self.gcs] = True
        self.stats = {"sent": {}, "delivered": {}, "dropped_queue": 0, "airtime_s": 0.0,
                      "lat_sum": 0.0, "lat_n": 0, "pkt_tx": 0}
        self.rate = c.ap_rate_mbps if self.protocol == "wifi_ap" else c.phy_rate_mbps
        self.sens = sensitivity(self.rate)
        self.interf_rise = max(0.0, 10 * math.log10(10 ** (c.interference_dbm / 10) + 10 ** (c.noise_floor_dbm / 10))
                               - c.noise_floor_dbm)

    # ------------------------------------------------------------------ geometry
    def node_pos(self, swarm):
        P = np.zeros((self.n, 3))
        P[: self.N, :2] = swarm.p
        P[: self.N, 2] = np.maximum(swarm.z, 0.03)
        P[self.gcs] = self.c.ap_pos
        return P

    def _update_pl(self, t, swarm):
        c = self.c
        P = self.node_pos(swarm)
        n = self.n
        iu = np.triu_indices(n, 1)
        d = np.linalg.norm(P[iu[0]] - P[iu[1]], axis=1)
        d = np.maximum(d, 0.1)
        nw = self.arena.walls_crossed(P[iu[0], :2], P[iu[1], :2])
        pl = c.pl0_db + 10 * c.path_loss_exp * np.log10(d) + nw * c.wall_loss_db
        M = np.zeros((n, n))
        M[iu] = pl
        M = M + M.T
        W = np.zeros((n, n), int)
        W[iu] = nw
        W = W + W.T
        # landed / crashed drones: antenna near the floor
        low = np.zeros(n)
        ph = swarm.phase
        low[: self.N] = np.where((ph == LANDED) | (ph == CRASHED) | (swarm.z < 0.05), c.landed_loss_db, 0.0)
        M = M + low[:, None] + low[None, :]
        np.fill_diagonal(M, 0)
        # temporally correlated shadowing
        dt = max(t - self.last_pl_t, 1e-3)
        rho = math.exp(-dt / c.shadow_tau_s)
        z = self.rng.normal(0, c.shadow_sigma_db, (n, n))
        z = (z + z.T) / math.sqrt(2)
        self.shadow = rho * self.shadow + math.sqrt(1 - rho * rho) * z
        np.fill_diagonal(self.shadow, 0)
        self.PL = M
        self.nwalls = W
        self.last_pl_t = t
        tx = np.full(n, c.tx_power_dbm)
        tx[self.gcs] = c.tx_power_dbm + 3
        self.Prx = tx[:, None] + self.ant[:, None] + self.ant[None, :] - self.PL - self.shadow   # mean rx power i->j
        self.cs = self.Prx >= c.cs_threshold_dbm

    # ------------------------------------------------------------------ API
    def send(self, src, kind, payload, size, t, ttl=None):
        if self.protocol == "none":
            return
        if ttl is None:
            ttl = TTL_DEFAULT.get(kind, self.c.mesh_ttl if self.protocol == "espnow_mesh" else 0)
            if self.protocol != "espnow_mesh":
                ttl = 0
        self.seq[src] += 1
        m = Msg(kind, src, src, int(self.seq[src]), int(size), payload, ttl, t)
        self.seen[src].add((src, m.seq))
        self._enqueue(src, m)
        self.stats["sent"][kind] = self.stats["sent"].get(kind, 0) + 1

    def _enqueue(self, i, m):
        q = self.queues[i]
        if len(q) >= self.c.queue_len:
            # drop the oldest non-critical message
            q.popleft()
            self.stats["dropped_queue"] += 1
        q.append(m)

    def receive(self, j, t):
        box = self.inbox[j]
        if not box:
            return []
        ready = [m for (tt, m) in box if tt <= t]
        self.inbox[j] = [(tt, m) for (tt, m) in box if tt > t]
        return ready

    # ------------------------------------------------------------------ scheduler
    def step(self, t, dt, swarm):
        if self.protocol == "none":
            return
        c = self.c
        if t >= self.next_pl:
            self._update_pl(t, swarm)
            self.next_pl = t + c.pl_update_s
        alive = np.ones(self.n, bool)
        alive[: self.N] = swarm.phase != CRASHED
        if not self.gcs_active:
            alive[self.gcs] = False
        # airtime demand per node this tick
        budget = dt * (1 - c.ext_busy_frac)
        frames = {}
        demand = np.zeros(self.n)
        for i in range(self.n):
            if not alive[i] or not self.queues[i] or not self.associated[i]:
                continue
            lst = []
            tot = 0.0
            for m in self.queues[i]:
                a = self._airtime(m.size)
                if tot + a > budget:
                    break
                lst.append((m, a))
                tot += a
            frames[i] = lst
            demand[i] = tot
        if not frames:
            return
        active = np.array(sorted(frames))
        # fair share among nodes that sense each other
        share = np.ones(self.n)
        for i in active:
            nb = active[self.cs[i, active] | (active == i)]
            D = demand[nb].sum()
            if D > budget:
                share[i] = budget / D
        sent_air = np.zeros(self.n)
        tx_lists = {}
        for i in active:
            allow = demand[i] * share[i]
            lst = []
            used = 0.0
            for (m, a) in frames[i]:
                if used + a > allow + 1e-9:
                    break
                lst.append((m, a))
                used += max(a, c.min_interpacket_s * self._nfrag(m.size))
            for _ in lst:
                self.queues[i].popleft()
            tx_lists[i] = lst
            sent_air[i] = used
            self.stats["airtime_s"] += used
        # deliveries
        for i, lst in tx_lists.items():
            t_off = 0.0
            for (m, a) in lst:
                t_off += a
                self._deliver(i, m, a, t + t_off, sent_air, active, dt, alive)

    def _nfrag(self, size):
        return max(1, int(math.ceil(size / self.c.payload_max)))

    def _airtime(self, size):
        c = self.c
        nf = self._nfrag(size)
        per = min(size, c.payload_max)
        pre = c.preamble_us if self.rate <= 2.0 or self.rate in (5.5, 11.0) else 20.0
        a = nf * (pre * 1e-6 + (c.overhead_bytes + per) * 8 / (self.rate * 1e6))
        if self.protocol == "wifi_ap":
            a *= 1.15   # SIFS + ACK
        return a

    def _p_link(self, i, rx, a, sent_air, active, dt):
        """Success probability of one packet from i to receivers rx (array)."""
        c = self.c
        pr = self.Prx[i, rx].copy()
        # small-scale fading
        los = self.nwalls[i, rx] == 0
        K = 10 ** (c.rician_k_db / 10)
        nrx = len(rx)
        sig = np.sqrt(np.where(los, 1 / (2 * (K + 1)), 0.5))
        mu = np.where(los, np.sqrt(K / (K + 1)), 0.0)
        hx = mu + sig * self.rng.normal(size=nrx)
        hy = sig * self.rng.normal(size=nrx)
        fade_db = 10 * np.log10(np.maximum(hx * hx + hy * hy, 1e-6))
        p_eff = pr + fade_db
        sens = self.sens + self.interf_rise
        per = 1.0 / (1.0 + np.exp((p_eff - sens + 2.44) / 1.0))
        ps = 1 - per
        # collisions
        others = active[active != i]
        if len(others):
            coll_ok = np.ones(nrx)
            for k in others:
                if sent_air[k] <= 0:
                    continue
                hears = self.cs[i, k] and self.cs[k, i]
                if hears:
                    p_ov = 0.02 * min(1.0, sent_air[k] / dt * 4)
                    coll_ok *= (1 - p_ov)
                else:
                    p_ov = min(1.0, (a + sent_air[k]) / dt)
                    strong = (self.Prx[k, rx] > pr - c.sir_db)
                    coll_ok *= np.where(strong, 1 - p_ov, 1.0)
            ps = ps * coll_ok
        return ps

    def _deliver(self, i, m, a, t_done, sent_air, active, dt, alive):
        c = self.c
        nf = self._nfrag(m.size)
        if self.protocol == "wifi_ap" and i != self.gcs:
            rx = np.array([self.gcs])
        else:
            rx = np.array([j for j in range(self.n) if j != i and alive[j] and self.associated[j]])
            if self.protocol != "wifi_ap" and not self.gcs_active:
                rx = rx[rx != self.gcs]
        if len(rx) == 0:
            return
        ps = self._p_link(i, rx, a / nf, sent_air, active, dt) ** nf
        if self.protocol == "wifi_ap" and i != self.gcs:
            ps = 1 - (1 - ps) ** (1 + c.retries)
        ok = self.rng.random(len(rx)) < ps
        lat = 0.002
        for j in rx[ok]:
            self._arrive(int(j), m, t_done + lat)

    def _arrive(self, j, m, t):
        key = (m.origin, m.seq)
        if key in self.seen[j]:
            return
        self.seen[j].add(key)
        self.stats["delivered"][m.kind] = self.stats["delivered"].get(m.kind, 0) + 1
        self.stats["lat_sum"] += t - m.t0
        self.stats["lat_n"] += 1
        if j < self.N or j == self.gcs:
            self.inbox[j].append((t, m))
        # relays
        if self.protocol == "espnow_mesh" and m.ttl > 0:
            r = Msg(m.kind, j, m.origin, m.seq, m.size, m.payload, m.ttl - 1, m.t0)
            self._enqueue(j, r)
        if self.protocol == "wifi_ap" and j == self.gcs and m.origin != self.gcs:
            r = Msg(m.kind, j, m.origin, m.seq, m.size, m.payload, 0, m.t0)
            self._enqueue(j, r)

    def pdr(self):
        """Delivered / (sent x potential receivers) per kind (rough link-level PDR)."""
        out = {}
        for k, s in self.stats["sent"].items():
            out[k] = self.stats["delivered"].get(k, 0) / max(s * max(self.N - 1, 1), 1)
        return out
