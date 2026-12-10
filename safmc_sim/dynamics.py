"""Quadrotor planar dynamics, PX4 position-control cascade and EKF2 odometry errors.

Physics (world frame W, per drone):
    a_cmd_W = R(yaw_true - yaw_L) a_sp_L          # PX4 tilts using its *estimated* heading
    a      <- first-order lag (tau_att) towards a_cmd_W
    v'     = a - k_drag v + w_turb                # OU turbulence (prop-wash, indoor air)
    p'     = v

PX4 (in its local frame L, using its estimates p_L, v_L):
    v_sp = sat(MPC_XY_P (sp_L - p_L), v_max)
    a_sp = P ev + I int(ev) - D dv_L/dt,  |a_sp| <= g tan(MPC_TILTMAX_AIR)

EKF2 optical-flow odometry (no compass, gyro-only heading):
    v_body_meas = (1 + s) R(-yaw_true) v + n_v      s ~ N(2 %, 1 %)   [urex 4.4: 2-3 % over-read]
    v_L         = R(yaw_L) v_body_meas = (1+s) R(dpsi) v + ...
    p_L        += v_L dt
    dpsi = yaw_L - yaw_true  integrates gyro bias  [urex 5.2: drift < 0.03 deg/s]
Optional: position resets, flow dropouts over poor-texture floor -> position freeze ->
PX4 position-loss failsafe (land in place), as seen in lab session 2.
"""
from __future__ import annotations

import math

import numpy as np

from . import geometry as G

WAIT, TAKEOFF, AIR, LANDING, LANDED, CRASHED = range(6)
PHASE_NAMES = ["wait", "takeoff", "air", "landing", "landed", "crashed"]
GRAV = 9.81


class Swarm:
    def __init__(self, cfg, arena, start_poses_assumed, rng):
        self.cfg = cfg
        self.arena = arena
        self.rng = rng
        N = len(start_poses_assumed)
        self.N = N
        d, o, px = cfg.drone, cfg.odom, cfg.px4
        S = np.asarray(start_poses_assumed, float)
        self.start_assumed = S.copy()
        # true initial pose = assumed + hand-placement error
        self.p = S[:, :2] + rng.normal(0, d.placement_pos_sigma, (N, 2))
        yaw_err = rng.normal(0, math.radians(d.placement_yaw_sigma_deg), N)
        self.yaw = G.wrap(S[:, 2] + yaw_err)
        self.v = np.zeros((N, 2))
        self.acc = np.zeros((N, 2))
        self.z = np.zeros(N)
        self.turb = np.zeros((N, 2))
        # PX4 estimate (local frame L == assumed world frame at start)
        self.pL = S[:, :2].copy()
        self.vL = np.zeros((N, 2))
        self.yawL = S[:, 2].copy()
        self.dpsi = G.wrap(self.yawL - self.yaw)
        self.scale = rng.normal(o.scale_mean, o.scale_sigma, N)
        self.gyro_bias = rng.normal(0, math.radians(o.gyro_bias_sigma_dps), N)
        self.vnoise = np.zeros((N, 2))
        self.vI = np.zeros((N, 2))
        self.vL_prev = np.zeros((N, 2))
        self.flow_ok = np.ones(N, bool)
        self.dropout_until = np.zeros(N)
        self.pos_lost_t = np.zeros(N)
        # setpoints (L frame)
        self.sp_L = self.pL.copy()
        self.yaw_sp_L = self.yawL.copy()
        self.vmax_cmd = np.full(N, px.MPC_XY_VEL_MAX)
        # phases
        self.phase = np.full(N, WAIT)
        self.phase_t = np.zeros(N)
        self.takeoff_time = np.full(N, np.inf)
        self.touchdown_t = np.full(N, np.nan)
        self.crash_reason = [""] * N
        self.crash_log = []
        self.land_reason = [""] * N
        self.on_drone = np.zeros(N, bool)
        self.exited_start = np.zeros(N, bool)
        # battery: remaining hover-seconds
        self.endurance = d.hover_endurance_s * (1 + rng.normal(0, d.endurance_spread, N))
        self.energy = self.endurance.copy()
        self.dist_flown = np.zeros(N)
        self.n_resets = np.zeros(N, int)
        self.t = 0.0

    # -------------------------------------------------------------- helpers
    @property
    def airborne(self):
        return (self.phase == TAKEOFF) | (self.phase == AIR) | (self.phase == LANDING)

    @property
    def flying(self):
        return self.phase == AIR

    def odom_pose(self, i):
        return np.array([self.pL[i, 0], self.pL[i, 1], self.yawL[i]])

    def odom_poses(self):
        return np.column_stack([self.pL, self.yawL])

    def true_pose(self, i):
        return np.array([self.p[i, 0], self.p[i, 1], self.yaw[i]])

    def battery_frac(self):
        return self.energy / self.endurance

    def command_takeoff(self, i):
        if self.phase[i] == WAIT:
            self.phase[i] = TAKEOFF
            self.phase_t[i] = 0.0
            self.takeoff_time[i] = self.t
            self.sp_L[i] = self.pL[i]

    def command_land(self, i, reason=""):
        if self.phase[i] in (TAKEOFF, AIR):
            self.phase[i] = LANDING
            self.phase_t[i] = 0.0
            self.land_reason[i] = reason
            # hold current estimated position
            self.sp_L[i] = self.pL[i]

    def set_setpoint_L(self, i, sp, yaw_sp=None, vmax=None):
        self.sp_L[i] = sp
        if yaw_sp is not None:
            self.yaw_sp_L[i] = yaw_sp
        if vmax is not None:
            self.vmax_cmd[i] = vmax

    def crash(self, i, reason):
        if self.phase[i] != CRASHED:
            self.crash_log.append((round(self.t, 1), int(i), reason, self.p[i].round(2).tolist(), PHASE_NAMES[self.phase[i]]))
            self.phase[i] = CRASHED
            self.crash_reason[i] = reason
            self.v[i] = 0
            self.z[i] = 0
            self.p[i] += self.rng.normal(0, 0.1, 2)

    # -------------------------------------------------------------- step
    def step(self, dt):
        cfg = self.cfg
        d, o, px = cfg.drone, cfg.odom, cfg.px4
        N = self.N
        self.t += dt
        self.phase_t += dt
        air = self.airborne
        idx = np.nonzero(air)[0]
        if len(idx):
            self._control_and_integrate(idx, dt)
        self._vertical(dt)
        self._odometry(idx, dt)
        self._battery(dt)
        self._collisions()
        # start-area exit (run start trigger) [booklet 3.3.1 rule 4]
        out = air & (self.p[:, 1] + d.radius > self.arena.y_band)
        self.exited_start |= out

    def _control_and_integrate(self, idx, dt):
        cfg = self.cfg
        d, px = cfg.drone, cfg.px4
        rng = self.rng
        # ---- PX4 position + velocity loops (L frame)
        e = self.sp_L[idx] - self.pL[idx]
        vsp = px.MPC_XY_P * e
        vmax = np.minimum(self.vmax_cmd[idx], px.MPC_XY_VEL_MAX)
        sp_n = np.linalg.norm(vsp, axis=1)
        k = np.where(sp_n > vmax, vmax / np.maximum(sp_n, 1e-9), 1.0)
        vsp *= k[:, None]
        ev = vsp - self.vL[idx]
        self.vI[idx] = np.clip(self.vI[idx] + ev * dt, -1.0, 1.0)
        dvdt = (self.vL[idx] - self.vL_prev[idx]) / dt
        a_sp = px.MPC_XY_VEL_P_ACC * ev + px.MPC_XY_VEL_I_ACC * self.vI[idx] - px.MPC_XY_VEL_D_ACC * dvdt
        amax = GRAV * math.tan(math.radians(px.MPC_TILTMAX_AIR))
        an = np.linalg.norm(a_sp, axis=1)
        a_sp *= np.where(an > amax, amax / np.maximum(an, 1e-9), 1.0)[:, None]
        # ---- physical response: PX4 tilts with its estimated heading
        a_cmd = G.rotate(a_sp, -self.dpsi[idx])
        alpha = min(1.0, dt / d.tau_att)
        self.acc[idx] += (a_cmd - self.acc[idx]) * alpha
        tau_w = d.turbulence_tau
        self.turb[idx] += (-self.turb[idx] / tau_w) * dt + d.turbulence_acc * math.sqrt(2 * dt / tau_w) * rng.normal(size=(len(idx), 2))
        # on the ground during takeoff/landing touch: no lateral motion
        lat = self.z[idx] > 0.05
        a_tot = self.acc[idx] - d.drag * self.v[idx] + self.turb[idx]
        a_tot[~lat] = 0.0
        self.v[idx] += a_tot * dt
        self.v[idx[~lat]] = 0.0
        step = self.v[idx] * dt
        self.p[idx] += step
        self.dist_flown[idx] += np.linalg.norm(step, axis=1)
        # ---- yaw: PX4 tracks yaw setpoint on its estimate (rate limited)
        dy = G.wrap(self.yaw_sp_L[idx] - self.yawL[idx])
        rmax = math.radians(60.0) * dt
        dyc = np.clip(dy, -rmax, rmax)
        self.yawL[idx] = G.wrap(self.yawL[idx] + dyc)
        self.yaw[idx] = G.wrap(self.yawL[idx] - self.dpsi[idx])

    def _vertical(self, dt):
        cfg = self.cfg
        d, px = cfg.drone, cfg.px4
        alt = d.flight_alt
        for i in np.nonzero(self.phase == TAKEOFF)[0]:
            self.z[i] = min(alt, self.z[i] + px.MPC_TKO_SPEED * 0.5 * dt)
            if self.z[i] >= alt - 1e-6 and self.phase_t[i] > alt / (px.MPC_TKO_SPEED * 0.5) + d.takeoff_hold_s:
                self.phase[i] = AIR
                self.phase_t[i] = 0.0
        for i in np.nonzero(self.phase == LANDING)[0]:
            if self.z[i] > 0:
                self.z[i] = max(0.0, self.z[i] - px.MPC_LAND_SPEED * dt)
                if self.z[i] <= 0:
                    self.touchdown_t[i] = self.t
                    self.v[i] = 0
            elif self.t - self.touchdown_t[i] >= d.land_detect_s:
                self._touchdown(i)

    def _touchdown(self, i):
        d = self.cfg.drone
        rng = self.rng
        s = d.touchdown_slide_sigma * (4.0 if rng.random() < d.touchdown_slide_big_p else 1.0)
        self.p[i] += rng.normal(0, s, 2)
        self.phase[i] = LANDED
        self.phase_t[i] = 0.0
        self.v[i] = 0
        self.acc[i] = 0
        # landed on another landed drone? (pillar base -> tips over)
        others = np.nonzero((self.phase == LANDED) & (np.arange(self.N) != i))[0]
        if len(others):
            dd = np.linalg.norm(self.p[others] - self.p[i], axis=1)
            if dd.min() < 1.6 * d.radius:
                self.on_drone[i] = True
        if self.arena.ground_clearance(self.p[i][None])[0] < 0.6 * d.radius:
            self.crash(i, "landed on obstacle")

    def _odometry(self, idx, dt):
        cfg = self.cfg
        o = cfg.odom
        rng = self.rng
        if len(idx) == 0:
            return
        tau = o.vel_noise_tau
        self.vnoise[idx] += (-self.vnoise[idx] / tau) * dt + o.vel_noise * math.sqrt(2 * dt / tau) * rng.normal(size=(len(idx), 2))
        # flow availability (poor texture floor patches)
        if len(self.arena.poor_floor):
            poor = self.arena.poor_floor_at(self.p[idx])
            start = poor & (self.dropout_until[idx] < self.t) & (rng.random(len(idx)) < o.dropout_rate_hz * dt)
            for j in idx[start]:
                self.dropout_until[j] = self.t + rng.uniform(*o.dropout_dur_s)
        ok = self.dropout_until[idx] <= self.t
        self.flow_ok[idx] = ok
        # body-frame measured velocity -> PX4 local frame
        vb = (1 + self.scale[idx])[:, None] * G.rotate(self.v[idx], -self.yaw[idx]) + self.vnoise[idx]
        vL_new = G.rotate(vb, self.yawL[idx])
        on_ground = self.z[idx] <= 0.02
        vL_new[on_ground] = 0.0
        vL_new[~ok] = 0.0          # EKF position freezes when flow is lost [lab session 2]
        self.vL_prev[idx] = self.vL[idx]
        self.vL[idx] = vL_new
        self.pL[idx] += vL_new * dt
        # position-loss failsafe
        lost = ~ok
        self.pos_lost_t[idx] = np.where(lost, self.pos_lost_t[idx] + dt, 0.0)
        for j in idx[self.pos_lost_t[idx] > o.failsafe_after_s]:
            if self.phase[j] in (TAKEOFF, AIR):
                self.command_land(j, "position loss failsafe")
        # gyro heading drift
        rw = math.radians(o.gyro_rw_dps_sqrt_s) * math.sqrt(dt)
        self.dpsi[idx] = G.wrap(self.dpsi[idx] + self.gyro_bias[idx] * dt + rw * rng.normal(size=len(idx)))
        self.yaw[idx] = G.wrap(self.yawL[idx] - self.dpsi[idx])
        # EKF position resets (residual after the ESP32 de-jumps them)
        if o.reset_rate_hz > 0:
            r = rng.random(len(idx)) < o.reset_rate_hz * dt
            for j in idx[r]:
                self.pL[j] += rng.normal(0, o.reset_sigma, 2)
                self.n_resets[j] += 1

    def _battery(self, dt):
        d = self.cfg.drone
        air = self.airborne
        sp2 = np.sum(self.v ** 2, axis=1)
        self.energy[air] -= dt * (1 + d.speed_power_coeff * sp2[air])
        low = air & (self.energy < d.battery_land_frac * self.endurance)
        for i in np.nonzero(low & (self.phase != LANDING))[0]:
            self.command_land(i, "battery failsafe")
        dead = air & (self.energy <= 0)
        for i in np.nonzero(dead)[0]:
            self.crash(i, "battery empty")

    def _collisions(self):
        d = self.cfg.drone
        rng = self.rng
        A = self.arena
        fly = self.airborne & (self.z > 0.05)
        idx = np.nonzero(fly)[0]
        if len(idx) == 0:
            return
        P = self.p[idx]
        clr = A.wall_clearance(P)
        hit = clr < d.radius - d.wall_contact_margin
        for j in idx[hit]:
            self.crash(j, "wall/pillar collision")
        out = ~A.in_field(P)
        for j in idx[out & ~hit]:
            self.crash(j, "left field (net)")
        idx = np.nonzero(self.airborne & (self.z > 0.05))[0]
        if len(idx) > 1:
            P = self.p[idx]
            D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
            iu = np.triu_indices(len(idx), 1)
            close = D[iu] < 2 * d.radius
            for a, b in zip(iu[0][close], iu[1][close]):
                ia, ib = idx[a], idx[b]
                if abs(self.z[ia] - self.z[ib]) > d.body_height * 2:
                    continue
                if rng.random() < d.crash_on_contact_p:
                    self.crash(ia, "drone-drone collision")
                    self.crash(ib, "drone-drone collision")
