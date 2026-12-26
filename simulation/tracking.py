"""Online tracking of anonymous polar returns and relative-phase traffic state."""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from math import cos, exp, hypot, isfinite, radians, sin

import numpy as np


# Set before training. The acceleration scale is an assumed process disturbance.
KALMAN_CONFIG = {
    'motion_model': 'constant longitudinal velocity; independent acceleration disturbance per interval',
    'state_order': ['upstream_distance_m', 'forward_speed_mps'],
    'process_acceleration_std_mps2': 1.5,
    'initial_speed_std_without_doppler_mps': 13.89,
    'measurement_model': 'diagonal: projected polar distance variance and projected Doppler variance',
    'minimum_measurement_variance': 1e-8,
}


@dataclass(frozen=True, slots=True)
class Track:
    track_id: int
    approach: str
    distance_m: float
    lateral_m: float
    speed_mps: float
    acceleration_mps2: float
    continuous_wait_s: float
    accumulated_wait_s: float
    lane_weights: tuple
    measured: bool


@dataclass(slots=True)
class _History:
    track: Track
    last_seen: float
    last_distance: float
    last_speed: float
    stopped_sample: bool
    covariance: tuple | None = None


@dataclass(slots=True)
class _Measurement:
    index: int
    distance: float
    lateral: float
    speed: float
    lateral_std: float
    speed_std: float
    usable_doppler: bool


class KalmanRadarTracker:
    """Associate each radar separately, using only its packets and surveyed geometry.

    All positions are in road coordinates. Distance increases upstream, forward
    speed is positive towards the stop line. Local IDs expire after short gaps.
    """

    def __init__(self, calibrations, range_std_m=.30, azimuth_std_deg=.5,
                 radial_speed_std_mps=.15, max_missed_s=2, *, obs_range=150):
        if any(not isfinite(x) or x < 0 for x in
               (range_std_m, azimuth_std_deg, radial_speed_std_mps, max_missed_s)):
            raise ValueError("Tracking uncertainties and maximum gap must be finite and nonnegative")
        if obs_range not in (30, 150):
            raise ValueError("Observation range must be 30 or 150 metres")
        self.obs_range = obs_range
        self.calibrations = calibrations
        self.range_std = range_std_m
        self.angle_std = radians(azimuth_std_deg)
        self.doppler_std = radial_speed_std_mps
        self.max_missed = max_missed_s
        self.history = {}
        self.next_id = 1
        self.last_time = None
        self.detection_track_ids = []

    def _project(self, detection, index):
        cal = self.calibrations[detection.approach]
        distance, lateral, speed = cal.project(detection)
        centers = cal.lane_centers
        half_width = .5 * (centers[1] - centers[0])
        if (not all(map(isfinite, (distance, lateral, speed))) or
                not 0 <= distance <= self.obs_range or not centers[0]-half_width <= lateral <= centers[-1]+half_width):
            return None
        direction_cosine = (distance - cal.sensor_distance_m) / max(detection.range_m, 1e-6)
        usable = abs(direction_cosine) >= .25
        speed_std = self.doppler_std / max(.25, abs(direction_cosine))
        if usable and speed < -max(.75, 3 * speed_std):
            return None
        theta = detection.azimuth_rad
        lateral_std = max(.20, hypot(self.range_std * sin(theta),
                                     self.angle_std * detection.range_m * cos(theta)))
        return _Measurement(index, distance, lateral, max(0., speed) if usable else 0.,
                            lateral_std, speed_std, usable)

    @staticmethod
    def _lane_weights(lateral, centers, std):
        # Gaussian likelihood at the surveyed lane centres. Keep plausible lanes
        # and normalize again so that each track contributes exactly one vehicle.
        scores = [-.5 * ((lateral-center) / std)**2 for center in centers]
        best = max(scores)
        weights = [exp(s-best) if s-best >= -4.6 else 0. for s in scores]
        total = sum(weights)
        return tuple(w / total for w in weights)

    @staticmethod
    def _predict(track, dt):
        return track.distance_m - dt * track.speed_mps, track.speed_mps

    @staticmethod
    def _predict_covariance(covariance, dt):
        # F = [[1,-dt],[0,1]], G = [-dt^2/2,dt]. Store only Pdd, Pdv, Pvv.
        dd, dv, vv = covariance
        variance = KALMAN_CONFIG['process_acceleration_std_mps2'] ** 2
        qvv = variance * dt * dt
        return (dd - 2 * dt * dv + dt * dt * vv + .25 * dt * dt * qvv,
                dv - dt * vv - .5 * dt * qvv, vv + qvv)

    def _longitudinal(self, approach, m, history, t, dt):
        cal = self.calibrations[approach]
        axial = m.distance - cal.sensor_distance_m
        cross = m.lateral - cal.sensor_lateral_m
        ground_squared = max(axial * axial + cross * cross, 1e-12)
        # x = sqrt(r^2-h^2) cos(theta), dx/dr = r*x/ground^2, dx/dtheta = -cross.
        dd_range = (self.range_std * axial / ground_squared) ** 2
        floor = KALMAN_CONFIG['minimum_measurement_variance']
        rd = max(floor, dd_range * (ground_squared + cal.height_m ** 2)
                 + (self.angle_std * cross) ** 2)
        rv = max(floor, m.speed_std ** 2)
        if history is None:
            vv = rv if m.usable_doppler else KALMAN_CONFIG['initial_speed_std_without_doppler_mps'] ** 2
            return m.distance, m.speed, (rd, 0., vv)

        distance, speed = self._predict(history.track, dt)
        dd, dv, vv = self._predict_covariance(history.covariance, dt)
        # Sequential scalar updates equal a joint update for diagonal R.
        residual = m.distance - distance
        innovation_variance = dd + rd
        distance += dd / innovation_variance * residual
        speed += dv / innovation_variance * residual
        vv -= dv * dv / innovation_variance
        dd *= rd / innovation_variance
        dv *= rd / innovation_variance
        if m.usable_doppler:
            residual = m.speed - speed
            innovation_variance = vv + rv
            distance += dv / innovation_variance * residual
            speed += vv / innovation_variance * residual
            dd -= dv * dv / innovation_variance
            dv *= rv / innovation_variance
            vv *= rv / innovation_variance
        return distance, max(0., speed), (dd, dv, vv)

    def _update(self, approach, m, history, t, dt, track_id):
        cal = self.calibrations[approach]
        distance, speed, covariance = self._longitudinal(approach, m, history, t, dt)
        if history is None:
            lateral = m.lateral
            acceleration = continuous = accumulated = 0.
            stopped_sample = m.usable_doppler and speed < .25
        else:
            old = history.track
            elapsed = t - history.last_seen
            lateral = .65 * m.lateral + .35 * old.lateral_m
            acceleration = .75 * (speed-history.last_speed) / elapsed + .25 * old.acceleration_mps2
            acceleration = min(5., max(-9., acceleration))
            stopped_sample = (speed < .25 and abs(m.distance-history.last_distance)
                              <= max(.75, 3 * self.range_std) * elapsed)
            if stopped_sample and history.stopped_sample and elapsed == 1:
                # Timestamp differences count intervals, never the unseen time
                # before the first return or the unobserved interval across a gap.
                continuous = old.continuous_wait_s + elapsed
                accumulated = old.accumulated_wait_s + elapsed
                speed = acceleration = 0.
            else:
                continuous, accumulated = 0., old.accumulated_wait_s
        track = Track(track_id, approach, min(150., max(0., distance)), lateral, speed,
                      acceleration, continuous, accumulated,
                      self._lane_weights(lateral, cal.lane_centers, m.lateral_std), True)
        return _History(track, t, m.distance, speed, stopped_sample, covariance)

    def observe(self, detections, t):
        if not isfinite(t) or (self.last_time is not None and t <= self.last_time):
            raise ValueError("Radar packet timestamps must strictly increase")
        dt = 1 if self.last_time is None else t - self.last_time
        self.last_time = t
        packets = {approach: [] for approach in self.calibrations}
        self.detection_track_ids = [None] * len(detections)
        for index, detection in enumerate(detections):
            m = self._project(detection, index)
            if m is not None:
                packets[detection.approach].append(m)
        previous = {approach: [] for approach in packets}
        for tid, h in self.history.items():
            if t - h.last_seen <= self.max_missed + 1:
                previous[h.track.approach].append((tid, h))
        updated = {}
        for approach, measurements in packets.items():
            # Canonical sorting makes the associations and new IDs independent
            # of the simulator's enumeration or the order of the radar packet.
            measurements.sort(key=lambda m: (m.distance, m.lateral, m.speed))
            positions = [m.distance for m in measurements]
            edges = []
            for tid, h in previous[approach]:
                old = h.track
                pd, pv = self._predict(old, dt)
                gap = t - h.last_seen
                longitudinal_gate = max(4., 3. * self.range_std) + 2. * gap
                lo = bisect_left(positions, pd-longitudinal_gate)
                hi = bisect_right(positions, pd+longitudinal_gate)
                for j in range(lo, hi):
                    m = measurements[j]
                    lateral_scale = max(.65, m.lateral_std)
                    dy, dv = m.lateral-old.lateral_m, m.speed-pv
                    if abs(dy) > 3.2 + 2*lateral_scale or (m.usable_doppler and abs(dv) > 7*gap):
                        continue
                    cost = ((m.distance-pd)/(1.1*gap+self.range_std))**2 + (dy/lateral_scale)**2
                    if m.usable_doppler:
                        cost += (dv/(2.2*gap+m.speed_std))**2
                    edges.append((cost, tid, j))
            matched = {}
            used = set()
            for _, tid, j in sorted(edges):
                if tid not in used and j not in matched:
                    matched[j] = tid
                    used.add(tid)
            for j, m in enumerate(measurements):
                tid = matched.get(j)
                if tid is None:
                    tid = self.next_id
                    self.next_id += 1
                updated[tid] = self._update(approach, m, self.history.get(tid), t, dt, tid)
                self.detection_track_ids[m.index] = tid
            for tid, h in previous[approach]:
                if tid in used or t-h.last_seen > self.max_missed:
                    continue
                old = h.track
                pd, pv = self._predict(old, dt)
                if 0 <= pd <= 150:
                    coast = Track(tid, approach, pd, old.lateral_m, pv, old.acceleration_mps2,
                                  0., old.accumulated_wait_s, old.lane_weights, False)
                    updated[tid] = _History(coast, h.last_seen, h.last_distance, h.last_speed, False,
                                            self._predict_covariance(h.covariance, dt))
        self.history = updated
        return [h.track for h in updated.values()]


def encode_state(tracks, signal, t, obs_range):
    """Use the relative-phase layout with soft lane assignments."""
    from . import improved

    state = improved.encode_state((), signal, t)
    first = signal.p
    bins = state[:80].reshape(4, 10, 2)
    rows = state[80:-9].reshape(4, 10)
    for track in tracks:
        if track.distance_m > obs_range:
            continue
        b = min(9, int(track.distance_m / 15))
        base = 0 if track.approach in ('E', 'W') else 2
        speed, accel = track.speed_mps, track.acceleration_mps2
        eta = improved.estimate_eta(track.distance_m, speed, accel) if speed >= .1 else float('inf')
        straight = track.lane_weights[0] + track.lane_weights[1]
        for phase, w in ((base, straight), (base + 1, track.lane_weights[2])):
            if w == 0:
                continue
            p = (phase - first) % 4
            bins[p, b, 0] += w
            bins[p, b, 1] += w * speed
            row = rows[p]
            row[0] += w
            row[1] += w * (speed < .1)
            row[2] += w * track.accumulated_wait_s
            row[3] += w * (1. - min(speed / 13.89, 1.))
            row[4] += w * (eta <= 5)
            row[5] += w * (eta <= 10)
            row[6] += w * (eta <= 20)
            row[7] = max(row[7], w * track.continuous_wait_s)
            row[8] += w * (speed >= .1 and accel < -.5)
            row[9] += w * accel
    # Preserve phase normalization, including attenuation in bins with less
    # than one expected vehicle after ambiguous targets have been split.
    bins[:, :, 1] /= np.maximum(bins[:, :, 0], 1.) * 13.89
    bins[:, :, 0] /= 4.
    rows[:, 9] /= np.maximum(rows[:, 0], 1.)
    rows /= improved.FEATURE_SCALES
    return state
