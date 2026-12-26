"""Anonymous roadside detections sampled from SUMO positions and velocities.

All public detection angles are radians, with positive azimuth pointing from
the outermost lane toward the median. Positive Doppler is receding. Heights
are effective vertical differences from the representative vehicle reflector.
"""
from dataclasses import dataclass
from math import atan2, ceil, cos, degrees, hypot, radians, sin, sqrt
from typing import NamedTuple
from xml.etree import ElementTree

import numpy as np


class Detection(NamedTuple):
    approach: str
    range_m: float
    azimuth_rad: float
    radial_speed_mps: float


@dataclass(frozen=True)
class SensorProfile:
    range_std_m: float
    angle_std_deg: float
    radial_speed_std_mps: float
    miss_probability: float
    false_alarms_per_frame: float
    shadow_start_probability: float
    shadow_min_frames: int
    shadow_max_frames: int
    reflector_half_width_m: float = 0.9
    shadow_bin_deg: float = 1.


# Scenario assumptions, including the finite partial-occlusion bursts.
PROFILES = {
    'clean': SensorProfile(0., 0., 0., 0., 0., 0., 0, 0),
    'normal': SensorProfile(.30, .5, .15, .05, .05, .12, 2, 3),
    'stress': SensorProfile(.60, 1., .30, .15, .15, .24, 2, 5),
}


@dataclass(frozen=True)
class RadarCalibration:
    approach: str
    stop_x: float              # XY of outer lane centre at the stop line
    stop_y: float
    upstream_x: float          # unit vector toward incoming traffic
    upstream_y: float
    inward_x: float            # unit vector toward median
    inward_y: float
    lane_centers: tuple
    sensor_distance_m: float = -8.
    sensor_lateral_m: float = -2.5
    height_m: float = 4.
    max_range_m: float = 160.
    half_fov_deg: float = 55.

    def project(self, detection):
        """Map a measured return to upstream distance, lateral offset, forward speed.

        The speed estimate assumes velocity parallel to the mapped lane.
        """
        r = detection.range_m
        ground = sqrt(max(0., r*r - self.height_m**2))
        axial = ground * cos(detection.azimuth_rad)
        lateral = ground * sin(detection.azimuth_rad)
        forward = -detection.radial_speed_mps * r / max(axial, 1e-6)
        return self.sensor_distance_m + axial, self.sensor_lateral_m + lateral, forward


def load_calibrations(net_xml):
    """Build the four fixed radar poses from surveyed straight lane centrelines."""
    network = ElementTree.parse(net_xml)
    lanes = {lane.get('id'): lane for lane in network.iter('lane')}
    result = {}
    for approach in 'EWNS':
        shapes = [
            [tuple(float(v) for v in point.split(',')[:2])
             for point in lanes[f'{approach}i_{index}'].attrib['shape'].split()]
            for index in range(3)
        ]
        x, y = shapes[0][-1]
        upstream_x = shapes[0][-2][0] - x
        upstream_y = shapes[0][-2][1] - y
        length = hypot(upstream_x, upstream_y)
        upstream_x, upstream_y = upstream_x / length, upstream_y / length
        inward_x, inward_y = -upstream_y, upstream_x
        if (shapes[2][-1][0] - x)*inward_x + (shapes[2][-1][1] - y)*inward_y < 0.:
            inward_x, inward_y = -inward_x, -inward_y
        centers = tuple((shape[-1][0]-x)*inward_x + (shape[-1][1]-y)*inward_y for shape in shapes)
        result[approach] = RadarCalibration(approach, x, y, upstream_x, upstream_y,
                                             inward_x, inward_y, centers)
    return result


class AnonymousRadar:
    """A per-episode generator with a private random stream.

    observe receives (simulation ID, SUMO x, SUMO y, SUMO heading in degrees,
    speed) for physical targets. Only the sensor and optional diagnostic sink
    see these IDs. The online consumer receives a shuffled Detection list.
    """

    def __init__(self, calibrations, profile='normal', seed=0):
        self.calibrations = calibrations
        self.profile = PROFILES[profile] if isinstance(profile, str) else profile
        self.rng = np.random.default_rng(seed)
        self._shadow_end = {}
        self._time = None
        self._poses = []
        for c in calibrations.values():
            x = c.stop_x + c.sensor_distance_m*c.upstream_x + c.sensor_lateral_m*c.inward_x
            y = c.stop_y + c.sensor_distance_m*c.upstream_y + c.sensor_lateral_m*c.inward_y
            # Ground-plane range rejection precedes azimuth and Doppler.
            self._poses.append((c, x, y, radians(c.half_fov_deg), c.max_range_m**2 - c.height_m**2))

    def observe(self, targets, t, labels=None):
        """Generate a frame. Optional empty labels list receives aligned offline IDs."""
        if self._time is not None and t != self._time + 1:
            self._shadow_end.clear()
        self._time = t
        targets = list(targets)
        profile = self.profile
        clean = profile == PROFILES['clean']
        emitted = []
        next_shadow = {}
        for c, x0, y0, half_fov, max_ground_sq in self._poses:
            candidates = []
            for vid, x, y, heading, speed in targets:
                dx, dy = x - x0, y - y0
                ground_sq = dx*dx + dy*dy
                if ground_sq > max_ground_sq:
                    continue
                axial = dx*c.upstream_x + dy*c.upstream_y
                if axial <= 0.:
                    continue
                lateral = dx*c.inward_x + dy*c.inward_y
                angle = atan2(lateral, axial)
                if abs(angle) > half_fov:
                    continue
                distance = sqrt(ground_sq + c.height_m**2)
                # SUMO headings are clockwise from north in world XY.
                heading_rad = radians(heading)
                radial = speed * (dx*sin(heading_rad) + dy*cos(heading_rad)) / distance
                if clean:
                    emitted.append((Detection(c.approach, distance, angle, radial), vid))
                    continue
                candidates.append((distance, angle, radial, vid))

            if clean:
                continue
            # Nearest reflector in each angular cell can shadow farther ones.
            # Geometry enables partial, finite bursts. Give a still-shadowed
            # target a reacquisition opportunity after each burst.
            candidates.sort(key=lambda row: row[0])
            occupied = 0
            draws = self.rng.random((len(candidates), 3)).tolist()
            errors = self.rng.standard_normal((len(candidates), 3)).tolist()
            for (distance, angle, radial, vid), (miss, start, duration), error in zip(candidates, draws, errors):
                angular_cell = int((degrees(angle) + c.half_fov_deg) / profile.shadow_bin_deg)
                in_shadow = bool(occupied & (1 << angular_cell))
                half_span = ceil(degrees(atan2(profile.reflector_half_width_m,
                                                sqrt(distance**2 - c.height_m**2))) / profile.shadow_bin_deg)
                lower = max(0, angular_cell - half_span)
                upper = angular_cell + half_span
                occupied |= ((1 << (upper-lower+1)) - 1) << lower
                key = c.approach, vid
                end = self._shadow_end.get(key)
                if in_shadow and end is None and start < profile.shadow_start_probability:
                    frames = profile.shadow_min_frames + int(duration * (profile.shadow_max_frames -
                                                                          profile.shadow_min_frames + 1))
                    end = t + frames - 1
                if in_shadow and end is not None and end >= t:
                    next_shadow[key] = end
                    continue
                if miss < profile.miss_probability:
                    continue
                detection = Detection(c.approach, max(c.height_m, distance + profile.range_std_m*error[0]),
                                      angle + radians(profile.angle_std_deg)*error[1],
                                      radial + profile.radial_speed_std_mps*error[2])
                emitted.append((detection, vid))

            # Uncorrelated clutter is uniform in the sensor's range/angle box.
            for _ in range(self.rng.poisson(profile.false_alarms_per_frame)):
                r = self.rng.uniform(c.height_m + .1, c.max_range_m)
                angle = self.rng.uniform(-half_fov, half_fov)
                radial = self.rng.uniform(-16., 16.)
                emitted.append((Detection(c.approach, r, angle, radial), None))

        self._shadow_end = next_shadow
        self.rng.shuffle(emitted)
        if labels is not None:
            labels.extend(vid for _, vid in emitted)
        return [detection for detection, _ in emitted]
