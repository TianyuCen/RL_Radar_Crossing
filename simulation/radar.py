"""Anonymous radar observations for the 150 m and 30 m Double DQN policies."""
import numpy as np

from . import improved, sensor
from .metrics import read_trips, summarize_traffic
from .runtime import BIN, api, tc, simulation_command
from .scenario import DECISION, GMAX, HORIZON, LANES, SafeSignal, demand
from .tracking import KalmanRadarTracker, encode_state


class TrafficScore:
    """Privileged simulator accounting. The only return to learning is the reward."""

    def __init__(self, lengths, planned):
        self.lengths = lengths
        self.planned = planned
        self.stops = {}
        self.last = {}
        self.crossed = set()
        self.series = []
        self.arrived = self.crossing = self.collisions = self.teleports = 0
        self.total_reward = 0.

    def update(self, vehicles, t, record):
        newstops = detector_queue = entire_queue = outside_queue = 0
        loss = 0.
        tails = dict.fromkeys(self.lengths, 0.) if record else None
        for vid, data in vehicles.items():
            lane, speed = data[tc.VAR_LANE_ID], data[tc.VAR_SPEED]
            previous_lane, previous_speed = self.last.get(vid, ('', 13.89))
            self.last[vid] = lane, speed
            if previous_lane in self.lengths and lane not in self.lengths and vid not in self.crossed:
                self.crossed.add(vid)
                self.crossing += int(t <= HORIZON)
            stopped = speed < .1
            if stopped and previous_speed >= .1:
                self.stops[vid] = self.stops.get(vid, 0) + 1
                newstops += 1
            if lane in self.lengths:
                distance = self.lengths[lane] - data[tc.VAR_LANEPOSITION]
                if 0 <= distance <= 150:
                    loss += 1 - min(speed / 13.89, 1.)
                    detector_queue += int(stopped)
                if stopped and record:
                    entire_queue += 1
                    outside_queue += int(distance > 150.)
                    tails[lane] = max(tails[lane], distance)
        reward = -(loss / 20 + improved.STOP_WEIGHT * newstops)
        self.collisions += api.simulation.getCollidingVehiclesNumber()
        self.teleports += api.simulation.getStartingTeleportNumber()
        if t <= HORIZON:
            self.arrived += api.simulation.getArrivedNumber()
            self.total_reward += reward
            if record:
                self.series.append(dict(time=t, queue_veh=detector_queue, true_queue_veh=entire_queue,
                                        outside_detector_queue_veh=outside_queue,
                                        mean_lane_queue_m=sum(tails.values()) / len(tails),
                                        max_lane_queue_m=max(tails.values())))
        return reward

    def finish(self, tripfile, method, seed, t, remaining, signal, losses):
        trips = read_trips(tripfile, self.planned, self.stops)
        score, stages = summarize_traffic(trips, self.series, HORIZON, method, seed)
        score.update(method=method, seed=seed, generated=len(self.planned), completed=score['vehicles'],
                     throughput_75min=self.arrived, crossing_75min=self.crossing, remaining=remaining,
                     simulation_end_s=t, collision_vehicle_events=self.collisions, teleport_events=self.teleports,
                     reward=self.total_reward, mean_huber_loss=float(np.mean(losses)) if losses else None,
                     switches=signal.switches)
        return score, stages


def run(directory, seed, states, dest, agent, epsilon=0., training=False, record=False,
        amp=.15, *, profile, obs_range):
    # Limit detections before association and tracks before state encoding.
    # Both policies retain the same 150 m physical sensor and reward region.
    method = f'radar_{obs_range}m'
    route, planned, _ = demand(directory, seed, dest, amp)
    tripfile = directory / 'tripinfo.xml'
    calibration = sensor.load_calibrations(directory / 'intersection.net.xml')
    source = sensor.AnonymousRadar(calibration, profile=profile, seed=seed)
    cfg = sensor.PROFILES[profile]
    tracker = KalmanRadarTracker(calibration, range_std_m=cfg.range_std_m,
                                 azimuth_std_deg=cfg.angle_std_deg,
                                 radial_speed_std_mps=cfg.radial_speed_std_mps, obs_range=obs_range)
    variables = (tc.VAR_POSITION, tc.VAR_ANGLE, tc.VAR_SPEED, tc.VAR_LANE_ID, tc.VAR_LANEPOSITION)
    tracks, losses = [], []
    pending, macro, t = None, improved.MacroReturn(), 0

    def observe_state():
        return encode_state(tracks, signal, t, obs_range=obs_range)

    def learn_transition(state, terminal):
        agent.remember(*pending, macro.reward, state, terminal, macro.k)
        loss = agent.learn()
        if loss is not None:
            losses.append(loss)

    api.start(simulation_command(BIN, directory, route, seed, tripfile))
    try:
        lengths = {lane: api.lane.getLength(lane) for lane in LANES}
        score = TrafficScore(lengths, planned)
        signal = SafeSignal(states)
        while t < HORIZON or api.simulation.getMinExpectedNumber() > 0:
            if t >= HORIZON + 900:
                break
            request = False
            if t % DECISION == 0:
                if improved.is_free_decision(signal, t):
                    state = observe_state()
                    if pending is not None:
                        learn_transition(state, False)
                    action = agent.action(state, epsilon if t < HORIZON else 0.)
                    request = bool(action)
                    if training and t < HORIZON:
                        pending, macro = (state, action), improved.MacroReturn()
                else:
                    request = signal.mode == 'green' and signal.elapsed(t) >= GMAX
            signal.tick(t, request)
            api.simulationStep()
            t += 1
            for vid in api.simulation.getDepartedIDList():
                api.vehicle.subscribe(vid, variables)
            vehicles = api.vehicle.getAllSubscriptionResults()
            targets = ((vid, *data[tc.VAR_POSITION], data[tc.VAR_ANGLE], data[tc.VAR_SPEED])
                       for vid, data in vehicles.items())
            detections = source.observe(targets, t)
            tracks = tracker.observe(detections, t)
            reward = score.update(vehicles, t, record)
            if pending is not None:
                macro.add_second(reward)
                if t % improved.DECISION == 0:
                    macro.close_block()
                if t == HORIZON:
                    learn_transition(observe_state(), True)
                    pending = None
        remaining = api.simulation.getMinExpectedNumber()
    finally:
        api.close()
    return score.finish(tripfile, method, seed, t, remaining, signal, losses)
