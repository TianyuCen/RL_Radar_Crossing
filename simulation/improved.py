"""Relative-phase Double DQN with ETA features and semi-Markov transitions."""
import math

import numpy as np

from . import baseline
from .metrics import read_trips, summarize_traffic
from .runtime import BIN, api, tc, simulation_command
from .scenario import DECISION, GMAX, GMIN, HORIZON, LANES, SafeSignal, demand


STATE_DIM = 80 + 4 * 10 + 9
MASK_EPS = 1e-6
GAMMA = .99
STOP_WEIGHT = .2
LANE_PHASE = {lane: (0 if lane[0] in ('E', 'W') else 2) + int(lane[-1] == '2') for lane in LANES}
FEATURE_SCALES = np.array([20, 20, 600, 20, 10, 10, 10, 60, 10, 4.5], dtype=np.float32)


def is_free_decision(signal, t):
    # The acceptance protocol forces hold at exactly GMIN on the decision clock.
    return signal.mode == 'green' and GMIN < signal.elapsed(t) < GMAX


def action_mask_from_state(s):
    """Last axis is [hold, switch], for both a single state and a batch."""
    s = np.asarray(s)
    green = s[..., -4] > .5
    elapsed = s[..., -5]
    return np.stack((~(green & (elapsed >= 1 - MASK_EPS)),
                     green & (elapsed > GMIN / GMAX + MASK_EPS)), axis=-1)


class DQN(baseline.DQN):
    def save(self, path):
        weights = {f'p{i}': p for i, p in enumerate(self.params)}
        np.savez(path, phase_order='relative', **weights)

    def load(self, path):
        with np.load(path, allow_pickle=False) as data:
            if 'phase_order' not in data or data['phase_order'].item() != 'relative':
                raise ValueError(f'Expected a relative-phase model in {path}')
        super().load(path)

    def action(self, s, epsilon):
        hold, switch = action_mask_from_state(s)
        if not hold:
            return 1
        if not switch:
            return 0
        if self.rng.random() < epsilon:
            return int(self.rng.integers(2))
        return int(np.argmax(self.q(s)))

    def remember(self, s, a, r, s2, done, k):
        self.memory.append((s.copy(), a, r, s2.copy(), done, k))

    def targets(self, next_states, rewards, done, k):
        mask = action_mask_from_state(next_states)
        actions = np.argmax(np.where(mask, self.q(next_states), -np.inf), axis=1)
        next_values = self.q(next_states, target=True)[np.arange(len(actions)), actions]
        return rewards + np.where(done, 0., np.power(GAMMA, k) * next_values)

    def learn(self):
        if len(self.memory) < 256:
            return None
        ids = self.rng.integers(len(self.memory), size=64)
        x, actions, rewards, y, done, k = map(np.asarray, zip(*(self.memory[i] for i in ids)))
        hidden = np.maximum(x @ self.w1 + self.b1, 0)
        q = hidden @ self.w2 + self.b2
        err = q[np.arange(len(x)), actions] - self.targets(y, rewards, done, k)
        loss = np.where(abs(err) < 1, .5 * err**2, abs(err) - .5).mean()
        dq = np.zeros_like(q)
        dq[np.arange(len(x)), actions] = np.clip(err, -1, 1) / len(x)
        dz = (dq @ self.w2.T) * (hidden > 0)
        grads = (x.T @ dz, dz.sum(0), hidden.T @ dq, dq.sum(0))
        norm = math.sqrt(sum(float((g*g).sum()) for g in grads))
        scale = min(1., 5 / (norm + 1e-8))
        self.steps += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            g = g * scale
            self.m[i] = .9 * self.m[i] + .1 * g
            self.v[i] = .999 * self.v[i] + .001 * g*g
            p -= .0005 * (self.m[i] / (1 - .9**self.steps)) / (
                np.sqrt(self.v[i] / (1 - .999**self.steps)) + 1e-8)
        if self.steps % 200 == 0:
            self.target = [p.copy() for p in self.params]
        return float(loss)


class MacroReturn:
    """Reward for one decision, discounted once per five simulation seconds."""
    def __init__(self):
        self.subblock = 0.
        self.reward = 0.
        self.k = 0

    def add_second(self, reward):
        self.subblock += reward

    def close_block(self):
        self.reward += GAMMA**self.k * self.subblock
        self.k += 1
        self.subblock = 0.


def estimate_eta(distance, speed, accel, v_max=13.89, max_horizon=20.):
    if distance <= 0:
        return 0.
    v = max(.1, float(speed))
    a = min(2.6, max(-3., float(accel)))
    if abs(a) < .1:
        eta = distance / max(v, 1.)
    elif a < 0:
        if distance >= -v*v / (2*a):
            return math.inf
        eta = 2*distance / (v + math.sqrt(v*v + 2*a*distance))
    else:
        time_to_limit = max(0., (v_max - v) / a)
        distance_to_limit = time_to_limit * (v + .5*a*time_to_limit)
        if distance <= distance_to_limit:
            eta = 2*distance / (v + math.sqrt(v*v + 2*a*distance))
        else:
            eta = time_to_limit + (distance - distance_to_limit) / v_max
    return eta if eta <= max_horizon else math.inf


def extract_radar(vehicles, lane_length):
    radar = []
    for vid, v in vehicles.items():
        lane = v.get(tc.VAR_LANE_ID, '')
        if lane not in LANE_PHASE:
            continue
        distance = lane_length[lane] - v[tc.VAR_LANEPOSITION]
        if 0 <= distance <= 150:
            radar.append((vid, lane, distance, v[tc.VAR_SPEED], v[tc.VAR_ACCELERATION],
                          v[tc.VAR_WAITING_TIME], v[tc.VAR_ACCUMULATED_WAITING_TIME]))
    return radar


def encode_state(radar, signal, t):
    first_phase = signal.p
    state = np.zeros(STATE_DIM, dtype=np.float32)
    matrix = state[:80].reshape(4, 10, 2)
    features = state[80:-9].reshape(4, 10)
    for _, lane, distance, speed, accel, cont_wait, acc_wait in radar:
        # Row 0 serves the current green and row 1 the next green in relative order.
        # The signal tail below always identifies the physical phase.
        p = (LANE_PHASE[lane] - first_phase) % 4
        b = min(9, int(distance / 15))
        matrix[p, b, 0] += 1
        matrix[p, b, 1] += speed
        row = features[p]
        row[0] += 1
        row[1] += speed < .1
        row[2] += acc_wait
        row[3] += 1 - min(speed / 13.89, 1.)
        if speed >= .1:
            eta = estimate_eta(distance, speed, accel)
            row[4] += eta <= 5
            row[5] += eta <= 10
            row[6] += eta <= 20
            row[8] += accel < -.5
        row[7] = max(row[7], cont_wait)
        row[9] += accel
    matrix[:, :, 1] /= np.maximum(matrix[:, :, 0], 1) * 13.89
    matrix[:, :, 0] /= 4
    features[:, 9] /= np.maximum(features[:, 0], 1)
    features /= FEATURE_SCALES
    extra = state[-9:]
    extra[signal.p] = 1
    extra[4] = signal.elapsed(t) / GMAX
    extra[5 + ('green', 'yellow', 'allred').index(signal.mode)] = 1
    extra[8] = signal.remaining / 4
    return state


def run(directory, seed, states, dest, agent, epsilon=0., training=False, record=False, amp=.15):
    method = 'improved'
    route, planned, _ = demand(directory, seed, dest, amp)
    tripfile = directory / 'tripinfo.xml'
    cmd = simulation_command(BIN, directory, route, seed, tripfile)
    variables = [tc.VAR_LANE_ID, tc.VAR_LANEPOSITION, tc.VAR_SPEED, tc.VAR_ACCELERATION,
                 tc.VAR_WAITING_TIME, tc.VAR_ACCUMULATED_WAITING_TIME]
    series, losses = [], []
    last_lane, last_speed, stops = {}, {}, {}
    crossed = set()
    t = collision = teleports = arrived4500 = crossed4500 = 0
    total_reward = 0.
    pending = None
    macro = MacroReturn()
    radar = []

    def finish_decision(state, done):
        agent.remember(*pending, macro.reward, state, done, macro.k)
        loss = agent.learn()
        if loss is not None:
            losses.append(loss)

    api.start(cmd)
    try:
        length = {lane: api.lane.getLength(lane) for lane in LANES}
        signal = SafeSignal(states)
        while t < HORIZON or api.simulation.getMinExpectedNumber() > 0:
            if t >= HORIZON + 900:
                break
            request = False
            if t % DECISION == 0:
                if is_free_decision(signal, t):
                    state = encode_state(radar, signal, t)
                    if pending is not None:
                        finish_decision(state, False)
                    action = agent.action(state, epsilon if t < HORIZON else 0.)
                    request = bool(action)
                    if training and t < HORIZON:
                        pending = (state, action)
                        macro = MacroReturn()
                else:
                    request = signal.mode == 'green' and signal.elapsed(t) >= GMAX
            signal.tick(t, request)
            api.simulationStep()
            t += 1
            for vid in api.simulation.getDepartedIDList():
                api.vehicle.subscribe(vid, variables)
            vehicles = api.vehicle.getAllSubscriptionResults()
            radar = extract_radar(vehicles, length)
            newly_stopped = set()
            for vid, v in vehicles.items():
                speed = v[tc.VAR_SPEED]
                lane = v[tc.VAR_LANE_ID]
                if last_lane.get(vid) in LANE_PHASE and lane not in LANE_PHASE and vid not in crossed:
                    crossed.add(vid)
                    if t <= HORIZON:
                        crossed4500 += 1
                last_lane[vid] = lane
                if speed < .1 and last_speed.get(vid, 13.89) >= .1:
                    stops[vid] = stops.get(vid, 0) + 1
                    newly_stopped.add(vid)
                last_speed[vid] = speed
            newstops = len(newly_stopped)
            reward = -(sum(1 - min(x[3] / 13.89, 1.) for x in radar)/20 + STOP_WEIGHT*newstops)
            arrivals = api.simulation.getArrivedNumber()
            collision += api.simulation.getCollidingVehiclesNumber()
            teleports += api.simulation.getStartingTeleportNumber()
            if t <= HORIZON:
                arrived4500 += arrivals
                total_reward += reward
                if pending is not None:
                    macro.add_second(reward)
                    if t % DECISION == 0:
                        macro.close_block()
                    if t == HORIZON:
                        finish_decision(encode_state(radar, signal, t), True)
                        pending = None
            if record:
                stopped = [(v[tc.VAR_LANE_ID], length[v[tc.VAR_LANE_ID]] - v[tc.VAR_LANEPOSITION])
                           for v in vehicles.values() if v[tc.VAR_LANE_ID] in LANE_PHASE and v[tc.VAR_SPEED] < .1]
                spatial = [max((d for l, d in stopped if l == lane), default=0) for lane in LANES]
                series.append(dict(time=t, stage=min(5, (t-1)//900+1), queue_veh=sum(x[3]<.1 for x in radar),
                                   true_queue_veh=len(stopped), outside_detector_queue_veh=sum(d>150 for _,d in stopped),
                                   mean_lane_queue_m=float(np.mean(spatial)), max_lane_queue_m=max(spatial),
                                   cumulative_wait_s=sum(x[6] for x in radar), new_stops=newstops, reward=reward,
                                   phase=signal.p+1, mode=signal.mode, active_vehicles=len(vehicles), arrivals=arrivals))
        remaining = api.simulation.getMinExpectedNumber()
    finally:
        api.close()

    trips = read_trips(tripfile, planned, stops)
    score, stages = summarize_traffic(trips, series, HORIZON, method, seed)
    score.update(method=method, seed=seed, generated=len(planned), completed=score['vehicles'],
                 throughput_75min=arrived4500, crossing_75min=crossed4500, remaining=remaining,
                 simulation_end_s=t, collision_vehicle_events=collision, teleport_events=teleports,
                 reward=total_reward, mean_huber_loss=float(np.mean(losses)) if losses else None, switches=signal.switches)
    return score, stages
