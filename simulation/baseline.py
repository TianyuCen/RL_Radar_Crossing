"""297-input lane-level Double DQN and its five-second decision loop."""
from collections import deque

import numpy as np

from .metrics import read_trips, summarize_traffic
from .runtime import BIN, api, tc, simulation_command
from .scenario import DECISION, GMAX, HORIZON, LANES, SafeSignal, demand


STATE_DIM = 297


class DQN:
    def __init__(self, dim, seed=42):
        self.rng = np.random.default_rng(seed)
        self.dim = dim
        self.w1 = self.rng.normal(0, np.sqrt(2 / dim), (dim, 64)).astype('float32')
        self.b1 = np.zeros(64, dtype='float32')
        self.w2 = self.rng.normal(0, np.sqrt(2 / 64), (64, 2)).astype('float32')
        self.b2 = np.zeros(2, dtype='float32')
        self.target = [x.copy() for x in self.params]
        self.memory = deque(maxlen=30000)
        self.steps = 0
        self.m = [np.zeros_like(x) for x in self.params]
        self.v = [np.zeros_like(x) for x in self.params]

    @property
    def params(self):
        return [self.w1, self.b1, self.w2, self.b2]

    def q(self, x, target=False):
        w1, b1, w2, b2 = self.target if target else self.params
        return np.maximum(x @ w1 + b1, 0) @ w2 + b2

    def action(self, s, epsilon):
        if self.rng.random() < epsilon:
            return int(self.rng.integers(2))
        return int(np.argmax(self.q(s)))

    def remember(self, s, a, r, s2, done):
        self.memory.append((s.copy(), a, r, s2.copy(), done))

    def learn(self):
        if len(self.memory) < 256:
            return None
        ids = self.rng.integers(len(self.memory), size=64)
        batch = [self.memory[i] for i in ids]
        x = np.array([b[0] for b in batch])
        a = np.array([b[1] for b in batch])
        r = np.array([b[2] for b in batch])
        y = np.array([b[3] for b in batch])
        done = np.array([b[4] for b in batch])
        z = x @ self.w1 + self.b1
        h = np.maximum(z, 0)
        q = h @ self.w2 + self.b2
        # Double DQN target; Huber loss and Adam updates.
        best = np.argmax(self.q(y), axis=1)
        target = r + 0.99 * (1 - done) * self.q(y, True)[np.arange(64), best]
        err = q[np.arange(64), a] - target
        loss = np.where(abs(err) < 1, 0.5 * err**2, abs(err) - 0.5).mean()
        dq = np.zeros_like(q)
        dq[np.arange(64), a] = np.clip(err, -1, 1) / 64
        dw2 = h.T @ dq
        db2 = dq.sum(0)
        dz = (dq @ self.w2.T) * (z > 0)
        dw1 = x.T @ dz
        db1 = dz.sum(0)
        self.steps += 1
        grads = [dw1, db1, dw2, db2]
        norm = np.sqrt(sum(float((g * g).sum()) for g in grads))
        scale = min(1, 5 / (norm + 1e-8))
        for i, (p, g) in enumerate(zip(self.params, grads)):
            g = g * scale
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            p -= (
                0.0005
                * (self.m[i] / (1 - 0.9**self.steps))
                / (np.sqrt(self.v[i] / (1 - 0.999**self.steps)) + 1e-8)
            )
        if self.steps % 200 == 0:
            self.target = [p.copy() for p in self.params]
        return float(loss)

    def save(self, path):
        np.savez(path, **{f'p{i}': p for i, p in enumerate(self.params)})

    def load(self, path):
        with np.load(path, allow_pickle=False) as dat:
            loaded = []
            for i, p in enumerate(self.params):
                key = f'p{i}'
                if key not in dat or dat[key].shape != p.shape or not np.isfinite(dat[key]).all():
                    raise ValueError(f'Invalid model parameter {key} in {path}; expected shape {p.shape}')
                loaded.append(dat[key].copy())
        for p, value in zip(self.params, loaded):
            p[:] = value
        self.target = [p.copy() for p in self.params]


def obs(vehicles, lane_length, signal, t):
    mat = np.zeros((12, 10, 2), dtype='float32')
    stats = np.zeros((12, 4), dtype='float32')
    speeds = np.zeros((12, 10), dtype='float32')
    radar = []
    mapping = {l: i for i, l in enumerate(LANES)}
    for vid, v in vehicles.items():
        lane = v.get(tc.VAR_LANE_ID, '')
        if lane not in mapping:
            continue
        distance = lane_length[lane] - v[tc.VAR_LANEPOSITION]
        if not 0 <= distance <= 150:
            continue
        speed = v[tc.VAR_SPEED]
        i = mapping[lane]
        b = min(9, int(distance / 15))
        mat[i, b, 0] += 1
        speeds[i, b] += speed
        stats[i, 0] += 1
        stats[i, 1] += speed < 0.1
        stats[i, 2] += v[tc.VAR_ACCUMULATED_WAITING_TIME]
        stats[i, 3] += speed
        radar.append(
            (
                vid,
                lane,
                distance,
                speed,
                v[tc.VAR_ACCELERATION],
                v[tc.VAR_WAITING_TIME],
                v[tc.VAR_ACCUMULATED_WAITING_TIME],
            )
        )
    mat[:, :, 1] = np.divide(speeds, mat[:, :, 0], out=np.zeros_like(speeds), where=mat[:, :, 0] > 0) / 13.89
    mat[:, :, 0] /= 2
    stats[:, 3] = (
        np.divide(stats[:, 3], stats[:, 0], out=np.zeros(12, dtype='float32'), where=stats[:, 0] > 0) / 13.89
    )
    stats[:, 0] /= 20
    stats[:, 1] /= 20
    stats[:, 2] /= 600
    phase = np.zeros(4, dtype='float32')
    phase[signal.p] = 1
    transition = np.zeros(3, dtype='float32')
    transition[['green', 'yellow', 'allred'].index(signal.mode)] = 1
    extra = np.r_[transition, signal.remaining / 4].astype('float32')
    state = np.r_[mat.ravel(), stats.ravel(), phase, signal.elapsed(t) / GMAX, extra].astype('float32')
    return state, radar, stats


def run(directory, seed, states, dest, agent, epsilon=0., training=False, record=False, amp=.15):
    route, planned, _ = demand(directory, seed, dest, amp)
    tripfile = directory / 'tripinfo.xml'
    method = 'baseline'
    cmd = simulation_command(BIN, directory, route, seed, tripfile)
    api.start(cmd)
    try:
        length = {l: api.lane.getLength(l) for l in LANES}
        signal = SafeSignal(states)
        variables = [
            tc.VAR_LANE_ID,
            tc.VAR_LANEPOSITION,
            tc.VAR_SPEED,
            tc.VAR_ACCELERATION,
            tc.VAR_WAITING_TIME,
            tc.VAR_ACCUMULATED_WAITING_TIME,
        ]
        prevspeed = {}
        stops = {}
        series = []
        losses = []
        total_reward = 0.0
        pending = None
        blockreward = 0.0
        collision = 0
        teleports = 0
        arrived4500 = 0
        lastvehicles = {}
        t = 0
        previous_lane = {}
        crossed = set()
        crossed4500 = 0
        while t < HORIZON or api.simulation.getMinExpectedNumber() > 0:
            if t >= HORIZON + 900:
                break
            state, radar, stats = obs(lastvehicles, length, signal, t)
            request = False
            if t % DECISION == 0 and t < HORIZON:
                if pending is not None and training:
                    agent.remember(pending[0], pending[1], blockreward, state, False)
                if pending is not None:
                    total_reward += blockreward
                blockreward = 0
                action = agent.action(state, epsilon)
                pending = (state, action)
                request = bool(action)
                if training and t % 10 == 0:
                    loss = agent.learn()
                    if loss is not None:
                        losses.append(loss)
            elif t >= HORIZON and t % DECISION == 0:
                # Continue clearing the intersection without adding replay transitions.
                request = bool(agent.action(state, 0))
            signal.tick(t, request)
            api.simulationStep()
            t += 1
            for vid in api.simulation.getDepartedIDList():
                api.vehicle.subscribe(vid, variables)
            vehicles = api.vehicle.getAllSubscriptionResults()
            lastvehicles = vehicles
            newstops = 0
            for vid, v in vehicles.items():
                vnow = v[tc.VAR_SPEED]
                lane = v[tc.VAR_LANE_ID]
                if previous_lane.get(vid) in LANES and lane not in LANES and vid not in crossed:
                    crossed.add(vid)
                    if t <= HORIZON:
                        crossed4500 += 1
                previous_lane[vid] = lane
                if vnow < 0.1 and prevspeed.get(vid, 13.89) >= 0.1:
                    stops[vid] = stops.get(vid, 0) + 1
                    newstops += 1
                prevspeed[vid] = vnow
            collision += api.simulation.getCollidingVehiclesNumber()
            teleports += api.simulation.getStartingTeleportNumber()
            if t <= HORIZON:
                arrived4500 += api.simulation.getArrivedNumber()
            _, radar, stats = obs(vehicles, length, signal, t)
            queue = sum(x[3] < 0.1 for x in radar)
            wait = sum(x[6] for x in radar)
            reward = -(0.5 * wait / 600 + 0.4 * queue / 20 + 0.1 * newstops / 5)
            if t <= HORIZON:
                blockreward += reward
            if record:
                stopped = [
                    (v[tc.VAR_LANE_ID], length[v[tc.VAR_LANE_ID]] - v[tc.VAR_LANEPOSITION])
                    for v in vehicles.values()
                    if v[tc.VAR_LANE_ID] in LANES and v[tc.VAR_SPEED] < 0.1
                ]
                spatial = [max([d for l, d in stopped if l == lane], default=0) for lane in LANES]
                series.append(
                    dict(
                        time=t,
                        stage=min(5, (t - 1) // 900 + 1),
                        queue_veh=queue,
                        true_queue_veh=len(stopped),
                        outside_detector_queue_veh=sum(d > 150 for _, d in stopped),
                        mean_lane_queue_m=float(np.mean(spatial)),
                        max_lane_queue_m=max(spatial),
                        cumulative_wait_s=wait,
                        new_stops=newstops,
                        reward=reward,
                        phase=signal.p + 1,
                        mode=signal.mode,
                        active_vehicles=len(vehicles),
                        arrivals=api.simulation.getArrivedNumber(),
                    )
                )
        if pending is not None:
            total_reward += blockreward
            if training:
                agent.remember(pending[0], pending[1], blockreward, state, True)
        remaining = api.simulation.getMinExpectedNumber()
    finally:
        api.close()
    trips = read_trips(tripfile, planned, stops)
    score, stages = summarize_traffic(trips, series, HORIZON, method, seed)
    score.update(
        method=method,
        seed=seed,
        generated=len(planned),
        completed=score['vehicles'],
        throughput_75min=arrived4500,
        crossing_75min=crossed4500,
        remaining=remaining,
        simulation_end_s=t,
        collision_vehicle_events=collision,
        teleport_events=teleports,
        reward=total_reward,
        mean_huber_loss=float(np.mean(losses)) if losses else None,
        switches=signal.switches,
    )
    return score, stages
