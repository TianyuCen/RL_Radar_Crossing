"""The common four-approach intersection and its reproducible traffic demand."""
import subprocess
import xml.etree.ElementTree as ET

import numpy as np

from .runtime import BIN, api, sumo_binary


HORIZON = 4500
APPROACH = ['E', 'W', 'N', 'S']
LANES = [f'{d}i_{l}' for d in APPROACH for l in range(3)]
STAGES = [600, 1000, 1500, 1000, 600]
TURNS = [[0.15, 0.70, 0.15], [0.20, 0.65, 0.15], [0.25, 0.60, 0.15], [0.20, 0.65, 0.15], [0.15, 0.70, 0.15]]
SHARE = [0.30, 0.30, 0.20, 0.20]
GMIN, GMAX, YELLOW, ALLRED, DECISION = 10, 45, 3, 1, 5


class SafeSignal:
    def __init__(self, states):
        self.states = states
        self.p = 0
        self.mode = 'green'
        self.start = 0
        self.remaining = 0
        self.switches = 0
        api.trafficlight.setRedYellowGreenState('J', states[0])

    def tick(self, t, request=False):
        if self.mode == 'green':
            if (request and t - self.start >= GMIN) or t - self.start >= GMAX:
                api.trafficlight.setRedYellowGreenState('J', self.states[self.p].replace('G', 'y'))
                self.mode = 'yellow'
                self.remaining = YELLOW
                self.switches += 1
        else:
            self.remaining -= 1
            if self.remaining == 0:
                if self.mode == 'yellow':
                    api.trafficlight.setRedYellowGreenState('J', 'r' * len(self.states[0]))
                    self.mode = 'allred'
                    self.remaining = ALLRED
                else:
                    self.p = (self.p + 1) % 4
                    api.trafficlight.setRedYellowGreenState('J', self.states[self.p])
                    self.mode = 'green'
                    self.start = t

    def elapsed(self, t):
        return t - self.start if self.mode == 'green' else 0


def build_network(data_dir):
    data_dir.mkdir(parents=True, exist_ok=True)
    nodes = ET.Element('nodes')
    ET.SubElement(nodes, 'node', id='J', x='0', y='0', type='traffic_light')
    coordinates = {'E': (320, 0), 'W': (-320, 0), 'N': (0, 320), 'S': (0, -320)}
    edges = ET.Element('edges')
    for direction, (x, y) in coordinates.items():
        ET.SubElement(nodes, 'node', id=direction, x=str(x), y=str(y), type='priority')
        for suffix, origin, destination in [('i', direction, 'J'), ('o', 'J', direction)]:
            ET.SubElement(edges, 'edge', id=direction + suffix, **{
                'from': origin, 'to': destination, 'numLanes': '3', 'speed': '13.89', 'priority': '2',
            })

    # Lane indices 0, 1, 2 carry right turns, through traffic, and left turns.
    dest = {'E': ['N', 'W', 'S'], 'W': ['S', 'E', 'N'],
            'N': ['W', 'S', 'E'], 'S': ['E', 'N', 'W']}
    connections = ET.Element('connections')
    for direction in APPROACH:
        for lane in range(3):
            ET.SubElement(connections, 'connection', **{
                'from': direction + 'i', 'to': dest[direction][lane] + 'o',
                'fromLane': str(lane), 'toLane': str(lane),
            })
    for name, tree in [('nodes.nod.xml', nodes), ('edges.edg.xml', edges),
                       ('connections.con.xml', connections)]:
        ET.ElementTree(tree).write(data_dir / name, encoding='utf8', xml_declaration=True)

    network = data_dir / 'intersection.net.xml'
    command = [sumo_binary('netconvert', BIN), '-n', str(data_dir / 'nodes.nod.xml'),
               '-e', str(data_dir / 'edges.edg.xml'), '-x', str(data_dir / 'connections.con.xml'),
               '-o', str(network), '--no-turnarounds', 'true', '--tls.default-type', 'static']
    proc = subprocess.run(command, capture_output=True, text=True,
                          creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if proc.returncode:
        raise RuntimeError(proc.stderr)

    links = {int(c.get('linkIndex')): (c.get('from')[0], int(c.get('fromLane')))
             for c in ET.parse(network).getroot().findall('connection') if c.get('tl') == 'J'}
    states = []
    for phase in range(4):
        lights = []
        for i in range(len(links)):
            direction, lane = links[i]
            axis = 0 if direction in ('E', 'W') else 1
            green = axis == phase // 2 and (lane == 2) == (phase % 2 == 1)
            lights.append('G' if green else 'r')
        states.append(''.join(lights))
    return states, dest


def demand(data_dir, seed, dest, amp):
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    departures, minutes = [], []
    for minute in range(75):
        stage = minute // 15
        flow = STAGES[stage] * (1 + rng.uniform(-amp, amp))
        turn = np.array(TURNS[stage]) * (1 + rng.uniform(-.08, .08, 3))
        turn /= turn.sum()
        count = rng.poisson(flow / 60)
        minutes.append(dict(minute=minute, stage=stage + 1, base_veh_h=STAGES[stage],
                            rate_veh_h=flow, generated=count, left=turn[0], through=turn[1], right=turn[2]))
        for t in minute * 60 + rng.uniform(0, 60, count):
            direction = APPROACH[int(rng.choice(4, p=SHARE))]
            lane = (2, 1, 0)[int(rng.choice(3, p=turn))]
            departures.append((float(t), direction, lane, dest[direction][lane]))

    departures.sort()
    routes = ET.Element('routes')
    ET.SubElement(routes, 'vType', id='car', length='5', minGap='2.5', accel='2.6',
                  decel='4.5', sigma='0.5', tau='1.0', maxSpeed='13.89', speedFactor='1.0', speedDev='0.0')
    for i, (t, direction, lane, out) in enumerate(departures):
        vehicle = ET.SubElement(routes, 'vehicle', id=f'v{i}', type='car',
                                depart=f'{t:.3f}', departLane=str(lane), departSpeed='max')
        ET.SubElement(vehicle, 'route', edges=f'{direction}i {out}o')
    route = data_dir / f'demand_{seed}.rou.xml'
    ET.ElementTree(routes).write(route, encoding='utf8', xml_declaration=True)
    planned = {f'v{i}': t for i, (t, *_) in enumerate(departures)}
    return route, planned, minutes
