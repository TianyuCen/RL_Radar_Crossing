"""Use one SUMO backend and command-line configuration across all controllers."""
import os
from pathlib import Path

from shutil import which

import traci.constants as tc
try:
    import libsumo as api
    BACKEND = 'libsumo (TraCI compatible API)'
except ImportError:
    import traci as api
    BACKEND = 'TraCI TCP'
import sumo

SUMO_HOME = Path(sumo.__file__).parent
os.environ['SUMO_HOME'] = str(SUMO_HOME)
BIN = SUMO_HOME / 'bin'


def sumo_binary(name: str, bin_dir: Path) -> str:
    filename = name + ('.exe' if os.name == 'nt' else '')
    candidate = bin_dir / filename
    if candidate.is_file():
        return str(candidate)
    found = which(filename)
    if found:
        return found
    raise FileNotFoundError(f'Cannot find {filename} in {bin_dir} or PATH')


def simulation_command(bin_dir, data_dir, route, seed, tripfile):
    return [sumo_binary('sumo', bin_dir), '-n', str(data_dir / 'intersection.net.xml'),
            '-r', str(route), '--seed', str(seed), '--step-length', '1',
            '--no-step-log', 'true', '--duration-log.disable', 'true', '--no-warnings', 'true',
            '--time-to-teleport', '-1', '--waiting-time-memory', '10000',
            '--collision.check-junctions', 'true', '--collision.action', 'warn',
            '--tripinfo-output', str(tripfile), '--tripinfo-output.write-unfinished', 'true']
