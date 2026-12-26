"""Build private SUMO scenarios for training or replaying one DDQN policy."""
from contextlib import contextmanager
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from . import baseline, improved, radar, scenario, sensor


RADAR_RANGES = {"radar_150m": 150, "radar_30m": 30}
MODELS = ("baseline", "improved", *RADAR_RANGES)
INITS = (42, 43, 44, 72, 73, 74)
WEIGHTS = Path(__file__).resolve().parents[1] / "weights"


def create_agent(model, init):
    if model not in MODELS:
        raise ValueError(f"Unknown policy: {model}")
    network = baseline if model == "baseline" else improved
    return network.DQN(network.STATE_DIM, seed=init)


class _Intersection:
    def __init__(self, directory, model, profile):
        self.directory = directory
        self.states, self.dest = scenario.build_network(directory)
        self.options = {}
        if model in RADAR_RANGES:
            self.engine = radar
            self.options = dict(profile=profile, obs_range=RADAR_RANGES[model])
        else:
            self.engine = baseline if model == "baseline" else improved

    def run(self, agent, seed, *, epsilon=0., training=False, record=False, amp=.15):
        """Return overall and per-stage metrics. Enable record for queue statistics."""
        with TemporaryDirectory(dir=self.directory) as tmp:
            path = Path(tmp)
            copyfile(self.directory / "intersection.net.xml", path / "intersection.net.xml")
            return self.engine.run(path, seed, self.states, self.dest, agent, epsilon=epsilon,
                                   training=training, record=record, amp=amp, **self.options)


@contextmanager
def Environment(model, profile="clean"):
    """Each process uses its own intersection and one SUMO instance at a time."""
    if model not in MODELS or profile not in sensor.PROFILES:
        raise ValueError(f"Unknown policy or sensor profile: {model}, {profile}")
    if model not in RADAR_RANGES and profile != "clean":
        raise ValueError("Only the radar policies accept normal and stress profiles")
    with TemporaryDirectory(prefix="intersection-") as tmp:
        yield _Intersection(Path(tmp), model, profile)
