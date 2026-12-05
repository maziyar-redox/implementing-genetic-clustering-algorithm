from dataclasses import dataclass

@dataclass
class FogNode:
    id: int
    layer: int

    cpu: float
    memory: float
    bandwidth: float

    x: float
    y: float

    @property
    def resources(self):
        return [
            self.cpu,
            self.memory,
            self.bandwidth,
        ]


@dataclass
class IoTApplication:
    id: int

    cpu: float
    memory: float
    bandwidth: float

    x: float
    y: float

    max_delay: float

    @property
    def resources(self):
        return [
            self.cpu,
            self.memory,
            self.bandwidth,
        ]

    @property
    def position(self):
        return [
            self.x,
            self.y,
        ]
