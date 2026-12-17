"""Public fixed installation region for tower construction, in metres."""
from .stimuli import TEXT
BUILD_ZONE = {
    "version": "front-central-tower-zone-v2",
    "xy_bounds_m": [[-.15, -.35], [.15, -.05]],
    "center_xy_m": [0., -.20],
    "size_m": [.30, .30],
    "rule": TEXT["build_zone"],
}
