"""Public fixed installation region for tower construction, in metres."""
BUILD_ZONE = {
    "version": "front-central-tower-zone-v2",
    "xy_bounds_m": [[-.15, -.35], [.15, -.05]],
    "center_xy_m": [0., -.20],
    "size_m": [.30, .30],
    "rule": "整个连通结构的水平投影须在区域内，边界包含在内；最终一秒越界的结构不计分。",
}
