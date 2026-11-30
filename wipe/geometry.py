"""Wipe-scoring geometry of the official scorer, and a sweep planner that satisfies it.

PLANNING ONLY. Every position here is in the chamber frame: origin = the old part's latched
resting position, world axes, translation only (official: rel = sponge_pos_w - _old_part_ref).
At run time our policy may NOT read object positions from the simulator: the chamber position
must come from the cameras or the robot's own pose estimate (see wipe/README.md).

Official source: rocochallenge/ecm2027_sim_track robofinals_tasks/chamber_service_task.py @ 17159e5,
ChamberServiceTask._update_wipe_faces (lines 428-454). Its rule, restated:
  * distances (lines 437-446), signed, positive inside the cavity:
      wall_x_neg = x + HALF_X, wall_x_pos = HALF_X - x, wall_y_neg = y + HALF_Y,
      wall_y_pos = HALF_Y - y, floor = height = z + FLOOR_BELOW_PART   (no top face)
  * nearest face (line 447): torch.min over those 5 values, in WIPE_FACE_NAMES order
    (first index on a tie, like numpy.argmin)
  * inside (line 448): nearest distance >= -OUTSIDE_TOLERANCE and height <= INNER_HEIGHT
  * touching (line 449): sponge-chamber contact AND inside AND nearest distance <= MAX_DISTANCE
  * timer (lines 452-454): the nearest face's timer grows by one step while touching; every
    other face's timer is reset to 0 each step. A face is credited once its timer reaches
    CONTACT_DURATION. Wiping only counts after stages 1-3 and point 4a (line 525).
This is a float64 model: verified identical to the official torch code on ~3M float64 points,
but exact ties and exact boundaries can differ from the float32 scorer. The planner keeps
>= 6.5 cm clear of any tie or boundary, so its waypoints are unaffected.
"""

from __future__ import annotations

import itertools

import numpy as np

# ---- official constants (chamber_service_task.py @ 17159e5) ---------------------------------
CHAMBER_INNER_HALF_X = 0.344             # line 130
CHAMBER_INNER_HALF_Y = 0.347             # line 131
CHAMBER_FLOOR_BELOW_PART_M = 0.183       # line 132: floor is this far below the old part's rest
CHAMBER_INNER_HEIGHT_M = 0.30            # line 133: cavity height above the floor
SPONGE_CHAMBER_CONTACT_DURATION_S = 0.5  # line 136: continuous contact needed per face
WIPE_FACE_MAX_DISTANCE_M = 0.08          # line 139: sponge centre to the nearest face
WIPE_FACE_OUTSIDE_TOLERANCE_M = 0.01     # line 140: centre may be at most 1 cm beyond a face
WIPE_FACE_NAMES = ("wall_x_neg", "wall_x_pos", "wall_y_neg", "wall_y_pos", "floor")  # line 141

# ---- our planning choices ------------------------------------------------------------------
DEFAULT_STANDOFF_M = 0.018   # sponge centre to the wiped face: B1 demo pressed at 1.2-2.0 cm (wipe/README.md)
MIN_OTHER_FACE_M = 0.10      # every other face stays at least this far: no corner ambiguity
MIN_TOP_CLEARANCE_M = 0.05   # stay this far below the cavity top (leaving the cavity resets the timer)
MIN_DWELL_S = 0.8            # >= 0.8 s planned contact per face (official needs 0.5 s unbroken)
DEFAULT_DWELL_S = 1.0
WALL_SWEEP_HEIGHT_M = 0.15   # wall sweeps run this high above the floor (cavity is 0.30 deep)
WALL_HALF_SPAN_M = 0.10      # wall sweep: +-10 cm sideways around the wall centre
FLOOR_HALF_SPAN_M = 0.10     # floor sweep: +-10 cm along x ...
FLOOR_LANE_M = 0.08          # ... on three lanes y = -8, 0, +8 cm
WAYPOINT_SPACING_M = 0.02    # densified so every point the sponge passes is checked
# Where the sponge enters and leaves the cavity: above its centre, 25 cm above the floor.
ENTRY_POINT = (0.0, 0.0, 0.25 - CHAMBER_FLOOR_BELOW_PART_M)


def _check_face(face: str) -> None:
    if face not in WIPE_FACE_NAMES:
        raise ValueError(f"unknown face {face!r}; expected one of {WIPE_FACE_NAMES}")


def _distance_array(p) -> np.ndarray:
    x, y, z = np.asarray(p, dtype=np.float64).reshape(3)
    return np.array([x + CHAMBER_INNER_HALF_X, CHAMBER_INNER_HALF_X - x,
                     y + CHAMBER_INNER_HALF_Y, CHAMBER_INNER_HALF_Y - y,
                     z + CHAMBER_FLOOR_BELOW_PART_M])


def face_distances(p) -> dict[str, float]:
    """Signed distance (m) from point p to each cavity face, positive inside (official rule)."""
    return {name: float(d) for name, d in zip(WIPE_FACE_NAMES, _distance_array(p))}


def nearest_face(p) -> str:
    """Face with the smallest signed distance; ties go to the first face (like torch.min)."""
    return WIPE_FACE_NAMES[int(np.argmin(_distance_array(p)))]


def inside_cavity(p) -> bool:
    """Official 'in cavity': nearest distance >= -1 cm and height above the floor <= 0.30 m."""
    d = _distance_array(p)
    return bool(d.min() >= -WIPE_FACE_OUTSIDE_TOLERANCE_M and d[4] <= CHAMBER_INNER_HEIGHT_M)


def credited_face(p) -> str | None:
    """Face the official scorer would time at p, given sponge-chamber contact (not modelled)."""
    if inside_cavity(p) and _distance_array(p).min() <= WIPE_FACE_MAX_DISTANCE_M:
        return nearest_face(p)
    return None


def validate_waypoints(face: str, points) -> np.ndarray:
    """Raise ValueError unless every point scores for `face` with a safe margin.

    Each point must be inside the cavity, closer than 0.08 m to `face`, have `face` as its
    nearest face, and stay at least MIN_OTHER_FACE_M from every other face (rejects corners,
    where a small pose error would switch the nearest face and reset the official timer).
    """
    _check_face(face)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    for i, p in enumerate(pts):
        d = face_distances(p)
        if not inside_cavity(p):
            raise ValueError(f"waypoint {i} {p.round(3).tolist()} is outside the cavity")
        if d["floor"] > CHAMBER_INNER_HEIGHT_M - MIN_TOP_CLEARANCE_M:
            raise ValueError(f"waypoint {i} is only {CHAMBER_INNER_HEIGHT_M - d['floor']:.3f} m below the "
                             f"cavity top (need >= {MIN_TOP_CLEARANCE_M} m)")
        if d[face] >= WIPE_FACE_MAX_DISTANCE_M:
            raise ValueError(f"waypoint {i} is {d[face]:.3f} m from {face} (must be < {WIPE_FACE_MAX_DISTANCE_M})")
        for other, dist in d.items():
            if other != face and dist < MIN_OTHER_FACE_M:
                raise ValueError(f"waypoint {i} is only {dist:.3f} m from {other} "
                                 f"(near a corner/edge; need >= {MIN_OTHER_FACE_M} m)")
        if nearest_face(p) != face:
            raise ValueError(f"waypoint {i}: nearest face is {nearest_face(p)}, not {face}")
    return pts


def _densify(corners: list[tuple[float, float, float]], spacing: float) -> np.ndarray:
    pts = [np.asarray(corners[0], dtype=np.float64)]
    for a, b in zip(corners, corners[1:]):
        a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / spacing)))
        pts.extend(a + (b - a) * k / n for k in range(1, n + 1))
    return np.array(pts)


def sweep_waypoints(face: str, standoff: float = DEFAULT_STANDOFF_M,
                    half_span: float | None = None) -> np.ndarray:
    """Back-and-forth sponge-centre path (N, 3) on `face`, starting and ending at its centre.

    Walls: horizontal sweep centre -> +half_span -> -half_span -> centre at WALL_SWEEP_HEIGHT_M
    above the floor. Floor: three lanes along x (zigzag). The sponge centre stays exactly
    `standoff` from the face. Raises ValueError if any point would not score safely.
    """
    _check_face(face)
    if not 0.0 < standoff < WIPE_FACE_MAX_DISTANCE_M:
        raise ValueError(f"standoff must be > 0 and < {WIPE_FACE_MAX_DISTANCE_M} m, got {standoff}")
    if face == "floor":
        a = FLOOR_HALF_SPAN_M if half_span is None else half_span
        z = -CHAMBER_FLOOR_BELOW_PART_M + standoff
        lane = FLOOR_LANE_M
        corners = [(0, 0, z), (-a, -lane, z), (a, -lane, z), (a, 0, z),
                   (-a, 0, z), (-a, lane, z), (a, lane, z), (0, 0, z)]
    else:
        a = WALL_HALF_SPAN_M if half_span is None else half_span
        z = WALL_SWEEP_HEIGHT_M - CHAMBER_FLOOR_BELOW_PART_M
        sign = -1.0 if face.endswith("_neg") else 1.0
        if face.startswith("wall_x"):
            x = sign * (CHAMBER_INNER_HALF_X - standoff)
            corners = [(x, 0, z), (x, a, z), (x, -a, z), (x, 0, z)]
        else:
            y = sign * (CHAMBER_INNER_HALF_Y - standoff)
            corners = [(0, y, z), (a, y, z), (-a, y, z), (0, y, z)]
    return validate_waypoints(face, _densify(corners, WAYPOINT_SPACING_M))


def _path_length(points) -> float:
    pts = np.asarray(points, dtype=np.float64)
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def plan_travel(order) -> float:
    """Sponge-centre path length (m): entry point -> each sweep in `order` -> back to entry."""
    pts = [np.asarray(ENTRY_POINT, dtype=np.float64)]
    for face in order:
        pts.extend(sweep_waypoints(face))
    pts.append(np.asarray(ENTRY_POINT, dtype=np.float64))
    return _path_length(pts)


def _shortest_order() -> tuple[str, ...]:
    # 5! = 120 orders: brute force is exact and instant. Several orders are equally short
    # (mirror symmetry); round away float noise and take the alphabetically first of them.
    return min(itertools.permutations(WIPE_FACE_NAMES), key=lambda o: (round(plan_travel(o), 9), o))


DEFAULT_ORDER: tuple[str, ...] = _shortest_order()


def sweep_plan(order=None, dwell_s: float = DEFAULT_DWELL_S,
               standoff: float = DEFAULT_STANDOFF_M) -> list[tuple[str, np.ndarray, float]]:
    """[(face, waypoints, dwell_s), ...] covering every face exactly once.

    dwell_s is the minimum unbroken sponge contact to hold on each face while it is the nearest
    face (official credit needs 0.5 s; any gap or face switch restarts the official timer).
    Default order: the one that minimises sponge-centre travel from ENTRY_POINT and back.
    """
    order = DEFAULT_ORDER if order is None else tuple(order)
    for face in order:
        _check_face(face)
    if sorted(order) != sorted(WIPE_FACE_NAMES):
        raise ValueError(f"order must contain every face exactly once, got {list(order)}")
    if dwell_s < MIN_DWELL_S:
        raise ValueError(f"dwell_s must be >= {MIN_DWELL_S} s, got {dwell_s}")
    return [(face, sweep_waypoints(face, standoff), float(dwell_s)) for face in order]
