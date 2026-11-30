"""Tests for wipe/geometry.py: the official wipe-scoring geometry and our sweep planner.

Chamber frame: origin = the old part's latched resting position, world axes (translation only),
as in the official _update_wipe_faces (robofinals_tasks/chamber_service_task.py @ 17159e5).
"""

import itertools
import os
import re
from pathlib import Path

import numpy as np
import pytest

from wipe import geometry as g

REPO = Path(__file__).resolve().parents[1]
FACES = ("wall_x_neg", "wall_x_pos", "wall_y_neg", "wall_y_pos", "floor")


# ---- constants: copied, and checked against the official file when available --------------

def _official_task_file():
    for root in (os.environ.get("DORAEMON_SIM_DIR"), REPO.parent / "ecm2027_sim_track"):
        if root and (Path(root) / "robofinals_tasks" / "chamber_service_task.py").is_file():
            return Path(root) / "robofinals_tasks" / "chamber_service_task.py"
    return None


def test_constants_have_the_official_values():
    assert g.CHAMBER_INNER_HALF_X == 0.344
    assert g.CHAMBER_INNER_HALF_Y == 0.347
    assert g.CHAMBER_FLOOR_BELOW_PART_M == 0.183
    assert g.CHAMBER_INNER_HEIGHT_M == 0.30
    assert g.SPONGE_CHAMBER_CONTACT_DURATION_S == 0.5
    assert g.WIPE_FACE_MAX_DISTANCE_M == 0.08
    assert g.WIPE_FACE_OUTSIDE_TOLERANCE_M == 0.01
    assert g.WIPE_FACE_NAMES == FACES


def test_constants_match_the_official_source_file():
    path = _official_task_file()
    if path is None:
        pytest.skip("official chamber_service_task.py not found (set DORAEMON_SIM_DIR)")
    text = path.read_text(encoding="utf-8")
    for name in ("CHAMBER_INNER_HALF_X", "CHAMBER_INNER_HALF_Y", "CHAMBER_FLOOR_BELOW_PART_M",
                 "CHAMBER_INNER_HEIGHT_M", "SPONGE_CHAMBER_CONTACT_DURATION_S",
                 "WIPE_FACE_MAX_DISTANCE_M", "WIPE_FACE_OUTSIDE_TOLERANCE_M"):
        m = re.search(rf"^\s*{name}\s*=\s*([0-9.]+)", text, re.MULTILINE)
        assert m, f"{name} not found in {path}"
        assert getattr(g, name) == float(m.group(1)), name
    m = re.search(r"WIPE_FACE_NAMES\s*=\s*\(([^)]*)\)", text)
    assert tuple(re.findall(r'"(\w+)"', m.group(1))) == g.WIPE_FACE_NAMES


# ---- official scoring rules ------------------------------------------------------------

def test_face_distances_at_the_origin():
    d = g.face_distances(np.zeros(3))
    assert d == pytest.approx({"wall_x_neg": 0.344, "wall_x_pos": 0.344, "wall_y_neg": 0.347,
                               "wall_y_pos": 0.347, "floor": 0.183})


def test_face_distances_are_signed_and_follow_the_official_formulas():
    d = g.face_distances(np.array([0.30, -0.20, -0.10]))
    assert d["wall_x_neg"] == pytest.approx(0.30 + 0.344)
    assert d["wall_x_pos"] == pytest.approx(0.344 - 0.30)
    assert d["wall_y_neg"] == pytest.approx(-0.20 + 0.347)
    assert d["wall_y_pos"] == pytest.approx(0.347 + 0.20)
    assert d["floor"] == pytest.approx(-0.10 + 0.183)
    assert g.face_distances(np.array([0.36, 0, 0]))["wall_x_pos"] == pytest.approx(-0.016)  # outside


@pytest.mark.parametrize("p, face", [
    ((-0.32, 0.0, 0.0), "wall_x_neg"), ((0.32, 0.0, 0.0), "wall_x_pos"),
    ((0.0, -0.32, 0.0), "wall_y_neg"), ((0.0, 0.32, 0.0), "wall_y_pos"),
    ((0.0, 0.0, -0.16), "floor"),
])
def test_nearest_face(p, face):
    assert g.nearest_face(np.array(p)) == face


def test_nearest_face_ties_go_to_the_first_face_like_torch_min():
    # Equidistant from wall_x_neg and wall_y_neg (0.05 each): first in WIPE_FACE_NAMES wins.
    assert g.nearest_face(np.array([-0.294, -0.297, 0.0])) == "wall_x_neg"


@pytest.mark.parametrize("p, inside", [
    ((0.0, 0.0, 0.0), True),
    ((0.344 + 0.009, 0.0, 0.0), True),    # 0.9 cm into the wall: within the 1 cm tolerance
    ((0.344 + 0.011, 0.0, 0.0), False),   # 1.1 cm into the wall
    ((0.0, 0.0, -0.183 - 0.011), False),  # below the floor
    ((0.0, 0.0, 0.30 - 0.183), True),     # exactly at the cavity top (height 0.30)
    ((0.0, 0.0, 0.30 - 0.183 + 0.001), False),  # above the cavity top
])
def test_inside_cavity(p, inside):
    assert g.inside_cavity(np.array(p)) is inside


def test_credited_face_follows_the_official_rule_even_near_corners():
    # The scorer itself credits the nearest face near a corner; only our planner is stricter.
    assert g.credited_face(np.array([-0.30, -0.297, 0.0])) == "wall_x_neg"
    assert g.credited_face(np.array([-0.25, 0.0, 0.0])) is None   # 9.4 cm from the wall: too far
    assert g.credited_face(np.array([0.0, 0.0, 0.2])) is None     # above the cavity


# ---- sweep waypoints --------------------------------------------------------------------

@pytest.mark.parametrize("face", FACES)
def test_every_waypoint_scores_for_its_face_and_only_its_face(face):
    pts = g.sweep_waypoints(face)
    assert pts.ndim == 2 and pts.shape[1] == 3 and len(pts) >= 5
    for p in pts:
        d = g.face_distances(p)
        assert g.inside_cavity(p)
        assert d[face] < g.WIPE_FACE_MAX_DISTANCE_M
        assert d[face] == pytest.approx(g.DEFAULT_STANDOFF_M)
        assert g.nearest_face(p) == face
        assert g.credited_face(p) == face
        assert all(d[other] >= 0.10 for other in FACES if other != face), d


@pytest.mark.parametrize("face", FACES)
def test_sweep_is_a_dense_back_and_forth_path(face):
    pts = g.sweep_waypoints(face)
    steps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    assert steps.max() <= 0.02 + 1e-9           # dense enough to check every point passed
    assert np.allclose(pts[0], pts[-1])          # starts and ends at the face centre
    lateral = pts[:, 1] if face.startswith("wall_x") else pts[:, 0]
    assert lateral.max() - lateral.min() >= 0.15  # it really sweeps sideways


@pytest.mark.parametrize("standoff", [0.02, 0.05, 0.07])
def test_custom_standoff(standoff):
    for face in FACES:
        for p in g.sweep_waypoints(face, standoff=standoff):
            assert g.face_distances(p)[face] == pytest.approx(standoff)


@pytest.mark.parametrize("standoff", [0.0, -0.01, 0.08, 0.10])
def test_invalid_standoff_is_rejected(standoff):
    with pytest.raises(ValueError, match="standoff"):
        g.sweep_waypoints("floor", standoff=standoff)


def test_unknown_face_is_rejected():
    with pytest.raises(ValueError, match="face"):
        g.sweep_waypoints("ceiling")


# ---- corner rejection -------------------------------------------------------------------

def test_point_near_a_corner_is_rejected_by_the_planner():
    # 3.5 cm from wall_x_neg but only 5 cm from wall_y_neg: the scorer could flip faces.
    near_corner = np.array([[-0.344 + 0.035, -0.347 + 0.05, -0.03]])
    with pytest.raises(ValueError, match="wall_y_neg"):
        g.validate_waypoints("wall_x_neg", near_corner)


def test_point_near_the_floor_edge_is_rejected_for_a_wall_sweep():
    low = np.array([[0.344 - 0.035, 0.0, -0.183 + 0.06]])  # only 6 cm above the floor
    with pytest.raises(ValueError, match="floor"):
        g.validate_waypoints("wall_x_pos", low)


def test_sweep_that_would_reach_into_a_corner_is_rejected():
    with pytest.raises(ValueError):
        g.sweep_waypoints("wall_y_pos", half_span=0.30)  # x up to 0.30: 4.4 cm from wall_x_pos


def test_waypoint_outside_the_cavity_or_too_far_is_rejected():
    with pytest.raises(ValueError, match="cavity"):
        g.validate_waypoints("floor", np.array([[0.0, 0.0, 0.2]]))
    with pytest.raises(ValueError, match="0.08"):
        g.validate_waypoints("floor", np.array([[0.0, 0.0, -0.183 + 0.09]]))


# ---- sweep plan ---------------------------------------------------------------------------

def test_default_plan_covers_all_five_faces_once():
    plan = g.sweep_plan()
    faces = [face for face, _, _ in plan]
    assert sorted(faces) == sorted(FACES) and len(faces) == 5
    assert tuple(faces) == g.DEFAULT_ORDER


def test_every_dwell_is_at_least_0_8_s_and_above_the_official_0_5_s():
    for face, pts, dwell in g.sweep_plan():
        assert dwell >= 0.8 > g.SPONGE_CHAMBER_CONTACT_DURATION_S
        np.testing.assert_allclose(pts, g.sweep_waypoints(face))


def test_custom_order_and_dwell():
    order = ["floor", "wall_x_neg", "wall_y_neg", "wall_x_pos", "wall_y_pos"]
    plan = g.sweep_plan(order, dwell_s=1.5)
    assert [f for f, _, _ in plan] == order and all(d == 1.5 for _, _, d in plan)


@pytest.mark.parametrize("order, msg", [
    (["floor", "floor", "wall_x_neg", "wall_x_pos", "wall_y_neg"], "once"),
    (["floor", "wall_x_neg", "wall_x_pos", "wall_y_neg"], "once"),
    (["floor", "wall_x_neg", "wall_x_pos", "wall_y_neg", "ceiling"], "face"),
])
def test_bad_orders_are_rejected(order, msg):
    with pytest.raises(ValueError, match=msg):
        g.sweep_plan(order)


def test_too_short_dwell_is_rejected():
    with pytest.raises(ValueError, match="dwell"):
        g.sweep_plan(dwell_s=0.6)


def test_default_order_minimises_sponge_travel_over_all_orders():
    best = g.plan_travel(g.DEFAULT_ORDER)
    for order in itertools.permutations(FACES):
        assert best <= g.plan_travel(order) + 1e-12, order


def test_plan_travel_counts_entry_sweeps_transfers_and_exit():
    order = g.DEFAULT_ORDER
    pts = [g.ENTRY_POINT] + [p for f in order for p in g.sweep_waypoints(f)] + [g.ENTRY_POINT]
    expected = sum(np.linalg.norm(np.subtract(b, a)) for a, b in zip(pts, pts[1:]))
    assert g.plan_travel(order) == pytest.approx(expected)
    assert g.inside_cavity(np.asarray(g.ENTRY_POINT))


def test_point_near_the_top_of_the_cavity_is_rejected():
    # 1 mm below the top: a small z error would leave the cavity and reset the official timer.
    near_top = np.array([[0.344 - 0.035, 0.0, 0.30 - 0.183 - 0.001]])
    with pytest.raises(ValueError, match="top"):
        g.validate_waypoints("wall_x_pos", near_top)


@pytest.mark.parametrize("face", FACES)
def test_every_waypoint_keeps_clear_of_the_cavity_top(face):
    for p in g.sweep_waypoints(face):
        height = g.face_distances(p)["floor"]
        assert height <= g.CHAMBER_INNER_HEIGHT_M - g.MIN_TOP_CLEARANCE_M


def test_default_order_is_deterministic_among_equally_short_orders():
    best = g.plan_travel(g.DEFAULT_ORDER)
    ties = sorted(o for o in itertools.permutations(FACES) if abs(g.plan_travel(o) - best) < 1e-9)
    assert len(ties) >= 2 and g.DEFAULT_ORDER == ties[0]


def test_default_standoff_is_0_018_from_the_b1_demo():
    # B1 (successful demo) pressed with the sponge centre 1.2-2.0 cm from each face while credited.
    assert g.DEFAULT_STANDOFF_M == 0.018
    for face in FACES:
        for p in g.sweep_waypoints(face):
            assert g.face_distances(p)[face] == pytest.approx(0.018)


@pytest.mark.parametrize("standoff", np.round(np.arange(0.010, 0.0301, 0.001), 3).tolist())
@pytest.mark.parametrize("face", FACES)
def test_every_standoff_from_1_to_3_cm_gives_valid_waypoints(face, standoff):
    pts = g.sweep_waypoints(face, standoff=standoff)
    assert len(pts) >= 5
    for p in pts:
        assert g.inside_cavity(p)
        assert g.face_distances(p)[face] < g.WIPE_FACE_MAX_DISTANCE_M
        assert g.face_distances(p)[face] == pytest.approx(standoff)
        assert g.nearest_face(p) == face
