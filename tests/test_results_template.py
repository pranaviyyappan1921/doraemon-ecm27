import csv
from pathlib import Path

TEMPLATE = Path(__file__).resolve().parents[1] / "eval" / "results_template.csv"

# Copy of ChamberServiceTask.POINT_NAMES from the official repo:
# rocochallenge/ecm2027_sim_track, robofinals_tasks/chamber_service_task.py @ 17159e5
POINT_NAMES = (
    "1a_lid_lifted_1cm",
    "1b_lid_stable_open",
    "2_part_lifted_1cm",
    "3_part_in_box_stable",
    "4a_sponge_picked_up",
    "4b_wipe_wall_x_neg",
    "4b_wipe_wall_x_pos",
    "4b_wipe_wall_y_neg",
    "4b_wipe_wall_y_pos",
    "4b_wipe_floor",
    "5a_new_part_lifted_1cm",
    "5b_new_part_placed_stable",
    "6_lid_closed_stable",
)


def _header():
    with TEMPLATE.open(newline="") as f:
        return next(csv.reader(f))


def test_point_columns_match_official_point_names():
    assert tuple(_header()[6:19]) == POINT_NAMES


def test_full_header():
    assert _header() == [
        "date", "who", "git_commit", "build", "runs", "mean_score_13",
        *POINT_NAMES, "gpu_hours", "notes",
    ]
