# Wiping the chamber (stage 4): geometry and sweep plan

Wiping is worth **6 of the 13 points**: 1 for picking up the sponge (point 4a) and 1 for each of
the 5 inner faces (4b: `wall_x_neg`, `wall_x_pos`, `wall_y_neg`, `wall_y_pos`, `floor`).
`wipe/geometry.py` copies the official scoring geometry and plans sweeps that satisfy it.

**Planning only.** At run time our policy may not read exact object positions from the simulator.
The chamber position (the frame origin below) must come from the cameras or from the robot's own
pose estimate. These functions turn that estimate into sweep targets, and the tests prove the
targets score if the estimate is right.

## The official rule, in plain words

Source: `robofinals_tasks/chamber_service_task.py` @ `17159e5`, `_update_wipe_faces` (lines 428–454).

- **Frame:** positions are measured from the **old part's resting position**, along the world axes (translation only).
  - The pose is latched once, 0.5 s after reset.
  - The old part is the object `Chamber002`; `Chamber002_01` is the replacement. In the demos, `Chamber002` starts within 1 cm of the chamber body.
  - The cavity spans x ±0.344 m and y ±0.347 m, from 0.183 m below that point (the floor) to 0.30 m above the floor (the top of the cavity).
- **Distances:** for the sponge's centre, the scorer computes its signed distance to each of the 5
  faces (positive inside). The floor's distance is simply the height above the floor. There is
  no "top" face.
- **Nearest face:** the face with the **smallest** of those 5 distances. On an exact tie, the first in the list
  above wins.
- **Inside:** the centre is at most 1 cm beyond any face, and at most 0.30 m above the floor.
- **A face is timed** only while the sponge touches the chamber **and** its centre is inside the cavity
  **and** within 8 cm of the nearest face. The timer belongs to that nearest face.
- **Credit:** a face is credited once its timer reaches **0.5 s of unbroken time**. Any step without
  contact, or with a different nearest face, **resets that face's timer to zero**.
- **Gating:** wiping only counts after stages 1–3 are complete, the old part's reference is latched, and point 4a
  is earned. Point 4a means the sponge is lifted at least 1 cm above the lowest height it has had (line 525).
  **Stage 5 needs all 6 stage-4 points** (line 526), so a single missed wall also loses stages 5 and 6.

Our functions are a float64 model of this rule. On about 3 million points (random, near faces and exact ties)
they matched the official torch code exactly in float64. The official scorer runs in float32, so a point exactly
on a tie or a boundary can come out differently. Our planned waypoints stay at least 6.5 cm from any tie or boundary.

## Our plan

| Setting | Value | Why |
|---|---|---|
| Standoff (sponge centre to face) | **0.018 m** default (any value 0.010–0.030 m is tested valid) | the successful B1 demo pressed at 1.2–2.0 cm; must be < 0.08 m and close enough that the sponge really touches |
| Clearance from every other face | **≥ 0.10 m** | the target face stays the clear nearest face, even with a few cm of pose error |
| Clearance below the cavity top | **≥ 0.05 m** | a small height error must not take the sponge out of the cavity (that resets the timer) |
| Dwell per face | **1.0 s** (minimum 0.8 s) | twice the official 0.5 s, because any contact gap resets the timer |
| Wall sweeps | horizontal, ±0.10 m around the wall centre, 0.15 m above the floor | mid-height: far from the floor and from the top of the cavity |
| Floor sweep | zigzag, x ±0.10 m on lanes y = −0.08, 0, +0.08 m | well away from all 4 walls |
| Default order | `floor → wall_y_neg → wall_x_neg → wall_y_pos → wall_x_pos` | one of 8 equally short orders (mirror symmetry) out of 120; ties go to the alphabetically first. 4.93 m of sponge-centre travel from the entry point and back (worst order: 5.32 m). Sponge-centre travel is a stand-in for arm travel. |

Each sweep starts and ends at its face centre, and waypoints are at most 2 cm apart. The tests check
every waypoint: it is inside the cavity, less than 0.08 m from its face, that face is the nearest, every
other face is at least 0.10 m away, and the point is at least 0.05 m below the top. Every distance is
linear in position, so the valid region for a face is convex, and straight moves between checked points
stay valid. `validate_waypoints()` rejects any point near a corner, an edge or the top, so a hand-made
sweep can be checked the same way.

```python
from wipe.geometry import sweep_plan
for face, waypoints, dwell_s in sweep_plan():   # chamber frame, metres
    ...  # move the sponge centre along waypoints, keeping contact for at least dwell_s
```

## Standoff: what the demos show

The default standoff is **0.018 m**. It is based on the demos: the sponge centre in the scorer's frame,
in the frames where the rule would credit a face.

| Demo | Sponge centre to the credited face | Behaviour |
|---|---|---|
| **B1** (batch 1 `ChamberServiceTask_1793172869923601`, demo_3) | **1.2–2.0 cm** | median ≈ minimum: steady pressing on every face |
| B2 (batch 2 `ChamberServiceTask_1792554403175855`, demo_7) | 1.9–4.0 cm | median 3–5 cm: lighter, more varied contact |

B1 is the clean, steady pressing, so 0.018 m sits in its range. The `standoff=` parameter is kept:
`sweep_waypoints(face, standoff=...)` and `sweep_plan(..., standoff=...)`. The tests prove that every
standoff from 0.010 to 0.030 m (in 1 mm steps) gives valid waypoints for every face. Each point is inside
the cavity, less than 0.08 m from its face, and that face is the nearest.

**Open question: what the cavity constants measure.** The official comment says they were "measured
in simulation by pressing the sponge on each face". Two readings are possible:
1. **They are the wall surfaces.** Then the sponge centre can never get closer than the sponge's half-thickness.
2. **They are the sponge-centre positions at contact.** Then pressing happens at a distance of about 0.

The demos fit neither exactly, which is why the value has to be settled in the simulator (below).

## Simulator check (rent day)

On the GPU pod, run the full sweep plan (`sweep_plan(standoff=s)`) at **s = 0.010, 0.015, 0.020 and 0.025 m**,
several episodes each. For each episode, log which of the 5 faces were credited (stage-4 points 4b).
**Keep the standoff that scores all 5 faces most often**, set `DEFAULT_STANDOFF_M` to it, and record
the counts here. Tie-break: the larger standoff, since it is less likely to push the arm into the wall.
While doing this, note whether contact starts closer than any of these values. That answers which
reading of the cavity constants is right.

## Sponge grasp (measured in the demos)

The sponge is held by the **right** arm. Its centre sits about **0.28–0.29 m along the end-effector
frame's −x axis**, with almost no sideways offset:
- batch 1: (−0.292, 0.000, +0.002) m;
- batch 2: (−0.275, +0.001, +0.017) m.

The variation within each demo is 1–3 cm. To put the sponge centre on a waypoint, command the
end-effector about 0.28 m back from it along its own x axis. This is two demos only, so confirm it on more.

## Afterwards: put the sponge back on the table

Returning the sponge to the table is required (organiser statement, 7 Nov). Anywhere on the
table is fine. The organisers confirmed on 26 Nov that it **does not affect stage 5 scoring**, so
it is a simple final move after the last sweep:
1. lift straight up to `ENTRY_POINT`, above the cavity centre;
2. move clear of the chamber over the table;
3. lower and release.

Evaluation is fully automatic with no interventions: the sweep and the return must succeed
without any human help, so every move has to tolerate small pose errors (hence the clearances).

## Open questions

1. **Cavity constants and the right standoff:** are the constants wall surfaces or sponge-centre
   contact positions? Settle it with the simulator check above. The default of 0.018 m comes from the demos only.
2. **Grasp offset:** measured about −0.28 m along the end-effector x axis in two demos. Confirm on more
   demos, and check that it holds for the grasps our own skill makes.
3. **Run-time chamber pose:** how accurately we can estimate the old part's resting position from
   cameras and the robot pose. If the error exceeds ~5 cm, raise `MIN_OTHER_FACE_M` and re-check the clearances.
