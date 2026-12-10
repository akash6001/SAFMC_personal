# safmc_sim: SAFMC 2027 Category Swarm simulator

A simulator of the SAFMC 2027 Category Swarm search-and-rescue mission, built around
the team's actual hardware (ESP32-S3 + PX4 optical flow + ring of eight VL53L5CX
sensors + OV2640 AprilTag camera) and its onboard NanoSLAM. It is meant for
comparing strategies and tuning parameters before flight testing: swarm size, speed,
avoidance thresholds, search strategy, task allocation, localisation method and radio
protocol.

Every run produces the booklet's mission score (Section 3.4) from the *true* final
state of the field, so you can see the cost of each source of error. For example, a
drone that thinks it landed 0.8 m from a victim but is really 1.1 m away scores nothing.

```
pip install numpy scipy matplotlib        # python >= 3.10; pyyaml optional; pytest for tests
python -m safmc_sim run --seed 3 --replay out/run3.html        # one 10-min mission + HTML replay
python -m safmc_sim mc --seeds 0-19 --workers 8 --out results/base.csv
python -m safmc_sim sweep --grid swarm.n_drones=10,15,20,25 --grid nav.speed=0.3,0.5,0.8 --seeds 0-9
python -m safmc_sim optimise --space nav.speed=0.25:0.9 --space avoid.d_stop=0.2:0.6 \
        --space tasks.allocation=[auction,nearest] --budget 27 --seeds0 3
python -m safmc_sim calibrate --method nanoslam --n 20         # lab rectangle check
python -m safmc_sim arena --seed 4 --png arena.png             # preview a random play field
python -m safmc_sim show-config                                # every parameter and its default
python -m pytest tests/                                        # unit + smoke tests
```
Any parameter can be overridden with `--set key=value` (e.g. `--set loc.method=amcl
--set comms.protocol=espnow_mesh`) or a JSON/YAML file with `--config`. Unknown keys
raise an error. Example configs are in `configs/`. Every default in
`safmc_sim/config.py` is tagged with its source: [booklet], [urex], [lab], [ds] (datasheet),
[px4], [lit] (paper) or [assume].

Runtime: about 80-95 s of CPU per 10-minute, 25-drone mission on one core. Sweeps run
in parallel (`--workers`). `--fast` lowers the ToF/decision rates for quick
exploration. Use the default rates to confirm a result.

---------------------------------------------------------------------------------------

## What is simulated

### Play field: `arena.py` [booklet 3.2]
* 18 x 18 m field. Start Area 18 x 5, Known Search Area 11 x 6.5, Victim Reporting
  Area 7 x 6.5 with four 2 x 2 m zones, Unknown Search Area 18 x 6.5. All walls are
  2 m high, and netting surrounds the field.
* The Known Search Area follows the diagram: a room with two openings, a wall at the
  Known/VRA boundary and the inner wall with one doorway into the Unknown area. Each
  run jitters these positions by up to ±0.3 m, because the booklet does not give
  exact positions. The team's *prior map* is the un-jittered diagram, so it is wrong
  by that amount, like in reality.
* Unknown Search Area: 1-4 random walls, attached or free-standing, at least 2 m
  apart. 2-6 pillars (0.3 m diameter on a 0.5 m x 0.15 m base), at least 1 m from walls
  and from each other. Both counts are configurable.
* Targets: 2-4 regular victims, 1-4 bonus victims (biased towards "harder" places:
  near walls, corners, far from the doorway), 1-4 fires (50 % placed within 2.5 m of a
  victim) and 2 comms terminals. The Unknown area always holds at least one bonus
  victim, one fire and one terminal [booklet 3.3.8]. Every target has a reachable
  landing spot with line of sight.
* Two booklet ambiguities are config options:
  * `arena.perimeter_mode`: `as_drawn` (orange wall only around the Unknown area,
    netting elsewhere) or `full` (walls on three sides of the whole field).
  * `arena.pillar_gap_min`: the table says ≥ 1 m, the diagram legend ≥ 1.5 m.
* Team-designed markers (`arena.marker`): footprint, height, tag size, and tags on the
  top and/or sides. Markers taller than the flight altitude become ToF obstacles.

### Drone and PX4: `dynamics.py`
* Planar rigid-body motion at the flight altitude, plus take-off, landing and
  touch-down phases. The PX4 cascade runs in PX4's *own estimated* frame: a P position
  loop, a PID velocity loop and a tilt limit (MPC_* defaults, or your QGC `.params`
  file via `px4.params_file`). Attitude lag, rotor drag and turbulence are included.
* EKF2 optical-flow odometry, with no compass:
  * flow scale error N(+2 %, 1 %) per drone [urex 4.4: rooms 2-3 % too large];
  * coloured velocity noise;
  * gyro bias drift [urex: < 0.03 °/s];
  * hand-placement error at take-off;
  * optional position resets;
  * optional flow dropouts over poor-texture floor, leading to a position freeze and
    the PX4 land failsafe [lab session 2].
* Battery: hover endurance with per-pack spread, a speed-dependent draw and the
  critical-battery land failsafe.
* Collisions: walls, pillars, netting and drone-to-drone contact (a probability of
  bringing both down). The touch-down slide is included [lab: PX4 slides up to ~3 s].

### Sensors: `sensors.py`
* **ToF ring**: 8 x VL53L5CX, 8 x 8 zones, rows 2-5. A zone sees a low object (marker,
  pillar base, landed drone) only when the object fills enough of the zone, so the
  ring looks over close low objects. Range noise, grazing-incidence spread, a detection
  probability falling with range, outliers and netting returns are modelled. The
  firmware column is the median of rows 2-5 with a 2.5 m "no target" cut [urex 3.3.2].
* **Camera + AprilTag**: OV2640 at 320 x 240 (drone 8 calibration fx = 186.84). A tag
  decodes when its foreshortened short side is at least 10.3 px x quad_decimate, plus
  1.5 px per pixel of motion blur. This threshold was fitted to your tag-range numbers
  (12 cm → 0.55 m, 18 cm → 0.75 m at decimate 2; 0.65/0.85-0.9 m at 1.5; 0.45 m with
  3 px blur), and `tests/test_components.py` checks it. Detections need
  `camera.confirm_n` hits within a window (TAG_CONFIRMED). **The camera pitch is an
  assumption: set `camera.pitch_deg` to your mount.**
* **UWB** (optional, hypothetical hardware): two-way ranging to anchors that the rules
  allow (≤ 10 in the Known area + VRA, any number in the Start Area, none in the
  Unknown area), with a non-line-of-sight bias per wall crossed. Landed drones can act
  as anchors (Land & Localize).

### Localisation: `loc/` (`loc.method`)
| method | what it is | source |
|---|---|---|
| `odom` | PX4 EKF2 flow odometry only | baseline |
| `nanoslam` | Your port. Pose every `pose_interval_s`; 400 ms scan de-skewed by odometry; raw-odometry edges (8 cm, 0.1°) plus point-to-line ICP edges (3 cm, 3°); one loop closure per pose; Gauss-Newton every 5 poses, accepted only if the newest pose moves < 0.5 m; ESP32 pass time modelled (23 ms per ICP match). Graph cap `max_poses`; `on_full`: `stop` (firmware today) or `submap`. Optional `collab` inter-drone constraints from shared keyframes. | urex Table B.2, lab F1-F5; Niculescu 2024/2025; Censi 2008; Grisetti 2010 |
| `mcl` | Monte Carlo localisation on the prior map, likelihood-field sensor model | Dellaert 1999; Thrun 2005 |
| `amcl` | MCL with KLD-sampling adaptive particle count, ROS-style update thresholds and optional augmented-MCL recovery | Fox 2003 |
| `icp_map` | Scan-to-prior-map point-to-line ICP, blended into the estimate | Censi 2008 |
| `uwb_ekf` | EKF fusing odometry with UWB ranges, chi-squared gating against NLOS outliers, landed drones as anchors | Mueller 2015; Pourjabar 2023 |
| `hybrid` | `loc.hybrid_known` (e.g. AMCL) outside the Unknown area, `loc.hybrid_unknown` (e.g. NanoSLAM) inside | |
| `loc.heading_snap` | Add-on for any method: orthogonal-wall (Manhattan) heading correction from straight wall segments in the ToF ring | Coughlan & Yuille 1999; Stückler & Behnke 2008; Peasley 2012 |

Planning always uses each drone's *estimate*. Setpoints are converted into PX4's frame
through the estimate, as the ESP32 would do, so localisation error moves the real drone.

### Mapping: `mapping.py`
Each drone builds its own 0.1 m log-odds grid from its ToF columns at its *estimated*
pose, seeded weakly with the prior map. ToF hits near broadcast teammate positions are
not marked as walls. A 0.2 m team grid holds free, occupied and "searched" cells
(floor inside the camera's tag-decoding footprint, with line of sight on the drone's
own map). Teammates' changes are merged as a grow-only set union [urex 5.6].

### Radio: `comms.py` (`comms.protocol`)
* Channel: COST-231 multi-wall path loss (n = 2 plus 4 dB per board wall),
  temporally correlated log-normal shadowing, Rician/Rayleigh fading per packet, a
  per-drone antenna loss, and extra loss for drones landed on the floor. Packet error
  rate follows the ESP32-S3 sensitivity for the PHY rate (−98.4 dBm at 1 Mbps).
* MAC: CSMA fair sharing of the airtime left by other 2.4 GHz users
  (`ext_busy_frac`), residual collisions, and hidden-terminal collisions. Packets
  above `payload_max` are fragmented. ESP-NOW's ~4 ms per-packet driver overhead is
  modelled (Espressif measured ~214 kbit/s).
* Protocols:
  * `espnow`: broadcast, no ACK;
  * `espnow_mesh`: flooding with TTL and duplicate suppression; landed drones relay;
  * `wifi_ap`: star through an AP/GCS with unicast retries, client cap and rebroadcast;
  * `none`.
* Messages carry real payload sizes: beacons (5 Hz), target reports, bids, locks,
  landed notices, map deltas and keyframes.

### Swarm behaviour: `agent.py` (runs per drone on what that drone knows)
* **Strategies** (`strategy.name`):
  * `hybrid` (the UREx proposal): explorers do coverage search in the Unknown area;
    searchers sweep strips of the Known area, then join anywhere; reporters search
    and then report;
  * `frontier`: everyone does coverage/frontier search with a discount near
    teammates' goals [Burgard 2005];
  * `sweep`: area partition plus boustrophedon lanes [Choset 2000];
  * `wallfollow`: a mapless SGBA-like baseline [McGuire 2019].
* **Take-off**: at most two simultaneous groups, each with a ≤ 10 s spread. The run
  clock starts when a drone leaves the Start Area [booklet 3.3.1-3.3.2].
* **Task allocation** (`tasks.allocation`):
  * `auction`: CBBA-style consensus on the highest time-discounted bid, with locks
    near the target and timeouts [Choi 2009; Johnson 2011];
  * `nearest`;
  * `finder_lands`;
  * `central` (assignment by the GCS).
* **Victim, fire and comms logic**: fires are only extinguished when they block a known
  victim (or `extinguish_policy=all`). A combined landing spot is used when one landing
  can cover both. Victims are optionally only rescued once 2.5 m around them is
  searched [urex 5.6]. Both comms terminals count towards the 1.5x multiplier.
* **Landing** (`tasks.landing_mode`): `visual` re-detects the tag before touch-down
  and refines the spot relative to the tag; `blind` flies to the shared estimate.
* **Reporting**: `tasks.n_reporters` (0-3) land in the zone for the believed rescued
  count at `report_time_s`, or earlier if the battery requires it.
  `tasks.report_count_mode=visual` counts only visually confirmed rescues.
* **Avoidance**: the ToF stop/slow/repel thresholds (`avoid.d_stop`, `d_slow`,
  `d_repel`, `min_zones`) plus an emergency layer, and inter-drone avoidance from
  broadcast positions (`repulsive` or Buffered Voronoi Cells [Zhou 2017]). A
  give-way rule applies at the doorway.

### Scoring: `scoring.py` [booklet 3.4]
* Landed within 1 m with line of sight (no wall or pillar on the line).
* The 2.5 m fire rule.
* Comms x1.5 applied before reporting.
* Reporting: +1/+2/+3/+4 per drone fully inside the correct zone (max 3), −4 per drone
  in a wrong zone, total floored at 0. Drones on top of another drone do not count.
* Run time (the tie-breaker) is reported too. `tests/test_scoring.py` reproduces both
  worked examples in the booklet (22 and 18 points).
* `experiment.py` also reports **best-of-two**, E[max(S1, S2)], because the higher of
  the two runs counts.

---------------------------------------------------------------------------------------

## Calibration against the lab (`python -m safmc_sim calibrate`)

The logbook's autonomous rectangle (4 x 2.5 m, 0.5 m altitude, 0.3 m/s, 3 s corner
holds, takeoff 1.2 m / 3.7 m from the side surfaces) is rebuilt and scored as the
logbook does: landing error in the take-off frame.

| quantity | lab (drone 8) | simulator (20 flights) |
|---|---|---|
| PX4 landing error | 18, 31, 5.3 cm (+5 cm) | median 20 cm, p10-p90 9-32 cm |
| NanoSLAM landing error | 2.1, 1.7, 2.4, 6 cm | median 6.4 cm, p10-p90 3.7-9.6 cm |
| sequential ICP accepted | 55-65 % | 74 % |
| loop closures accepted | ~45-55 % | 70 % |

The simulator is slightly optimistic on ICP acceptance; real clutter such as legs,
people and furniture is not modelled. It is slightly pessimistic on NanoSLAM error.
The lab sample is only 4 flights. MCL, AMCL and ICP-to-map on the same course give
about 10 cm with an exact prior map.

## Main assumptions to measure and override
| parameter | default | why it matters |
|---|---|---|
| `drone.hover_endurance_s` | **480 s (assumed)** | Sets how long the swarm can search. With 8 min, all drones are down by ~490 s, so the 10-min limit never binds. **Measure hover time to your PX4 critical-battery level.** |
| `drone.radius` | 0.13 m | collisions, landing clearance, reporting-zone fit |
| `camera.pitch_deg` | 40° | the search footprint; it is narrow for top-facing tags |
| `arena.marker.*` | 20 cm tag on top of a 30 cm box | **you design these markers**: side tags are seen from much further away |
| `drone.placement_yaw_sigma_deg` | 2° | a 2° heading error is 0.5 m at 15 m; a placement jig helps |
| `odom.scale_mean` | +2 % | flow scale calibration (SENS_FLOW_SCALE) |
| `comms.wall_loss_db`, `ext_busy_frac`, `interference_dbm` | 4 dB, 10 %, −95 dBm | venue walls and 2.4 GHz congestion are unknown |
| `arena.perimeter_mode`, `pillar_gap_min` | as drawn, 1 m | booklet ambiguities |
| `arena.floor_poor_texture_frac` | 0 | venue floor and lighting (optical flow) |

## Limitations
* 2.5-D: flight is planar at one altitude band (the booklet caps it at 1.4 m). There
  is no downwash or ground-effect aerodynamics; take-off and landing are modelled as
  phases.
* The ESP32 compute budget is modelled only for NanoSLAM's pass time. AprilTag runs at
  the fixed `sim.camera_hz`, and MCL/AMCL particle counts are not limited by the MCU
  (the UREx review notes that particle filters are costly on microcontrollers).
* The radio MAC is an analytical approximation (per-tick airtime sharing plus
  collision probabilities), not a packet-level 802.11 simulator.
* Markers are perfectly decodable when the pixel and blur criteria are met: no
  lighting or glare model, and no false positives.

## Layout
```
safmc_sim/  config.py arena.py dynamics.py sensors.py mapping.py planning.py comms.py
            agent.py sim.py scoring.py replay.py experiment.py calibrate.py __main__.py
            loc/ base.py icp.py pgo.py nanoslam.py mcl.py others.py manhattan.py
configs/    example overrides (fast, submaps + heading snap, UWB anchors, PX4 params)
experiments/compare_localisation.py
tests/      scoring (booklet examples), components (arena rules, ICP, PGO, camera range), smoke (every option)
```

## References
* SAFMC 2027 Category Swarm Challenge Booklet v1.0, 21 Sep 2026.
* M. Guico, "Development of autonomous drone swarm for search-and-rescue mission in SAFMC 2027", UREx report, NUS, 2026.
* V. Niculescu et al., "NanoSLAM: Enabling Fully Onboard SLAM for Tiny Robots", IEEE Internet of Things J. 11(8), 2024.
* V. Niculescu et al., "Ultra-Lightweight Collaborative SLAM for Robot Swarms", IEEE Access 13, 2025.
* C. Friess et al., "Fully Onboard SLAM for Distributed Mapping With a Swarm of Nano-Drones", IEEE Internet of Things J. 11(20), 2024.
* A. Censi, "An ICP Variant Using a Point-to-Line Metric", ICRA 2008.
* G. Grisetti, R. Kümmerle, C. Stachniss, W. Burgard, "A Tutorial on Graph-Based SLAM", IEEE ITS Magazine 2(4), 2010.
* F. Dellaert, D. Fox, W. Burgard, S. Thrun, "Monte Carlo Localization for Mobile Robots", ICRA 1999.
* S. Thrun, W. Burgard, D. Fox, *Probabilistic Robotics*, MIT Press, 2005.
* D. Fox, "Adapting the Sample Size in Particle Filters Through KLD-Sampling", Int. J. Robotics Research 22(12), 2003.
* M. W. Mueller, M. Hamer, R. D'Andrea, "Fusing Ultra-Wideband Range Measurements with Accelerometers and Rate Gyroscopes for Quadrocopter State Estimation", ICRA 2015.
* M. Pourjabar et al., "Land & Localize: An Infrastructure-free and Scalable Nano-Drones Swarm with UWB-based Localization", DCOSS-IoT 2023.
* J. M. Coughlan, A. L. Yuille, "Manhattan World: Compass Direction from a Single Image by Bayesian Inference", ICCV 1999.
* J. Stückler, S. Behnke, "Orthogonal Wall Correction for Visual Motion Estimation", ICRA 2008.
* B. Peasley, S. Birchfield, A. Cunningham, F. Dellaert, "Accurate On-Line 3D Occupancy Grids Using Manhattan World Constraints", IROS 2012.
* W. Burgard, M. Moors, C. Stachniss, F. Schneider, "Coordinated Multi-Robot Exploration", IEEE T-RO 21(3), 2005.
* B. Yamauchi, "A Frontier-Based Approach for Autonomous Exploration", CIRA 1997.
* H. Choset, "Coverage of Known Spaces: The Boustrophedon Cellular Decomposition", Autonomous Robots 9, 2000.
* K. N. McGuire et al., "Minimal Navigation Solution for a Swarm of Tiny Flying Robots to Explore an Unknown Environment", Science Robotics 4(35), 2019.
* H.-L. Choi, L. Brunet, J. How, "Consensus-Based Decentralized Auctions for Robust Task Allocation", IEEE T-RO 25(4), 2009.
* L. Johnson, S. Ponda, H.-L. Choi, J. How, "Asynchronous Decentralized Task Allocation for Dynamic Environments", Infotech@Aerospace 2011.
* D. Zhou, Z. Wang, S. Bandyopadhyay, M. Schwager, "Fast, On-line Collision Avoidance for Dynamic Vehicles Using Buffered Voronoi Cells", IEEE RA-L 2(2), 2017.
* M. Faessler, A. Franchi, D. Scaramuzza, "Differential Flatness of Quadrotor Dynamics Subject to Rotor Drag", IEEE RA-L 3(2), 2018.
* COST Action 231 final report (multi-wall indoor model), European Commission, 1999; ITU-R P.1238 (indoor propagation).
* D. Eridani, A. F. Rochim, F. N. Cesara, "Comparative Performance Study of ESP-NOW, Wi-Fi, Bluetooth Protocols", iSemantic 2021.
* E. Olson, "AprilTag: A Robust and Flexible Visual Fiducial System", ICRA 2011.
* STMicroelectronics VL53L5CX datasheet DS13754; Espressif ESP32-S3 datasheet and ESP-NOW documentation; PX4 v1.15 parameter reference.
