# Changelog

## 0.7.0 (unreleased)

A real-arm transport and the data to compare the model with the arm. Nothing widens the envelope.

- `roarm_m3` preset (Waveshare RoArm-M3), bundled: primitive-shape MJCF from roarm-mcp 0.1.1, no download, no vendor
  meshes. Its 10 mm planning margin is a starting value, not yet measured on hardware.
- `mjguard serve CONFIG --roarm DEVICE --gripper-map JSON|stock` drives the real arm over USB serial
  (`pip install 'mjguard[roarm]'`); `--roarm fake` runs a protocol stand-in. The transport (`mjguard.roarm`) is ported
  from the serial transport in roarm-mcp's open PR #12, which has driven a real arm; this port has run only against
  the stand-in so far. It has: DTR/RTS asserted on open, port lock, non-blocking feedback, tracking watchdog
  that holds the measured pose, reopen once when the firmware goes silent, stepped claw close with contact detection.
  On start it reports the measured pose against the envelope and warns when torque looks off; it never moves on its own.
- `[[attachments]]`: collision boxes fixed to an arm body (custom gripper, camera), checked against the floor,
  obstacles and the arm like every other link.
- Motion results add `executed.joint_error_deg` (measured minus planned, per joint) and, when the transport reports
  them, `executed.servo_loads`.
- `mjguard records TRACE.jsonl [--summary] [--config CONFIG]`: decision records (`mjguard-decision-record/v1`), one per
  traced call: verdict, refusal source, whether it followed the previous suggestion, and the measured outcome. The
  summary counts refusals by source and code, suggestions followed and executed, and model-to-arm error statistics.
  `guard.SOURCES` maps every refusal code to its layer; a test keeps it complete.
- A target below the floor limit now suggests the point right above it at the lowest height that plans
  (`suggestion.kind = "raised"`), searched upward to the millimetre when parts below the tool point need more. Before, the
  suggestion was the farthest safe point on the straight line from the tool, which on the RoArm-M3 often did not exist
  (the tool cannot point down along that line). Other suggestions have `kind = "on_the_way"`.
- A joint that starts outside its planning range (an arm moved by hand with torque off: the author's RoArm-M3 read
  shoulder -92.4 deg against a +-88 deg plan range) may now move back toward the range, never farther out; the goal
  must be inside it. Before, every motion was refused, including the ones back into range.
- Fix: a claw-only move on the RoArm transport crawled at the minimum servo speed and reported `ok` before the jaws
  arrived (the speed and the settle check looked only at the arm joints). Found by a stand-in test before any
  hardware run.
- Fix: `state.moving` was true in refusals and in the final state of a finished motion (it reported the motion lock,
  held while planning). It is now true only while the transport runs waypoints.

## 0.6.0 (2026-11-29)

Self-collision gets a planning margin, like the floor and obstacles; this closes the known gap listed in 0.5.0.
Nothing widens the envelope.

- `limits.self_clearance_mm` (default 5; 0 turns it off): plans keep every pair of arm links that MuJoCo would collide
  (and each link and the robot's fixed base) at least this far apart. The pairs follow the existing contact rules:
  excluded and parent-child pairs (as MuJoCo filters them: a first link still counts against a base fixed to the world),
  pairs no arm joint moves relative to each other, and finger-to-finger pairs are skipped. New refusal code
  `SELF_CLEARANCE` with the two bodies, `gap_mm` and `limit_mm`, and zh-TW/en `message_human`. `get_limits` reports
  `self_clearance_mm`.
- Why: with only the contact check, plans could pass links a fraction of a millimetre apart and lag or sag closed the
  gap under physics. A random search with the margin off found fast folds that passed planning 0.6 to 4 mm from
  self-contact and ended in `ENVELOPE_BREACH` on SO-ARM101, SO-ARM100, YAM and the test arm. Largest shrink of the
  closest self gap, planned to measured, over 40 to 60 fast joint moves per arm (margin off; the industrial arms other
  than UR10e at 5 mm): 1 mm or less on SO-ARM100, the low-cost arm, PiPER and the other industrial arms, 3.2 mm on UR10e
  (one move in 40), 4.4 mm on YAM and 6.8 mm on SO-ARM101. So the default is 5 mm, and the YAM and SO-ARM101 presets set
  8 and 10 mm. With the preset margins, 40 such moves per physics preset gave no breach (closest measured gap 2.2 mm,
  UR10e); the search found no near-contact targets for the iiwa 14.
- Pairs already closer than the margin at rest (not touching) are allowed down to their rest gap less 2 mm and listed by
  `mjguard check` (`self_gaps_allowed_from_rest_pose`): two on the low-cost arm (its upper arm sits 0.9 mm from its
  base), two on YAM, one on SO-ARM101 and one on xArm7 at their preset margins. Every preset still passes its rest pose
  and its end-to-end test.
- An arm that starts inside the margin (sag, or a halt) may move, but no pair may get closer than it starts, each pair
  on its own, as with the floor and obstacles. An arm halted in self-contact can still back out: on the way out its
  links pass through the margin.
- The monitor is unchanged: contact stays the hard limit for self-collision. A measured self-gap limit would halt arms
  for the sag the margin budgets for, without making contact any less likely.
- Speed: distances come from `mj_geomDistance`, only for pairs whose bounding spheres are within the margin (MuJoCo
  contacts with a geom margin overstated a UR10e capsule-to-cylinder gap by 15 mm). Checking a path costs 0.01 to 0.02
  ms more per waypoint (+25 to 70% for `check_path`); a full plan is dominated by IK and did not get measurably slower
  on any of the 13 presets.
- Correction to 0.5.0: the Z1 preset is kinematic because Menagerie's Z1 servos chatter between their force limits on
  large moves (mujoco_menagerie#363), not because they cannot hold the arm against gravity (peak gravity torque is about
  15 N·m against 30-60 N·m limits). The preset comment now says so.

## 0.5.0 (2026-11-28)

Multi-step tasks: "pick the part and put it in the bin" is one preview and one approval. Nothing widens the envelope.

- `preview_sequence(steps, speed)` (Python and MCP): 1 to 10 steps of `move_to`, `move_joints`, `gripper`, `rest` or
  `go_to_pose`, each planned from the predicted end of the step before it (joints and gripper) by the same planner
  and checks as that tool alone. Returns one `plan_id`, a summary per step (with a shorter tool path) and `totals`;
  or a refusal for the first failing step (`details.step`, 0-based; `message_human` 「第 N 步：」; its suggestion,
  planned from that step's start, carries `step`). Malformed steps (unknown tool, a jog, a `preview` flag, missing or
  unknown arguments) are `BAD_TARGET`. A refused sequence stores nothing.
- `execute(plan_id)` runs a sequence once, within the TTL, refusing a latched stop and a stale step 0 like any plan.
  Before each later step the measured tool point must be within the config's `planning_margin_mm` (at least 0.5 mm)
  of where the previous step was planned to end, else `PLAN_STALE` with `off_mm` and `tolerance_mm`; then the step's
  waypoints are checked again from the measured arm (the gap to its first waypoint filled in, as `resume()` does).
  Why the margin: it is the tracking error each config already budgets for above the hard limits. Measured on every
  physics preset with a pick-and-place loop: all pass at speed 0.3; UR5e (12 mm vs 10 at speed 1.0) and Kinova Gen3
  (15 to 92 mm at 0.5 and above, it does not arrive) are refused. A per-joint tolerance was rejected: settle error
  per joint ranges 0.01° to 5° between arms.
- A refusal, breach, stop or pause halts the remaining steps; the result lists `sequence.completed`, `halted_at` and
  one record per step that ran. `pause()` keeps the remaining steps (`get_state().paused_motion.sequence`); `resume()`
  re-checks and continues them; `stop()` or a new motion discards them (`discarded_sequence_steps`).
- Events `sequence_started`, `step_started`, `step_finished`, `sequence_finished`; motion events carry `step` and
  `steps` during a sequence. A step refused mid-run publishes `refused` with its step.
- The motion tools and sequence steps now share one planner per tool.
- Fix: a motion reported `ok: true` even when the arm never arrived. On Kinova Gen3 under physics a `move_to` came
  back `ok: true` 70 to 190 mm from its target. The envelope held (the monitor checks clearance and contacts), but
  `ok` must mean "got there": a motion whose tool point settles farther than `limits.arrival_tolerance_mm` (default:
  the planning margin, at least 5 mm) from the planned end now reports `TARGET_MISSED`, and a sequence halts there.
- Simulator: servos settle until the arm is still (at most 2 s) instead of a fixed 0.3 s, which had hidden slow
  arrivals and an oscillating Z1. `[arm] gravity_compensation` (on for UR5e, UR10e, Panda, FR3, iiwa 14, Gen3, xArm7)
  simulates the arm controller cancelling gravity, as those arms do; hobby servos keep their sag. Gen3 now arrives
  within about 1 mm where it was 70 to 80 mm off. The Z1 preset is simulated kinematically: Menagerie's Z1 servos
  cannot lift the arm back against gravity and its torque controller is not modelled.
- An arm the monitor halted while touching itself or the floor could not move at all, not even away. A plan that
  starts in contact may now move as long as no start contact gets deeper and no new one appears; contacts with a
  configured obstacle are never tolerated. The monitor applies the same rule.
- Known gap: self-collision has no planning margin yet (only penetration is checked), so under physics lag an arm can
  brush its own links and be halted by the monitor (`ENVELOPE_BREACH`), as the Z1 did on a straight-line descent.

## 0.4.2 (2026-11-27)

- `stop(latch=...)`: latching is chosen per call, so one UI can have a plain stop button and a latching e-stop.
  `--latch-stop` / `[ui] latch_stop` now only set the default. Found by the console's end-to-end test: with 0.4.1's
  server-wide latch, the plain stop button also latched and refused every later motion.

## 0.4.1 (2026-11-27)

Found while wiring a real UI (a web console) to 0.4.0:

- `discard(plan_id)`: a rejected preview can no longer run. Before, rejecting in the UI left the plan executable for
  60 s.
- `--latch-stop` / `[ui] latch_stop`: `stop()` latches; every motion, `execute` and `resume` is refused with
  `STOP_LATCHED` until `release_stop()`. Previews still work. `get_state` shows `stop_latched`. Off by default.
- A stop while idle now publishes a `stopped` event, so every client sees an e-stop pressed elsewhere.
- SSE ids are `BOOT:SEQ`. After a server restart `seq` starts at 1 again; an id from an earlier run now replays from
  the start instead of hiding every new event.
- zh-TW obstacle message: a space only between Chinese and a Latin name (「會太靠近 bin」, 「會太靠近零件盒」).
- Pose names: any script's letters are accepted (as before); the message and docs now say so.

## 0.4.0 (2026-11-26)

Human-robot interaction: a UI, phone app or voice front end can sit on top of mjguard. Everything below goes through
the same plan, check, follow and monitor path; nothing widens the envelope.

- Preview, then confirm: `preview=true` on every motion tool returns a checked plan (`plan_id`, duration, clearance,
  obstacle gap, start and end tool pose, a downsampled tool path) without moving. `execute(plan_id)` runs it once,
  within 60 s, if the measured arm is still at its start, after checking the waypoints again from the measured arm.
  New codes `PLAN_UNKNOWN`, `PLAN_USED`, `PLAN_EXPIRED`, `PLAN_STALE`. `--require-confirmation` / `[ui]
  require_confirmation` makes every motion tool preview only.
- Jog: `jog(dx, dy, dz)` (straight line, at most 50 mm) and `jog_joint(joint, delta)` (at most 10° or 10 mm).
- Named poses: `save_pose`, `go_to_pose` (gripper only with `include_gripper=true`), `list_poses`, `delete_pose`,
  `--poses FILE`. A stored pose is only a target, checked against the envelope in force when you go there.
  `POSE_UNKNOWN`.
- Pause and resume: `pause()` keeps the remaining waypoints, `resume()` re-checks from the measured arm and continues
  or refuses and stays paused (`PAUSED`, `NOTHING_TO_RESUME`); `stop()` discards a paused motion.
- Events: an in-process bus (`motion_started`, `progress`, `motion_finished`, `refused`, `stopped`, `paused`,
  `resumed`, `breach`, `pose_saved`, `pose_deleted`), `mjguard://events/latest`, and `GET /events` server-sent
  events over HTTP, with the MCP endpoint's Host/Origin checks.
- `message_human` on every refusal and a `human` sentence on suggestions, in `--lang en` or `zh-TW` (`[ui] lang`).
- Refusal details carry `limit_mm` for clearance refusals; suggestions carry `fraction`.
- Callback subscribers run on their own thread, so a slow or failing callback can never delay a stop or a breach
  halt (test: a callback that sleeps 1 s per event does not slow a stop). `events.flush()` waits for them.
- A new motion that replaces a paused one says so: `discarded_paused_motion: true` in its result.
- Confirmation and pause are protocol steps, not authorization: any client of the server can call `execute` or
  `resume`. Put authentication in front of the server if people and agents share it.

## 0.3.2 (2026-11-25)

- Fix (safety): the obstacle gap was enforced only at plan time. Under physics the Z1 settled 2.7 mm from a box with
  `ok: true` and the iiwa touched it. `obstacle_clearance_mm` is now a hard limit the monitor enforces on the
  measured arm; plans keep it plus `planning_margin_mm`. Results report `executed.min_obstacle_gap_mm`.
- An arm that starts below a hard limit (after a halt) may move, but not closer; the monitor allows that and nothing
  else. Contacts are never relaxed.
- Physics test: four arms, three approach cycles beside a box, measured gap checked each time.

## 0.3.1 (2026-11-25)

- Fix: an arm that settled inside the planning margin (servo sag after a move planned right at the margin) could not
  move at all, not even away. A plan that starts inside the margin may now move as long as no waypoint gets closer
  than the start; the hard limit and contacts are never relaxed. Found while recording the demo; regression test
  fails without the fix.
- README demo: parts bin as an obstacle, straight-line descent and grasp.
- docs/why-below-the-model.md.

## 0.3.0 (2026-11-25)

- Obstacles: boxes, cylinders and spheres in the config are added to the model; plans keep `obstacle_clearance_mm`
  from them (`OBSTACLE_CLEARANCE`), touching one is a `COLLISION`, and touching one at rest is never allowed.
- Straight-line moves: `move_to(..., path="line")`, sampled every 5 mm, IK solved point to point; singularities and
  reach limits along the line are refused. Suggestions carry the `path` they were checked with.
- Grippers for SO-ARM100, SO-ARM101, low-cost arm, PiPER and YAM; CI opens and closes each under physics.
- Finger-to-finger contact is not a collision; fingers against the arm, table and obstacles still are.

## 0.2.0 (2026-11-25)

- Eleven more Menagerie presets: SO-ARM100, SO-ARM101, low-cost robot arm, PiPER, YAM, Z1, xArm7, Gen3, iiwa 14, FR3,
  UR10e. CI runs all thirteen end to end under physics.
- Contacts present in the rest pose are allowed up to their rest depth (+2 mm) and listed by `mjguard check`.
- Contacts between bodies moved by exactly the same commanded joints are not counted as motion collisions.
- Presets use a 20 mm hard clearance limit with a per-robot planning margin sized to the simulated tracking error.

## 0.1.0 (2026-11-25)

- Guard for any MuJoCo-modelled arm from a small TOML config: joint limits with margin, MuJoCo contacts, floor
  clearance of every moving collision geom (meshes included), optional workspace box, IK convergence check.
- Refusals with reason codes and a checked-safe suggestion that re-plans deterministically.
- Floor clearance has a hard limit and a planning margin (10 mm by default); the monitor halts on the measured arm,
  during the motion and after the servos settle. Pinned by a physics test on UR5e and Panda.
- Executor: one motion at a time, software stop, runtime monitor on measured joints, fault refusals, trace.
- Suggestions carry the `tool_down` they were checked with.
- Config loading never writes to stdout (the Menagerie downloader prints), so stdio stays a clean protocol.
- MuJoCo simulator transport: physics with the model's own position servos, or kinematic.
- MCP server (`mjguard serve`) and config checker (`mjguard check`).
- Presets: UR5e and Franka Panda from MuJoCo Menagerie, downloaded on first use.
