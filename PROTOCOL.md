# RoboLudus evaluation protocol 2.2 · English

The main condition is `P1` under `roboludus-eval-2.2-en-grocery-2`. Each of six deployments runs one independent episode per task, for 120 primary episodes. Use the first valid completion for each deployment, task, opening and condition.

## Setup

Use Isaac Sim 5.1.0.0, RoboDojo commit `c639beb77097bdc15ac7553260c338bedf450802` and a 0.004 s physics step. Lock the simulator source, dependencies, cameras, controller, physical parameters, assets and initialization for the batch. Record GPU, driver, concurrency and memory failures. Keep rendering and physics settings identical across hardware.

Use the [frozen scenes](configs/p1/manifest.json). The manifest SHA-256 is `a60c57be440f14cfa5c8d7c33a1259b23eb1dccdd0f751fc55ab94a19dfe4a7a`. Verify task, seed, raw file and layout digests. For the layout digest, remove only `parameters.seed` from a copy, serialize with `json.dumps(scene, sort_keys=True, allow_nan=False, separators=(',', ':'))` and hash the UTF-8 bytes with SHA-256. Check placement and stability after initialization.

## Tasks

Tasks 01–12 test physical action sequences. Tasks 13–20 form the decision clock group. Deadlines count physics steps. A dash means no extra deadline. Continuous rendering affects recording only. Each replay shows one head-camera frame per observation at a playback speed independent of simulation time.

| ID | Task | Command ID | Seed | Deadline | Rendering |
|---|---|---|---:|---:|---|
| 01 | [Tower building](media/tower/demo.mp4) | `tower` | 1001 | — | on demand |
| 02 | [Cantilever](media/cantilever/demo.mp4) | `cantilever` | 1001 | — | on demand |
| 03 | [Block extraction](media/jenga/demo.mp4) | `jenga` | 1001 | — | on demand |
| 04 | [Rod removal](media/rods/demo.mp4) | `rods` | 1001 | — | continuous |
| 05 | [Rocker loading](media/rocker/demo.mp4) | `rocker` | 1001 | — | on demand |
| 06 | [Table cleaning](media/wipe/demo.mp4) | `wipe` | 1001 | — | continuous |
| 07 | [Grocery packing](media/grocery/demo.mp4) | `grocery` | 1001 | — | on demand |
| 08 | [Sweeping](media/sweep/demo.mp4) | `sweep` | 1001 | — | on demand |
| 09 | [Leg replacement](media/pedestal/demo.mp4) | `pedestal` | 1001 | — | on demand |
| 10 | [Roller transport](media/rollers/demo.mp4) | `rollers` | 1001 | — | on demand |
| 11 | [Domino repair](media/domino/demo.mp4) | `domino` | 1001 | 70000 | on demand |
| 12 | [Tabletop curling](media/curling/demo.mp4) | `curling` | 1002 | 30000 | continuous |
| 13 | [Selective catching](media/catch/demo.mp4) | `catch` | 1001 | 35000 | on demand |
| 14 | [Train loading](media/train/demo.mp4) | `train` | 1001 | 35000 | on demand |
| 15 | [Goalkeeping](media/goalkeeper/demo.mp4) | `goalkeeper` | 1002 | 10000 | on demand |
| 16 | [Spoon carry](media/carry/demo.mp4) | `carry` | 1001 | 12500 | on demand |
| 17 | [Slider tracking](media/push/demo.mp4) | `push` | 1001 | 12500 | continuous |
| 18 | [Mirror tracking](media/mirror/demo.mp4) | `mirror` | 1001 | 4500 | on demand |
| 19 | [Water levels](media/bins/demo.mp4) | `bins` | 1001 | 4500 | on demand |
| 20 | [Pendulum sync](media/pendulums/demo.mp4) | `pendulums` | 1001 | 4500 | on demand |

## Model input

Start a fresh session for each episode. Give no demonstrations, practice, notes, external search or planning assistance. Keep the evaluator separate from the model. Use the [frozen eight-line system prompt and task text](agentbenchmark/p1_inputs.json) verbatim. The first user turn contains the initial observation without an extra instruction. The prompt SHA-256 is `812a34f764ef020d1c0fe36e8a0ac6a25a625947c701d059be70dda8ff0ec084`.

Send three synchronized, unmarked 640 × 480 RGB images in order from `cam_head`, `cam_left_wrist` and `cam_right_wrist`. Keep the original pixels. Include joints, grippers, tool poses, control templates, calibration, physics step, action feedback and public rules in `calibration.task`. Exclude seeds, ground truth, contacts, hidden parameters, future events and live scores.

Retain every public action, text observation, recall label and error within the episode. Only recalled historical images accompany the three current images. Compare the first public input field by field and image by image across deployments. After actions diverge, apply the same observation rules.

## Actions and budgets

Accept one request per reply. The only tool is `robot` with a `request` argument. JSON deployments emit that argument directly. Use the same [action schema](agentbenchmark/policy_prompt.py) and validation for both. Never add hints or retry a failed action.

| Event | Interactions used | Recalls used |
|---|---:|---:|
| Initial or attached observation | 0 | 0 |
| Action, ordinary observation, submission or invalid request | 1 | 0 |
| Successful image recall | 0 | 1 |
| Service interruption before a complete reply | 0 | 0 |

Start with 100 interactions and six recalls. Observation IDs start at zero and increment once per charged interaction. The controller reports both limits and balances on every turn. Release, withdrawal and submission consume budget. Planning and execution failures count. Stop at submission, exhaustion or the deadline. Allow at most 106 normal calls.

- `move` uses world coordinates in meters and quaternions in w, x, y, z order. Gripper opening ranges from 0 closed to 1 open. `act` uses the two-arm template. `wait` uses physics steps.
- Tasks 13 and 15 allow one `start`. A submission requires a nonempty reason. Early submission on task 17 is invalid. Its observation period after decisions earns no credit.
- For task 11, trigger only the first domino after decisions end. For tasks 18–20, use a fixed 18 s denominator. Unused time earns zero.

A recall uses exactly `{"op":"observe","history_step":0,"camera":"cam_head"}`. Check format, quota, integer observation ID and archived camera in that order. A valid recall adds one labeled image without advancing physics or creating an observation. Invalid requests return `executed=false`, both budgets and balances, and one of `invalid_request`, `history_recall_budget_exhausted`, `invalid_history_step` or `invalid_camera`. After six opening recalls, a seventh leaves 99 interactions and zero recalls. Preserve native planning, tracking and collision feedback.

## Deployment settings

Use high reasoning effort. Preserve public history explicitly. Never request or resend encrypted reasoning. Receiving such a block is allowed. Exclude it from all subsequent requests. Disable automatic summaries, truncation, role changes and cross-episode cache injection.

| Deployments | API and settings | History |
|---|---|---|
| GPT-6.1 Terra, GPT-6.2 Sol, GPT-6.2 Astra, GPT-6.3 Astra | Responses, high effort, `context=all_turns`, streaming, `store=false`, `tools=[]`, one JSON object | Exclude reasoning items, item references, conversation handles and previous response IDs. |
| Claude Opus 5.5 | Messages, high effort, `standard_only`, 8,192 output tokens, no streaming or parallel tools | Preserve tool exchanges and permitted unencrypted blocks. Record actual thinking settings and block types. |
| DeepSeek V4.1 Flash | Chat Completions, thinking enabled, high effort, no streaming, one tool | Preserve assistant messages, permitted unencrypted `reasoning_content`, calls and matching results. Count resubmitted fields. |

Record requested and returned models, service route, tier, sampling settings, output limit, cache and context policy. Leave unspecified parameters unset and record that choice. Use one configuration across tasks. Check first, second and long-history turns offline. Verify service capabilities against actual receipts or authorized tests. Mark unknown capabilities as unverified. Report incompatible deployments and context limits separately. Compare versions only when their actual history policies match.

Audit received and transmitted fields separately. Flag encrypted history requests, retransmission or missing public history. Publish counts, usage and digests only. Keep keys, session credentials, raw reasoning and unsanitized payloads private.

## Timing and controls

For P1, the clock is `paused` and every receipt has `applied_steps=0`. Measure monotonic time from dispatch through the complete response or final stream event. Exclude scheduling, initialization, archiving and scoring.

Register controls in advance, vary only the named factor and report separately.

- **Decision clock.** Pair paused runs with divisors 1, 5, 10 and 20 on tasks with deadlines. For cumulative API time T in ns, advance only the increment in `ceil(T / (4_000_000 × divisor))`. Hold the control target during waits. Include recalls and errors. Discard late actions at the deadline.
- **Repeated attempts.** Run three episodes in one session. Reset the same opening and both budgets. Retain permitted history across episodes. Recall IDs stay local.
- **Memory and practice.** Register parent episodes, seeds, context resets, notes, frames and trajectories. Use only material previously visible to that model. Record provenance and quantity.
- **Friction.** Use independent three-episode curling sessions with multipliers (0.5, 0.5, 0.5), (2, 2, 2), (1, 0.5, 0.5) and (1, 2, 2). Keep multipliers hidden.
- **Multiple seeds.** Freeze shared scenes, keep paired differences, average within each task and then across tasks.
- **Offline evaluations.** Use matched blind inputs, cutoffs, ground truth and errors for predictions. Use identical traces for scorer comparisons and specify both functions and sample scope. Exclude demonstrations, manual tuning and hardware checks from autonomous results.

## Scoring and verification

Complete the task-specific observation period. Keep valid zero scores, early exits and exhausted budgets. Leave missing or unverified episodes unscored. Record interruptions separately. Resume only with intact state and proof of single execution. Otherwise preserve the failed attempt and start a new numbered attempt with the same frozen configuration and fresh context. Changes to physics, prompts, criteria or adapter semantics require a distinct version and new matched runs.

Use the [frozen scoring functions](configs/p1/reference/score_revised.py) with SHA-256 `e5d5d916458e170edfc3f1429126b96f08db22e9f2f205ca0509e7e4d943741e`. The [scoring command](scripts/score_p1.py) extracts measurements for tasks 01, 05, 06, 09 and 16 directly through the reference scorer and uses [measurement functions](agentbenchmark/measurements.py) for the other tasks. Retain the raw measurements. Apply `score_observations` to each task and round half up to two decimals. Sum the 20 scores and divide by 20 for the mean. Report both group means. For partial sets, give coverage, task IDs and subset mean only. Pair only verified matching openings.

### Grocery packing

Use the folded bag and the corresponding score sheet for task 07. Keep episodes from different revisions of this layout or score separate. Measure from the recorded motion and contacts. The order of placement is up to the robot.

Scoring revision **indirect-opening-supported-stack-v1** uses the same scene, public observations, weights and spreadsheet inputs. Keep the revision with each scorecard. Recompute old scores from the original poses and contact events before comparing revisions.

* **Preparation S (B49)** earns 2 units for a verified opening sustained at 10 cm or more for 0.5 seconds, or for a verified entry. A brief verified opening or pickup earns 1 unit. Otherwise use 0.
* **Intact entries E (B47)** counts each intact item once. For ordinary entry the center crosses the rim from above and the item either fits completely inside or stays centered inside without hand or table support for 0.2 seconds. A supported top layer can also qualify as described below. The progress check allows 4 mm of incidental paper contact. Passing through walls or the bottom does not count.
* **Retention and lift R (B48)** sums $r_i(1+l_i)$ over those entries. Require release and at most 1 cm of motion relative to the bag over the final 0.5 seconds. For ordinary retention the center must remain inside. Use $r_i=\min(1,\max(0,4f_i-2))$ for the minimum enclosed volume fraction $f_i$ in that window. The supported placement rule below can also establish full retention. The lift fraction $l_i$ is the best 0.5-second average of the bag bottom height divided by 7 cm, clipped to [0, 1]. Count only samples with a two-finger rim pinch, no hand support of the load and tilt within 20 degrees. Give missing samples zero weight in the sum and keep the full window as denominator.

**Opening with a parcel.** The 43 mm opening threshold can be crossed by a fingertip stroke or by a parcel the robot has picked up. For the latter require a measured parcel-to-paper impulse within 0.35 seconds of robot contact. The opening must expand at impact or on the following sample and cross the threshold within 0.15 seconds, without closing more than 0.1 mm from its peak. A later touch on an open bag does not qualify. If the opening parcel was entirely above the rim within the preceding 0.35 seconds, track its descent through the opening even if its lower edge has already reached the rim. The contact alone earns no item points.

**Supported top layer.** A parcel placed through the top can straddle the rim even when its center stays above it. Award entry and full retention if at least 40% of its volume remains inside throughout the final 0.5 seconds, it passes the same release and stability checks, and signed vertical impulses in that window establish support from the bag, directly or through released contents. Reject external support. This test applies to every item, including a centered but protruding parcel. Retain the measured volume in the evidence. Lift credit still requires a measured lift. A broken carton still earns zero.

For lift credit, both pads of a rim grip must exert a measured impulse. A fingertip touching the outside of the paper may sit below the top of a parcel. Direct hand contact with any parcel invalidates that sample. For each candidate window, sum signed vertical contact impulses on each eligible parcel over the counted samples. Require positive net upward contact impulse and a support path from the bag floor or paper, possibly through other eligible parcels. External support cannot earn lift credit.

The score is $5S+6(E+R)$ out of 100. One intact item resting inside earns 22 points including the opening. Two earn 34. Full lifts bring those scores to 28 and 46. A lost item keeps its entry credit. A broken egg carton earns zero for that carton alone. The native whole-item count and one-second final lift remain separate completion checks.

**Mirror tracking.** Use the fixed pivot and 18.7 cm side grip. After the robot adjusts the mirror, the [scorer](agentbenchmark/regulation.py) continues after release. A spot within radius R = 2.4 cm earns full credit. An on-screen spot at distance R < d < 8R earns `0.60 × (8R − d) / (7R)`. Other frames earn zero. Divide weighted seconds by 18 and multiply by 100.

Freeze a batch manifest and write `protocol_manifest.json` per attempt. Include deployment, condition, task, seed, slot, attempt, parent, Git revision, source and asset hashes, runtime, initial state, calibration, timing, prompt and action hashes, history settings, actual receipts, usage, termination, audit and scoring evidence. Mark unavailable usage as unknown.

Before running, verify this protocol, the scenes, the prompts and adapter parity. Test invalid actions, the seventh recall, the final interaction, timeouts and encrypted history removal. Before reporting, reconcile every request, image, reply, budget, action, feedback and physics step. Check file sizes and SHA-256 digests, terminal evidence and score reproduction. Report deployment differences, valid counts, reasons for missing data and interruptions.
