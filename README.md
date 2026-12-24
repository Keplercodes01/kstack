# kstack: Robotics as Code

> **Read this first.** Don't judge kstack by how well today's models do in it. Putting Opus 3 in Claude Code would not have made good software. The harness wasn't what was missing; the model was, and models grew into the harness through training. Today's models have never been trained to drive a body: they work it out in context from the instructions, and that only goes so far. The goal is a harness good enough that it stops being the bottleneck, so that what's left is RL and compute. When a run fails, the question is whether the harness or the model fell short, and the harness keeps improving until the answer is always the model.

An LLM controls a humanoid robot the way it writes code. It predicts joint angles as text, writes them into a motion file, and the robot follows that file. There is no vision-language-action model and no menu of actions like `pick` or `place` in between: the model drives the joints directly.

The bet is the **scaling hypothesis**. General models can already do some of this without training, and it should get better with model capability and training, the way coding agents did. kstack is the harness that tests it, so it stays thin and holds no model-specific logic.

## Install

In the Terminal, once:

1. Install [uv](https://docs.astral.sh/uv/), which installs kstack and the Python it needs, then open a new Terminal window:

   ```
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Install kstack:

   ```
   uv tool install git+https://github.com/Keplercodes01/kstack
   ```

3. Install at least one agent and sign in with your own subscription. kstack offers the models of every agent it finds:

   | Agent | Models | Install, then sign in |
   |---|---|---|
   | [Claude Code](https://claude.com/claude-code) | Claude (Opus, Sonnet, Haiku, Fable) | `curl -fsSL https://claude.ai/install.sh \| bash`, then `claude` |
   | [Codex](https://github.com/openai/codex) | GPT, with a ChatGPT plan | `npm i -g @openai/codex`, then `codex login` |
   | [Antigravity](https://antigravity.google/docs/getting-started/) | Gemini, with a Google account | `curl -fsSL https://antigravity.google/cli/install.sh \| bash`, then `agy login` |

4. Run `kstack`. The world starts and the [console](#console) opens in your browser.

On a Mac, that first run also adds kstack to your Applications folder. From then on, open it like any other app, from Launchpad, Spotlight or the Dock; quitting it stops the world.

kstack starts right away and looks for a newer release every time you open the page; if there is one, a popup asks whether to update. Nothing is downloaded unless you say yes, which ends the world that is running. If you say no, it asks again the next time you open the page. `kstack --auto-update off` stops it asking, for the app too, and `on` turns that back on; to update by hand, run `uv tool install --reinstall git+https://github.com/Keplercodes01/kstack`. `uv tool uninstall kstack` removes it; then drag kstack from Applications to the Bin.

## How it works

- **Body.** A humanoid simulated in MuJoCo, picked with `--robot` and `--hands` or from the console's dropdowns:

  | `--robot` | `--hands` (the first is the default) | Joints (full body) |
  |---|---|---|
  | `h2_plus`: Unitree H2 Plus, 1.8 m (default) | `sharpa`: Sharpa Wave, five fingers | 75 |
  | `h2`: Unitree H2, 1.8 m | `rigid`: no moving fingers | 31 |
  | `g1`: Unitree G1, 1.3 m, no neck | `dex3`: Dex3, three fingers; `dex1`: Dex1 gripper; `rigid`: no moving fingers | 43, 33, 29 |

  The maker's URDF is loaded untouched and edited in memory. Each joint gets a motor: torque = stiffness × (target − angle) − damping × speed + torque, capped at what a real electric motor can give at that speed (the rated torque at rest, none at the URDF's top speed). `--body upper` (the default) pins the pelvis and freezes the legs; `--body full` stands on its own and can fall. Nothing outside `kstack/robots.py` knows which robot it is, so adding one means putting its files in `models/` and describing it there: its key links, its face and its hands.
- **The world never stops.** It runs in real time at 1× from the moment it starts, while the agent thinks, writes and looks. A real robot doesn't pause for its brain, so this one doesn't either.
- **The motion file.** The agent edits `motion.traj` with its normal file tools. Saving puts it into effect within about 0.2 s, while the robot moves:

  ```
  @ 12.0 right_shoulder_pitch -30 right_elbow 45
  @ 12.8 right_shoulder_pitch -90 right_elbow.stiffness 0 right_elbow.torque 5 say "this one?"
  @
  +0.8 right_shoulder_pitch -30
  +0.5 right_elbow 45
  ```

  Absolute times in seconds, or `+` seconds after the row before. A bare `@` starts a motion as soon as it can: right after the rows before it, or the moment the save lands if those have passed. Only the channels that change are listed, with straight lines between rows. A joint's name sets its target angle in degrees; `.stiffness`, `.damping` and `.torque` drive its motor. `say "<words>"` speaks them aloud when the row's time comes, in macOS's Daniel voice (the console's VOICE dropdown picks another English voice, or Off), and the agent's feedback notes what it said. Rows whose time has passed are skipped. Nothing is refused that a body would handle itself: a fast move is made as fast as the motors allow, the motor's aim stops at a joint's limit, as a real robot's controller does, and a motor's output is clipped to its rated torque. Only stiffness and damping are checked, against the range known to be stable; a file outside it is not taken, and the previous plan keeps playing.
- **Time and the agent's turn.** The agent looks, thinks, then writes, and only then does its save land:

  ```
  look ──► think ──► write ──► save lands, @ is filled in, robot moves
  ```

  Thinking and writing can take 5–30 s, and the agent can't know how long beforehand. So it starts a new motion with a bare `@`, the world fills in the time when the save lands, and no row is lost. The file itself is never touched; a note in the feedback says `@ is 15.3 s`, so everything still shares one clock. Once begun, a `@` keeps its time through later saves for as long as the row after it is unchanged. When a moment matters, the agent reads `clock()` and gives the time itself; a row that has passed by the time its save lands is skipped. Rows it doesn't change keep their times, so an edit never interrupts the motion still playing.
- **Feedback is raw.** Every 0.1 s the world records what each motor was aiming for (`plan`) and where each joint really was (`real`), plus touch on patches of skin covering the whole body (39 on the H2 Plus), each as a pressing and a shear force (fingertips and finger bases, palms, heels, toes, head, chest, back, pelvis, upper arms, forearms, thighs, shins), which way gravity pulls in the pelvis, torso, head, palms and feet, and, for the full body, the pelvis tilt and height. Both cameras take a frame every 0.25 s:

  ```
  @ 12.1 plan right_elbow 30.0
  @ 12.1 real right_elbow 29.6 touch_right_index_tip 1.2 shear_right_index_tip 0.4
  ```

  Nothing is compared, flagged or scored for the agent. It reads the gap between plan and real, and the pictures, and works out what went wrong itself.
- **Senses.** The agent sees through two cameras: one in the face, at eye height, which turns with the neck (or, on a robot without one, the waist), and an outside third-person camera that follows the robot from the front left and above, so it can see its whole body in the world. It picks one per look and switches as it likes, and can zoom the outside camera in (1× to 3×) until it changes it again. The head camera has no zoom: to see something more closely, it moves its body. It knows its body from a plain-text description: every link, joint axis, limit, mass and motor.

The agent's job is to predict the whole task roughly, then keep editing the rows still to come as feedback arrives. Its guide asks it to move the moment it is asked, to start every new motion with a bare `@`, writing neither extremely long sequences nor extremely short ones, rather than padding the plan into the future, to change course at once instead of waiting out an old plan, to keep looking instead of sleeping, to end every plan in a pose that is safe to hold, to stay with a long task instead of signing off, and never to give up: it has no choice but to try.

## Tools

The agent reaches the robot only through an MCP server over HTTP:

| Tool | Does |
|---|---|
| `instructions()` | Read first. A short plain-English guide: the rules, how to work, the motion file format and the feedback |
| `body()` | The body as reference: every link, joint, limit and motor, the hands, touch patches and camera |
| `clock()` | The current sim time, nothing else. The agent thinks while the world runs, so the "now" of its last look is stale by the time it writes; when something must happen at an exact moment, it reads the clock right before writing |
| `look(since=None, command="", fingers=False, camera="head", zoom=None)` | Everything that happened after sim time `since`, or only the current moment without it. Returns at once with plan and real lines, touch, notes on saved files and up to 6 frames from the chosen camera, `head` or `outside`. `zoom` (1 to 3) zooms the outside camera from its next frame until changed |
| `watch(on=True, camera="head")` | Watch mode, in the console with Claude Code. The agent calls it once it is done writing and ends its turn; plan and real lines, touch and the latest picture then reach it by themselves, one glimpse each time its turn ends, so its brain stays on while the body moves. Saving the motion file ends the watch, and it calls `watch()` again |

`look` keeps no state between calls, so any number of agents can watch one robot; the outside camera's zoom is the one exception, kept by the world for all of them.

## Console

![The kstack console: the agent's conversation on the left, the live world on the right](docs/console.png)

The easiest way to drive the robot (see [Install](#install)). `kstack`, or the kstack app on a Mac, starts the world and opens a page in your browser, where you prompt the agent and watch it work:

```
kstack [--scene plain|grab|steps|primary|<scene.xml>] [--robot h2_plus|h2|g1] [--hands <name>] [--body upper|full] [--host 0.0.0.0]
```

In a clone, `.venv/bin/python -m console` does the same, without making the app.

The world starts at once and never pauses. Each request goes to the same agent conversation, so the robot and the agent both remember what came before. The agent runs in `~/dev/kstack-agents/console/`, outside this repository, with the robot's tools plus reading and editing files in that folder and no shell, as in the benchmark.

- Pick the world, the robot, its body and its hands at the top of the page. Each change starts a new world, and the suggested requests fit the world you picked.
- Pick the model and effort for each request. Switching keeps the conversation, unless the new model runs in another CLI: then a new conversation starts, in the same world.
- The page shows a camera that follows the robot, next to what the agent says, thinks and does: its looks with the pictures it saw, and its edits to the motion file. The − and + buttons on the picture zoom that camera; they change nothing the agent sees.
- Stop interrupts the agent; the world runs on. New world is the only reset. Ctrl-C in the terminal quits.
- `--host 0.0.0.0` lets others on your network open the page. Anyone who can open it can also send requests, on your login. Open it by this computer's address or name: requests from other websites are refused.

## Running it

Requires Python 3.11+. On macOS the viewer needs `mjpython`, which comes with MuJoCo. Run everything from the repository root.

```
python3 -m venv .venv && .venv/bin/pip install "mujoco>=4.0" "mcp>=2.0" pillow
.venv/bin/mjpython -m kstack serve --workspace ~/dev/kstack-agents/claude-code \
    [--scene plain|grab|steps|primary|<scene.xml>] [--robot h2_plus|h2|g1] [--hands <name>] [--body upper|full] \
    [--rollouts DIR] [--headless]
```

Then point an agent at `http://127.0.0.1:8765/mcp` from its own folder, outside this repository, so it can't read or edit the harness. For Claude Code, put this in that folder's `.mcp.json`:

```json
{ "mcpServers": { "robot": { "type": "http", "url": "http://127.0.0.1:8765/mcp" } } }
```

and run `claude` there. Turn on auto-accept for edits: the world keeps moving while a save waits for approval.

Codex and Antigravity connect the same way. For Codex, add the server once with `codex mcp add robot --url http://127.0.0.1:8765/mcp`; for Antigravity, put this in the folder's `.agents/mcp_config.json` and run `agy --mode accept-edits`:

```json
{ "mcpServers": { "robot": { "serverUrl": "http://127.0.0.1:8765/mcp" } } }
```

Either way, let it edit files without asking, for the same reason. Started by hand, every CLI keeps its shell and its other tools; the console and the benchmark take those away.

Other commands:

- `.venv/bin/mjpython -m kstack play examples/wave.traj` plays a motion file by hand.
- `.venv/bin/python -m unittest discover tests` runs the tests.

In the viewer, double-click an object to select it, then hold Ctrl and drag with the right mouse button to pull it.

**Worlds.** Four come with kstack, each for testing something the others don't. Pick one with `--scene <name>` or from the console's WORLD dropdown:

| `--scene` | What's in it | What it tests |
|---|---|---|
| `plain` | A flat floor with lines at 1, 2 and 3 m and three coloured circles | Standing, squatting, turning, walking |
| `grab` | A table within reach: a can, two cubes, a ball and a bowl | The hands, without a walk first; works with the upper body |
| `steps` | A 10 cm step, a staircase and a 10° ramp | Balance and placing the feet |
| `primary` (the Room; the console's default) | A table, a shelf, a platform, a football and a goal, a stool, and blocks to stack, a short walk away in each direction | Everything together |

`--scene` also takes any plain MuJoCo XML file in world coordinates. Every free body in it becomes a tracked object, never shown to the agent. Without a scene, `serve` and `play` give an empty floor.

**Rollouts** are off unless you pass `--rollouts DIR`. Then each run is recorded as it happens: commands, every plan and real reading, every saved version of the motion file, the camera frames, and the true object poses. That is about 11 MB per 100 s, mostly frames.

## Code

| File | What it holds |
|---|---|
| `kstack/robots.py` | The robots and their hands: what can't be worked out from their URDFs |
| `kstack/body.py` | Loads any of them and builds either body form: motors, touch, gravity, cameras |
| `kstack/motion.py` | Parses and checks the motion file, builds the paths |
| `kstack/world.py` | The real-time loop: physics, taking saved files, recording, the feedback format |
| `kstack/tools.py` | The tools and the agent's guide |
| `kstack/server.py` | The MCP server |
| `kstack/spec.py` | The body description text |
| `kstack/scenes.py` | The worlds that come with kstack; loads one, or any other, from its XML file |
| `kstack/rollout.py` | Writes a rollout as the world runs |
| `kstack/voice.py` | The robot's voice: macOS's `say` |
| `kstack/__main__.py` | `serve` and `play` |
| `kbench/` | The benchmark: tasks and their checks, the agents it runs, one trial |

## Benchmark

kbench runs a task with a model and judges it from the sim's true state, which the agent never sees. It uses kstack as it is: the harness itself never scores.

```
.venv/bin/python -m kbench trial push_cube --model claude-opus-5-6 [--effort high] [--limit S] [--keep]
```

The model's name picks its agent, which must be installed and signed in as for the console: `claude-*` runs in Claude Code, `gpt-*` in Codex (for example `gpt-6.3-astra`), `gemini-*` in Antigravity (for example `gemini-4-hydrogen`).

A trial starts a fresh world, the Room with the H2 Plus, then runs the agent (`claude -p`, `codex exec` or `agy -p`) in `~/dev/kstack-agents/kbench/`, which is emptied first. The agent gets the robot's four tools plus reading and editing files inside that folder. It gets no shell, none of your own settings for its CLI and no memory, so it works out its kinematics on the fly. One difference remains: Codex's models call every tool from inside a JavaScript sandbox (no files, no network), so a Codex agent can compute with code, where the others can't; it also has no tool to read a file, only to patch one. Antigravity shows its agent the robot's tools by name only, so the agent may also read the tools' descriptions from Antigravity's own data folder; it keeps a task list too. Its request is the task and its time limit, for example "Push the red cube onto the green square. You have until 300 s. Do not stop before the time limit." The trial ends at the time limit, or once the agent has finished and its plan has played out, and it is judged on the true state at the end.

Each trial adds one line to `results/<date>.jsonl` with:
- the outcome: passed, failed, or void (the agent broke, or the sim fell behind real time)
- when the task was first done, and when the robot fell
- saves and refusals, tool calls, tokens and cost
- the commit it ran on

`--keep` also saves the agent's transcript, without its pictures.

## License

MIT, see `LICENSE`. The robot models in `models/` are Unitree's, under their own BSD-3-Clause license (a `LICENSE` in each folder). The Sharpa hand's finger stiffness and contact settings follow Google DeepMind's [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) model of the same hand (Apache-2.0).
