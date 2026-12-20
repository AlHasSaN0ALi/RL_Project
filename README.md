# FleetMind AI v2

**A Configurable Multi-Agent Reinforcement Learning Platform for Realistic Warehouse Robot Coordination**

- **Course:** DSAI 402 — Reinforcement Learning
- **Track:** Innovator / Entrepreneur
- **Submission Kind:** `web` (Streamlit on port `8501`, health path `/`)
- **Team:** Alhassan Ali | Youssef Hatem | Youssef Ahmed
- **Proposed Mentor:** Ahmad Aly Eldabaa *(mentorship agreement to be confirmed)*

---

## What's New in v2 (Realistic Warehouse Upgrade)

- **5 Robots by Default** (configurable 2–6 robots in the interactive UI and CLI).
- **3 Realistic 16×16 Multi-Zone Layouts:** `fulfillment_aisles`, `cross_dock_hub`, and `high_density_bottleneck` (with Pickup `P`, Delivery `D`, Racks `#`, and Charging Bays `C`), plus an **interactive Custom Layout Editor**.
- **Real-World Warehouse Mechanics:**
  - **Dynamic Human Pickers:** 2 moving human workers patrolling aisles at half robot speed (causal stepping after robot moves so observed workers are always avoidable).
  - **Smart Multi-Charger Battery Management:** Robots drain battery when moving (faster when carrying loads), proactively charge before taking routes they can't finish, dynamically reroute to **open** charging bays whenever another robot occupies their nearest station, and vacate charging bays once fully charged.
  - **Staggered Wave Orders & Urgent Priorities:** Orders arrive in waves over a 200-step shift (`low: 8`, `medium: 14`, `high: 20`), with ~30% urgent express orders.
- **CTDE MAPPO + PIBT Safety Shield:** Centralized Training, Decentralized Execution (CTDE) MAPPO with 50-D local observations (including distance-2 oncoming-robot lookahead and dynamic detour BFS hints) and a 150-D permutation-invariant global critic (`[own, mean, max]`) so the trained policy generalizes across fleet sizes (2–6 robots). Evaluates raw decentralized `mappo_rl` and PIBT safety-shielded `mappo_hybrid` against `greedy_bfs` (PIBT + dynamic detour) and `random` on 25 strictly held-out test seeds (disjoint from validation seeds).
- **GHCR-Compliant Web Container (`kind: web`):** Runs as non-root `runner` on a read-only root filesystem, binds to `0.0.0.0:8501` (health path `/`), tolerates an empty `/data`, and writes logs/metrics strictly to `/out`.

---

## Repository Structure

```
fleetmind/
  __init__.py       # Package metadata (v2.0.0)
  config.py         # 16x16 layouts, 5-robot defaults, battery, 25 fixed seeds, rewards
  layouts.py        # 3 16x16 multi-zone layouts + custom ASCII layout builder + all-pairs BFS
  tasks.py          # Staggered wave & urgent-priority pickup/delivery task generator
  env.py            # Gymnasium-compatible WarehouseEnv (50-D obs, workers, multi-charger, collisions)
  baselines.py      # RandomController, GreedyBFSController (PIBT), 1-step PIBT Safety Shield
  agent.py          # CTDE MAPPO (decentralized Actor + mean/max pooled Centralized Critic)
  train.py          # CPU-only CTDE MAPPO training loop (disjoint val seeds + truncation bootstrap)
  evaluate.py       # Deterministic 9-scenario x 25-seed benchmark suite
  plots.py          # Publication-quality benchmark & layout figures
app.py              # Interactive Streamlit Web App (GHCR `web` entrypoint on port 8501)
tests/
  test_env.py       # 10 unit tests + gymnasium.utils.env_checker.check_env
models/
  mappo_fleetmind.pt # Saved best CTDE MAPPO checkpoint
results/            # Real CSV logs, metrics.json, and figures
report/             # Final PDF report, 12-slide PPTX/PDF deck, Moodle bundle, Metadata Form, Mentor Note
Dockerfile          # Hardened CPU-only non-root Streamlit container (linux/amd64)
requirements.txt    # Exact pinned (==) dependencies
```

---

## Running Locally (Python 3.11)

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# Run unit tests (including Gymnasium check_env)
python -m unittest discover -s tests -v

# Launch the interactive Streamlit web app (http://127.0.0.1:8501)
streamlit run app.py

# Run deterministic benchmark evaluation (9 scenarios x 25 seeds)
python -m fleetmind.evaluate --save-csv

# Regenerate plots, PDF report, PowerPoint slides, and Moodle submission bundle
python -m fleetmind.plots
python -m report.build_report_pdf
python -m report.build_slides
python -m report.build_moodle_bundle
```

---

## Building, Testing & Pushing to GHCR (`kind: web`)

Replace `<github-user>` (all lowercase) and `<GROUP>` (e.g., `g01`).

```bash
# 1. Build for linux/amd64
docker build --platform linux/amd64 \
  -t ghcr.io/<github-user>/proj-<GROUP>:submission .

# 2. Test with the exact hardened grader command
mkdir -p sample_data sample_out && chmod 777 sample_out

docker run --rm -d --name webtest -p 127.0.0.1:8501:8501 \
  --read-only --tmpfs /tmp:rw,size=2g,exec,mode=1777 \
  --cap-drop ALL --security-opt no-new-privileges \
  --memory 8g --cpus 4 \
  -v "$PWD/sample_data":/data:ro -v "$PWD/sample_out":/out:rw \
  ghcr.io/<github-user>/proj-<GROUP>:submission

sleep 10
curl -fsS -o /dev/null -w 'health: %{http_code}\n' "http://127.0.0.1:8501/"
# Open http://127.0.0.1:8501 in your browser, run a simulation, then check sample_out/
docker rm -f webtest

# 3. Push to GHCR (classic PAT with write:packages scope)
docker push ghcr.io/<github-user>/proj-<GROUP>:submission
```

After pushing:
1. Confirm the package is **Private** under GitHub → Packages → `proj-<GROUP>` → Package settings.
2. Under **Manage access**, grant the teaching account **Read** access.
3. Re-pull by `@sha256:<digest>` and re-run the hardened test above.
