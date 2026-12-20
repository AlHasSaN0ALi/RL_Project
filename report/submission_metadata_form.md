# DSAI 402 — Project System Submission Metadata Form (Section 10)

> **Before submitting on Moodle / Google Form:** Replace the four bracketed placeholders (`<GROUP>`, student IDs, `<sha256-digest>` from `docker push`, and `<TEACHING-ACCOUNT>` access confirmation).

| Field | Your answer |
| --- | --- |
| Group number | `g<XX>` *(replace with your 2-digit Moodle group number, e.g., `g01`)* |
| Team members (name, ID) | Alhassan Ali `<ID>`, Youssef Hatem `<ID>`, Youssef Ahmed `<ID>` |
| Project title | FleetMind AI v2 — Configurable Multi-Agent RL Platform for Realistic Warehouse Robot Coordination |
| Image owner (GitHub username) | `alhassan0ali` |
| Full image name | `ghcr.io/alhassan0ali/proj-g<XX>:submission` *(all lowercase)* |
| Digest | `sha256:<paste-digest-from-docker-push>` |
| Project kind | `web` |
| Port | `8501` |
| Health path | `/` |
| Login credentials | `none` |
| GPU needed | `no` — pure PyTorch CPU inference runs interactively in real time (< 1 s per 200-step episode) |
| Expected runtime | Serving in ~8–15 s; each 200-step 5-robot simulation completes in < 1 s; full 4-controller head-to-head comparison takes ~3 s |
| `batch-net` justification | `n/a` |
| Hardware used for training | Local Windows x86_64 CPU (single-threaded deterministic PyTorch), 20.1 min wall-clock for CTDE MAPPO |
| What to look at, and what lands in /out | A 5-tab Streamlit web platform for simulating and benchmarking 5-robot coordination in 16×16 warehouses with dynamic human pickers, occupancy-aware multi-charger load balancing, staggered urgent order waves, and hard collision rules. Across 9 scenarios × 25 held-out seeds (900 episodes), safety-shielded CTDE MAPPO (`mappo_hybrid`) achieves 0.920 completion rate (0.986 urgent) with 0.00 collisions vs 0.976 completion and 0.00 collisions for our PIBT `greedy_bfs` baseline, while unshielded `mappo_rl` achieves 0.829 completion with 54.84 collisions (demonstrating why execution-time shielding is essential). On first load, `/out/benchmark_metrics.json` is written automatically; every simulation or comparison writes `/out/runs/run_<timestamp>.json` and appends a row to `/out/session_log.csv`. |
| What to try | 1. In **Live Simulator**, select `high_density_bottleneck` (5 robots, 14 tasks, 2 workers) and click **Run & Animate Simulation** to watch `MAPPO + Safety Shield` coordinate through 1-cell doorways and dynamically route low-battery robots to open charging bays with 0 collisions. 2. Open **Head-to-Head Comparison** and click **Run Head-to-Head Comparison** to compare `MAPPO + Safety Shield`, `MAPPO Raw`, `Greedy BFS`, and `Random` side-by-side on the same seed. 3. Open **Custom Layout Editor**, modify racks `#` or chargers `C` (or load a `.txt` layout from `/data` if mounted), and click **Test Custom Layout**. 4. Open **Benchmark & Training Curves** to inspect the 900-episode tables, training curves, and honest delta heatmaps, then inspect `/out/session_log.csv` and `/out/runs/`. |
| AI assistance disclosure | AI coding assistance (Antigravity / Gemini) was used for debugging, Streamlit UI polish, Dockerfile hardening, and report/slide formatting. Problem framing, environment mechanics, CTDE MAPPO design, experiments, and analysis are our team's work. |
