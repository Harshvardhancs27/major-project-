# Dynamic Vehicle Route Optimization using Graph Neural Networks (GNN) and Liquid Neural Networks (LNN)

[![GLA University](https://img.shields.io/badge/GLA%20University-B.Tech%20CSE%202025--26-green)](https://www.gla.ac.in/)
[![Group](https://img.shields.io/badge/Project%20Group-No.%20317-blue)](#)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://python.org)
[![Framework](https://img.shields.io/badge/Framework-PyTorch%20%2B%20FastAPI-orange)](https://pytorch.org)

> **Final Year Major Project Synopsis & Initial Prototype (25% Foundation Phase)**  
> **Department of Computer Engineering & Applications, GLA University, Mathura**

---

## 👥 Project Team & Supervision

- **Project Group No.:** 317
- **Project Supervisor:** **Mr. GURPREET SINGH**, Assistant Professor
- **Team Members & Contributors:**
  1. **Harshvardhan Bhardwaj** (Roll No: 31 / Univ Roll: 2315000953) — [@Harshvardhancs27](https://github.com/Harshvardhancs27)
  2. **Jay Sarswat** (Roll No: 32 / Univ Roll: 2315001022)
  3. **Bhoomika Chaudhary** (Roll No: 24 / Univ Roll: 2315000623)
  4. **Sakshi Agrawal** (Roll No: 52 / Univ Roll: 2315001937)
  5. **Anamika Pandey** (Roll No: 9 / Univ Roll: 2315000264) — [@anamikapandey9305](https://github.com/anamikapandey9305)

---

## 📌 Project Overview & Motivation

Conventional vehicle routing algorithms rely on static road lengths or periodically polled historical traffic data. Under rapidly evolving traffic conditions—such as sudden multi-vehicle accidents, unexpected bottleneck surges, or flash weather delays—these static models fail to adapt, causing severe travel delays, increased idling fuel consumption, and higher greenhouse gas emissions.

This project proposes an intelligent **Spatio-Temporal continuous-time routing framework** combining:
1. **Graph Neural Networks (GNN)**: Models road networks as graph structures (intersections as nodes, roads as directed edges), capturing spatial dependencies and topological road connectivity.
2. **Liquid Neural Networks (LNN)**: Implements continuous-time adaptive temporal modeling (based on Liquid Time-Constant / Closed-form Continuous-time ODE dynamics), dynamically capturing high-frequency traffic shocks and non-linear congestion decay.
3. **Multi-Objective Dynamic Edge-Weighting**: Evaluates traversal costs across multiple criteria: **travel time, physical distance, traffic density, and estimated fuel consumption / emissions**.
4. **Swarm Intelligence & Metaheuristic Optimization**: Evaluates and compares **ACO, Particle Swarm Optimization (PSO), Genetic Algorithm (GA), and Tabu Search (TS)** with adaptive real-time re-routing to detour around bottlenecks.

```mermaid
flowchart TD
    A["Road Network Graph<br/>(Intersections = Nodes, Roads = Edges)"] --> B["Spatial Feature Extraction<br/>(Graph Convolutional Networks - GNN)"]
    C["Continuous-Time Traffic State Sequences<br/>(Speeds, Densities, Incidents, delta_t)"] --> D["Continuous-Time Temporal Modeling<br/>(Liquid Neural Networks - LNN)"]
    B --> E["Unified Hybrid ST-GNN-LNN Framework"]
    D --> E
    E --> F["Dynamic Edge Cost Weighting Engine<br/>Time + Distance + Density + Fuel"]
    F --> G["Swarm & Metaheuristic Router<br/>(ACO / PSO / GA / Tabu Search)"]
    G --> H{"Downstream Traffic Shock<br/>Exceeds Threshold?"}
    H -- "Yes" --> I["Trigger Adaptive Re-Routing"]
    H -- "No" --> J["Continue Traversal"]
    I --> G
    J --> K["Optimized Arrival<br/>(Reduced Time & Fuel)"]
```

---

## 🔬 Mathematical Formulations

### 1. Spatial Modeling (Graph Convolution)
The road network is represented as a directed graph $G = (V, E)$, with normalized symmetric adjacency Laplacian:
$$\tilde{A} = A + I_N, \quad \tilde{D}_{ii} = \sum_j \tilde{A}_{ij}$$
$$H^{(l+1)} = \sigma \left( \tilde{D}^{-\frac{1}{2}} \tilde{A} \tilde{D}^{-\frac{1}{2}} H^{(l)} W^{(l)} + b^{(l)} \right)$$

### 2. Temporal Modeling (Liquid Neural Network ODE)
Unlike conventional RNNs with fixed discrete steps, the LNN governs hidden states via continuous-time differential equations:
$$\frac{dh(t)}{dt} = - \left[ \frac{1}{\tau} + f(x(t), h(t)) \right] h(t) + A(x(t))$$
Using the Closed-Form Continuous-time (CfC) solution over interval $\Delta t$:
$$h(t + \Delta t) \approx e^{-\text{decay}(x, h) \cdot \Delta t} \odot h(t) + \left(1 - e^{-\text{decay}(x, h) \cdot \Delta t}\right) \odot \tanh(W x + U h)$$
This guarantees stable, continuous-time adaptation to sudden accidents without exploding gradients or rigid time-step quantization.

### 3. Multi-Objective Dynamic Edge Cost Function
Traversal cost for edge $e = (u, v)$ is calculated as:
$$\text{Cost}(e) = w_1 \cdot \frac{T_e}{T_{\text{ref}}} + w_2 \cdot \frac{D_e}{D_{\text{ref}}} + w_3 \cdot \frac{\text{Penalty}(\rho_e)}{\text{Penalty}_{\text{ref}}} + w_4 \cdot \frac{\text{Fuel}_e}{\text{Fuel}_{\text{ref}}}$$
where:
- $T_e = \frac{\text{Length}_e}{v_{\text{predicted}}}$ (Travel time in minutes)
- $\rho_e$ is predicted vehicular density
- $\text{Fuel}_e$ is modeled via vehicle speed-fuel polynomials (VT-Micro / modal emissions model), heavily penalizing stop-and-go congestion idling.
- Default objective weights: $w_1 = 0.40, w_2 = 0.15, w_3 = 0.25, w_4 = 0.20$ ($\sum w_i = 1.0$).

### 4. Swarm Intelligence & Metaheuristic Routing (ACO, PSO, GA, Tabu Search)
Uses nature-inspired **Swarm Intelligence** and **Metaheuristics**:
- **Ant Colony Optimization (ACO):** Artificial ants probabilistic transition using dynamic pheromones $\tau_{u, v}$ and heuristic desirability $\eta_{u, v} = \frac{1}{\text{Cost}_{u, v}}$:
  $$P_{u, v}^k = \frac{[\tau_{u, v}]^\alpha \cdot [\eta_{u, v}]^\beta}{\sum_{w \in \text{allowed}} [\tau_{u, w}]^\alpha \cdot [\eta_{u, w}]^\beta}$$
- **Dynamic Pheromone Evaporation & Elitist Reinforcement:**
  $$\tau_{u, v} \leftarrow (1 - \rho) \tau_{u, v} + \sum_{k} \frac{Q}{\text{Cost}_k} + \text{ElitistBonus}$$
  When an unexpected incident strikes, cost spikes on that link, causing heuristic visibility $\eta_{u, v} \to 0$ and rapid pheromone decay, guiding the vehicle swarm seamlessly onto open detour paths.
- **Discrete Particle Swarm Optimization (DPSO):** Swarm particle priorities updated via cognitive and social best velocity vectors to explore non-linear Pareto frontiers.
- **Genetic Algorithm (GA):** Evolutionary population of feasible paths with tournament selection, common-node crossover, subpath mutation, and elitism.
- **Tabu Search (TS):** Local detour neighborhood search using short-term Tabu edge memory and an Aspiration Criterion.

---

## 🏗️ Project Architecture & Deliverables (25% Foundation Phase)

```
├── config.py                  # Central configuration & objective weights
├── requirements.txt           # Project dependencies
├── main.py                    # Unified CLI entrypoint (demo, benchmark, serve)
├── src/
│   ├── data/
│   │   ├── graph_builder.py   # Road network graph builder, nodes, edges, Laplacian
│   │   ├── traffic_simulator.py # Continuous-time traffic & incident simulation engine
│   │   └── dataset.py         # Spatio-temporal sliding window dataset & tensor formatting
│   ├── models/
│   │   ├── gnn.py             # Graph Convolutional Network (GCN) layer & spatial encoder
│   │   ├── lnn.py             # Liquid Time-Constant (LTC/CfC) continuous-time network
│   │   └── st_gnn_lnn.py      # Unified Spatio-Temporal Hybrid GNN-LNN architecture
│   ├── routing/
│   │   ├── cost_function.py   # Multi-objective cost engine (time, fuel, density, distance)
│   │   ├── swarm_optimizer.py # ACO & PSO Swarm Intelligence algorithms
│   │   ├── metaheuristics.py  # Genetic Algorithm (GA) & Tabu Search (TS)
│   │   └── dynamic_router.py  # Adaptive metaheuristic routing & continuous rerouting triggers
│   ├── simulation/
│   │   └── simulator.py       # Comparative benchmarking (Static baseline vs ST-GNN-LNN)
│   └── api/
│       └── server.py          # FastAPI REST backend for web simulation
├── web/
│   └── index.html             # Interactive HTML5/Canvas visualization dashboard
└── tests/
    ├── test_graph.py          # Unit tests for road graph construction
    ├── test_traffic.py        # Unit tests for traffic dynamics & incidents
    ├── test_cost_routing.py   # Unit tests for multi-objective cost & dynamic routing
    └── test_models.py         # Unit tests for GNN and LNN neural models
```

---

## 🚀 Getting Started

### 1. Installation
Install project requirements:
```bash
pip install -r requirements.txt
```

### 2. Run the Interactive CLI Demo
Demonstrates graph construction, continuous traffic simulation, accident injection on arterial links, and side-by-side performance comparisons:
```bash
python main.py --mode demo
```

### 3. Run Statistical Benchmarks
Evaluates multiple origin-destination trips across the network under unpredictable incidents:
```bash
python main.py --mode benchmark
```

### 4. Launch the Interactive Web Dashboard & REST API
```bash
python main.py --mode serve --port 8000
```
Open your browser at `http://127.0.0.1:8000` to interact with:
- Live visual road network graph with traffic speed heatmaps (green/yellow/red/accident)
- Origin & Destination intersection selection
- Real-time Multi-Objective weight sliders
- Single-click accident injection
- Side-by-side animated vehicle simulations (Static Red Path vs Adaptive Green Path)
- Live Performance HUD (travel time saved, fuel saved, reroute triggers)

### 5. Run the Test Suite
```bash
pytest tests/ -v
```

---

## 📊 Synopsis Milestone Mapping (25% Initial Phase Achieved)

| Synopsis Phase | Deliverable | Status |
| :--- | :--- | :---: |
| **Phase 1: Road Network & Topology** | Intersections as nodes, roads as directed edges with coordinates, length, speed limit, lanes, and normalized Laplacian adjacency matrix | ✅ **Done** |
| **Phase 2: Traffic Simulation Pipeline** | Continuous-time traffic flow, Greenshields model, time-of-day demand, incident injection, and upstream congestion spillback | ✅ **Done** |
| **Phase 3: Spatial GNN Architecture** | Multi-layer Graph Convolutional Network (GCN) spatial encoder | ✅ **Done** |
| **Phase 4: Temporal LNN Architecture** | Closed-Form Continuous-time Neural Network (CfC/LTC) ODE dynamics | ✅ **Done** |
| **Phase 5: Hybrid ST-GNN-LNN** | Unified spatio-temporal model combining GNN + LNN with edge prediction head | ✅ **Done** |
| **Phase 6: Multi-Objective Cost Engine** | Multi-criteria edge weighting (travel time, distance, traffic density, fuel consumption, CO2 emissions) | ✅ **Done** |
| **Phase 7: Dynamic Re-routing Engine** | ACO, PSO, Genetic Algorithm & Tabu Search with real-time threshold-based recalculation | ✅ **Done** |
| **Phase 8: Benchmarking & Visualization** | Automated comparison metrics (time saved %, fuel saved %) & interactive web dashboard | ✅ **Done** |
