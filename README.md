# FlowSync: Simulated Adaptive Traffic Signal Control System

FlowSync is an intelligent, simulated traffic signal control system designed to dynamically adapt traffic signal timings based on real-time traffic conditions.

---

## 1. Project Purpose

Traditional traffic signals rely on static, pre-programmed cycle timers regardless of real-time traffic density. This fixed approach leads to unnecessary delays, heightened fuel consumption, increased vehicle emissions, and bottleneck congestion.

**FlowSync** addresses this challenge by processing visual sensor streams (camera feeds) into traffic density metrics, passing traffic state to an intelligent decision engine, verifying timing proposals through strict safety validation rules, and applying updated phase durations to a simulated intersection in real-time.

---

## 2. Project Scope & Disclaimer

> [!IMPORTANT]
> **Simulation & Prototype Scope**: FlowSync is developed as a prototype and software simulation for research and engineering demonstration. It is built to interface with the **Eclipse SUMO** (Simulation of Urban MObility) platform via **TraCI** (Traffic Control Interface). It is **not** deployed on or connected to real-world road networks or physical traffic controllers.

---

## 3. High-Level Architecture

FlowSync follows a decoupled, layered architecture:

```text
[ Camera / Video Input ]
           ↓
[ YOLO Vehicle Detection ]
           ↓
[ Tracking & Queue Extraction ]
           ↓
[ Traffic Context State ]
           ↓
[ Decision Engine (Adaptive Timing) ]
           ↓
[ Safety Validator (Constraints & Bounds) ]
           ↓
[ TraCI Bridge ]
           ↓
[ Eclipse SUMO Simulation ]
```

### Management & Telemetry Flow:
```text
[ Traffic Officer ]
        ↓
[ React Web Dashboard ]
        ↓
[ FastAPI REST / WebSocket API ]
        ↓
[ Backend Services & Telemetry Aggregator ]
```

### Architectural Separation of Concerns:
- **Routers**: Define HTTP & WebSocket endpoints and request validation.
- **Controllers**: Handle request/response lifecycle, HTTP status codes, and input/output mapping.
- **Services**: Encapsulate application orchestration and core business logic.
- **Decision Engine**: Computes optimal phase splits and duration based on traffic density.
- **Safety Validator**: Enforces safety guarantees (minimum green, maximum green, all-red clearance, yellow clearance) before any signal change command executes.
- **Simulation Layer**: Isolates SUMO and TraCI-specific client calls. Frontend components and high-level controllers never communicate directly with SUMO.
- **Models**: Maintain Pydantic schemas and type contracts across backend layers.

---

## 4. Repository Structure

```text
FlowSync/
├── backend/
│   ├── config/          # Environment and application configuration
│   ├── controllers/     # HTTP-level request/response controllers
│   ├── decision/        # Adaptive decision algorithms & safety validation
│   ├── models/          # Pydantic domain models and API schemas
│   ├── perception/      # Vehicle detection and tracking pipelines
│   ├── routers/         # FastAPI route declarations
│   ├── services/        # Business logic and coordination services
│   ├── simulation/      # SUMO / TraCI integration layer
│   ├── tests/           # Automated test suite
│   ├── utils/           # Shared helper functions
│   └── main.py          # FastAPI application entry point
├── frontend/            # React visualization dashboard (Milestone 5)
├── simulation/          # SUMO network configs, routes, and scenario files
├── .gitignore           # Git ignore rules for Python, Node, and environments
└── README.md            # Project documentation and architecture guide
```

---

## 5. Current Setup Status (Milestones 1 & 2B Complete)

- [x] **Milestone 1**: Repository structure organized, FastAPI entry point, health checks, and unit tests.
- [x] **Milestone 2**: SUMO 1.27.1 + TraCI integration established.
- [x] **India-Focused Left-Hand Traffic (LHT)**: 4-way intersection compiled with SUMO `netconvert --lefthand` and verified.
- [x] **8 Road Arms**: Distinct incoming and outgoing segments (`N_in`, `N_out`, `S_in`, `S_out`, `E_in`, `E_out`, `W_in`, `W_out`) with 2 lanes each.
- [x] **TraCI Simulation Layer**: Isolated in `backend/simulation/client.py` (`SUMOSimulator`) with clean lifecycle management.
- [x] **Signal & Telemetry Control**: Verified reading active vehicle counts, querying phase state, and dynamically commanding phase changes via TraCI.
- [x] **Automated Tests**: Unit and integration tests passing (`test_health.py` and `test_simulation.py`).

---

## 6. How to Run

### Running the TraCI Simulation Demo:

To run the simulation in headless mode:
```powershell
& "backend\.venv\Scripts\python.exe" backend/simulation/run_simulation.py
```

To run with **SUMO-GUI** visualizer enabled:
```powershell
& "backend\.venv\Scripts\python.exe" backend/simulation/run_simulation.py --gui
```

### Compiling / Rebuilding the SUMO Network:
```powershell
& "backend\.venv\Scripts\python.exe" simulation/build_network.py
```

### Running the FastAPI Backend:
```powershell
& "backend\.venv\Scripts\python.exe" -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

### Running All Tests:
```powershell
& "backend\.venv\Scripts\python.exe" -m unittest discover -s backend/tests
```

---

## 7. Future Milestones

1. [x] **Milestone 1: Project Foundation & Architecture**
2. [x] **Milestone 2: Simulation Environment & TraCI Integration (India LHT)**
3. [ ] **Milestone 3: Perception Layer & Queue Extraction**
   - Integrate YOLO vehicle detector on simulated camera feeds.
   - Compute lane-by-lane vehicle counts, density, and queue length.
4. [ ] **Milestone 4: Decision Engine & Safety Validation Layer**
   - Implement adaptive phase allocation based on real-time vehicle density.
   - Enforce safety rules: guaranteed minimum green, maximum green timeout, yellow/all-red intervals.
5. [ ] **Milestone 5: React Traffic Officer Dashboard**
   - Build a real-time monitoring interface with intersection telemetry and manual override capability.
6. [ ] **Milestone 6: Benchmark & Comparative Evaluation**
   - Quantitative evaluation comparing FlowSync against static baseline timing (average wait time, throughput, queue length).
