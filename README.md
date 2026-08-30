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

## 5. Current Setup Status (Milestones 1, 2B, 3, & 4 Complete)

- [x] **Milestone 1**: Repository structure organized, FastAPI entry point, health checks, and unit tests.
- [x] **Milestone 2**: SUMO 1.27.1 + TraCI integration established for an 8-arm India-focused Left-Hand Traffic (LHT) simulation.
- [x] **Milestone 3 (Perception Layer)**:
  - **Model**: Lightweight `yolov8n.pt` initialized once on CPU, targeting `car`, `motorcycle`, `bus`, and `truck`.
  - **Frame Sampling**: Configurable `FrameSampler` (e.g. 15 FPS source $\rightarrow$ 5 FPS target) preventing redundant frame inference.
  - **Tracking & Identity Persistence**: Integrated ByteTrack tracking avoiding duplicate counts across consecutive frames.
  - **Structured Telemetry**: Outputs Pydantic `TrafficObservation` contracts with zero-count guarantees when no vehicles are present.
  - **Quality & Confidence**: Exposes min/mean/max confidence, inference latency, and effective processing FPS.
  - **Number-Plate Decoupling**: Standalone `PlateReaderInterface` with stub implementation (no fake plate strings).
  - **Hardware Performance**: Verified ~83.5 ms/frame (~12.0 FPS) on Intel Core i7 CPU without dedicated GPU.
- [x] **Milestone 4 (Decision Engine & Safety Validation Layer)**:
  - **Weighted Scoring**: Configurable vehicle weights (car: 1.0, motorcycle: 0.5, bus/truck: 2.5).
  - **Fairness & Starvation Prevention**: Enforces the 240-second maximum service interval constraint.
  - **Bounded Green Allocation**: Proportional green time allocation clamped within $[15\text{s}, 60\text{s}]$.
  - **Temporal Smoothing**: Rolling window smoother damping instantaneous frame count spikes.
  - **Independent Safety Validation**: Verifies boundary rules, total cycle budgets, and clearance buffers.
  - **Degraded Perception Fallback**: Defaults to safe, conservative fixed-cycle timing during sensor degradation.
- [x] **Automated Tests**: 21 unit and integration tests passing across health, SUMO, perception, and decision engine.

---

## 6. Perception Architecture (Milestone 3)

```text
[ Video Stream / Image Sequence ]
                ↓
    [ FrameSampler (e.g. 1-in-3) ]
                ↓
    [ YOLOv8n Detector (Single-Instance) ]
                ↓
   [ ByteTrack Identity Persistence ]
                ↓
   [ PlateReaderInterface (Decoupled Hook) ]
                ↓
     [ TrafficObservation Contract ]
 (counts, detections, confidence, FPS, health)
```

- **Simulation Scope**: FlowSync is a research prototype/simulation and has not been tested on real physical roadways.
- **Hardware Limitations**: Inference runs in CPU mode on an Intel i7 H-series processor with Intel Iris Xe graphics. Frame sampling ensures CPU execution matches the decision engine's temporal requirements without requiring GPU hardware.
- **Number-Plate Recognition**: Number-plate OCR is decoupled from vehicle object detection. Full alphanumeric reading requires dedicated character recognition models and localized Indian plate datasets; the pipeline provides the clean interface without inventing synthetic plates.

---

## 7. Decision Engine & Safety Architecture (Milestone 4)

```text
[ Aggregated / Smoothed Traffic Context ]
                   ↓
      [ Sensor Degradation Check ] ---- (Degraded?) ----> [ Safe Fixed Fallback ]
                   ↓ (Normal)
   [ Weighted Density Scoring (PCU) ]
   (Car: 1.0, Bike: 0.5, Bus/Truck: 2.5)
                   ↓
   [ Fairness & Starvation Evaluator ]
   (Elapsed wait boost & 240s constraint)
                   ↓
   [ Green Time Allocation Algorithm ]
   (Proportional splits bounded to [15s, 60s])
                   ↓
      [ Proposed Signal Decision ]
                   ↓
    [ Independent Safety Validator ] ---> (Violation?) ---> [ Rejection Report ]
                   ↓ (Approved)
      [ Validated SignalDecision ]
```

### Core Algorithmic Principles:
- **Simulation Assumption Disclaimer**: Vehicle weights (car: 1.0, motorcycle: 0.5, bus/truck: 2.5), timing boundaries (15s minimum, 60s maximum green), and the 240-second maximum service interval are initial prototype configuration parameters for this simulation and are not claimed to represent official Indian municipal traffic regulations.
- **Weighted Vehicle Scoring**: Evaluates density using Passenger Car Unit (PCU) equivalents: $\text{Score} = (N_{\text{car}} \times 1.0) + (N_{\text{bike}} \times 0.5) + (N_{\text{bus}} \times 2.5) + (N_{\text{truck}} \times 2.5)$.
- **Fairness & Starvation Prevention**: Avoids greedily serving only high-density approaches. Accumulated waiting time adds priority weight ($\text{Score} + \text{wait} \times 0.25$). If an approach waits $\ge 240\text{s}$, a critical boost guarantees immediate service.
- **Proportional Bounded Allocation**: The highest-priority approach receives up to `max_green_sec` (60s). Remaining approaches receive proportional allocations relative to the highest score: $\text{round}\left(\frac{P_i}{P_{\text{max}}} \times 60\right)$, clamped within $[15\text{s}, 60\text{s}]$.
- **Emergency Vehicle Preemption**: Active emergency detections trigger priority overrides paired with a guaranteed safe clearance interval ($\ge 2.0\text{s}$) to avoid hazardous instantaneous switches.
- **Independent Safety Validation**: Before any proposal is accepted, `SafetyValidator` strictly verifies boundary compliance (min/max bounds, total cycle $\le 240\text{s}$, no starved approaches ignored, valid approach IDs). Violations result in explicit structured rejections.
- **Degraded Data Fallback**: When perception data is marked degraded or low confidence, the engine bypasses aggressive adaptive splits and defaults to a safe fixed-cycle baseline (30s equal allocations).

---

## 8. How to Run

### Running the Decision Engine Demonstration:
```powershell
& "backend\.venv\Scripts\python.exe" backend/decision/run_decision_demo.py
```

### Running the YOLO Perception Demo:
```powershell
& "backend\.venv\Scripts\python.exe" backend/perception/run_perception.py
```

### Running the TraCI Simulation Demo:
```powershell
# Headless mode:
& "backend\.venv\Scripts\python.exe" backend/simulation/run_simulation.py

# With SUMO-GUI:
& "backend\.venv\Scripts\python.exe" backend/simulation/run_simulation.py --gui
```

### Running the FastAPI Backend:
```powershell
& "backend\.venv\Scripts\python.exe" -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

### Running All Automated Tests:
```powershell
& "backend\.venv\Scripts\python.exe" -m unittest discover -s backend/tests
```

---

## 9. Future Milestones

1. [x] **Milestone 1: Project Foundation & Architecture**
2. [x] **Milestone 2: Simulation Environment & TraCI Integration (India LHT)**
3. [x] **Milestone 3: Perception Layer & Vehicle Tracking**
4. [x] **Milestone 4: Decision Engine & Safety Validation Layer**
5. [ ] **Milestone 5: React Traffic Officer Dashboard & Telemetry Integration**
   - Connect FastAPI backend to SUMO simulation via TraCI and stream real-time telemetry.
   - Build React dashboard with manual officer override capabilities.
6. [ ] **Milestone 6: Benchmark & Comparative Evaluation**
   - Quantitative evaluation comparing FlowSync against static baseline timing (average wait time, throughput, queue length).
