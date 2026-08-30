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

## 5. Current Setup Status (Milestones 1, 2B, & 3 Complete)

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
- [x] **Automated Tests**: Complete test suite passing (9 unit and integration tests across health, SUMO, and perception).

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

## 7. How to Run

### Running the YOLO Perception Demo:
```powershell
& "backend\.venv\Scripts\python.exe" backend/perception/run_perception.py
```
*(Optionally provide a custom video or image via `--source path/to/video.mp4 --fps 5.0`).*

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

## 8. Future Milestones

1. [x] **Milestone 1: Project Foundation & Architecture**
2. [x] **Milestone 2: Simulation Environment & TraCI Integration (India LHT)**
3. [x] **Milestone 3: Perception Layer & Vehicle Tracking**
4. [ ] **Milestone 4: Decision Engine & Safety Validation Layer**
   - Implement adaptive phase allocation based on real-time vehicle density from perception.
   - Enforce safety rules: guaranteed minimum green, maximum green timeout, yellow/all-red intervals.
5. [ ] **Milestone 5: React Traffic Officer Dashboard**
   - Build a real-time monitoring interface with intersection telemetry and manual override capability.
6. [ ] **Milestone 6: Benchmark & Comparative Evaluation**
   - Quantitative evaluation comparing FlowSync against static baseline timing (average wait time, throughput, queue length).
