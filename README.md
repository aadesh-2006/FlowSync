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

## 5. Current Setup Status (Milestones 1, 2B, 3, 4, 5, & 6 Complete)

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
- [x] **Milestone 5 (End-to-End Pipeline Integration & FastAPI Management)**:
  - **Application Service Orchestrator**: `FlowSyncService` coordinates Perception $\rightarrow$ Context $\rightarrow$ Decision $\rightarrow$ Safety $\rightarrow$ SUMO without leaky abstractions.
  - **Safe Signal Actuation**: `SignalActuator` handles corridor switches with mandatory yellow clearance intervals (3s) before active green.
  - **Encapsulated TraCI**: All TraCI socket interaction is restricted to `backend/simulation/`; no raw TraCI commands in controllers.
  - **FastAPI Lifecycle**: Manages long-lived simulation resources cleanly across app startup and shutdown without per-request process churn.
  - **Non-Blocking Concurrency**: Heavy simulation and perception workloads run off the event loop via `asyncio.to_thread`.
  - **Operational Endpoints**: Clean RESTful routes for system status, simulation management, and step-by-step cycle execution.
- [x] **Milestone 6 (Continuous Perception-to-Control Loop)**:
  - **Frequency Decoupling**: Separates frame sampling (e.g. 5 FPS) from control decision intervals (e.g. every 10s of simulation time).
  - **Signal Holding & State Machine**: Bounded green phases hold active corridors without per-frame churn; extends green if approach remains congested.
  - **Decision Hysteresis**: Evaluates priority margins ($\ge 5.0$) before triggering corridor phase transitions.
  - **Dynamic Traffic Adaptation**: Demonstrates corridor switching when non-active approaches surge in density.
  - **Resilient Execution**: Gracefully absorbs transient observation drops and defaults to safe baseline timing during sustained sensor degradation.
  - **Background Threaded Loop**: Controlled background execution with thread safety and idempotent start/stop lifecycles.
- [x] **Milestone 7 (Emergency Vehicle & Light Perception)**:
  - **Core Priority Rule**: Vehicle type alone NEVER grants priority; priority is active ONLY when an emergency-capable vehicle (ambulance, police, fire brigade) has its emergency beacon confirmed `ON`.
  - **Explicit 3-State Light Sensing**: Explicitly outputs `ON`, `OFF`, and `UNKNOWN`; `UNKNOWN` is never treated as active priority.
  - **Confidence Gating**: Requires both vehicle confidence ($\ge 0.50$) and light confidence ($\ge 0.60$); low light confidence with high vehicle confidence degrades to `UNKNOWN`.
  - **Temporal Noise Suppression**: State-latch debounce filter prevents single-frame light flickers from toggling emergency status.
  - **Decoupled Architecture**: Emergency flags flow strictly through `TrafficObservation` $\rightarrow$ `TrafficContext` $\rightarrow$ Decision Engine. Zero emergency perception code in TraCI or SUMO.
- [x] **Milestone 8 (Number Plate Perception & Vehicle-Plate Association)**:
  - **Auxiliary Identity**: Tracking ID remains primary short-term identity; plate serves as an auxiliary identity signal and cross-track verification link.
  - **Spatial IoP & Centroid Containment**: Associates plates strictly inside vehicle bounding boxes ($\ge 60\%$ area containment and centroid inside); rejects disconnected plates.
  - **Indian Registration Normalizer**: Cleans whitespace/hyphens and matches against Indian standard RTO (`MH12DE1433`) and Bharat (`BH`) patterns without fabricating characters.
  - **Explicit 3-State Model**: Outputs `CONFIRMED`, `UNCERTAIN`, or `UNKNOWN`; low-confidence readings remain uncertain.
  - **Temporal Consensus Stabilization**: Multi-frame voting requires consistent observations to confirm plates; isolated noisy frames do not overwrite confirmed readings.
  - **Vehicle Counting Guarantee**: Plate detection failure NEVER drops a vehicle or reduces traffic volume counts.
  - **Traffic Control Decoupling**: Plate strings do not directly trigger signal decisions.
- [x] **Milestone 9 (Dataset & Perception Evaluation Framework)**:
  - **Reproducible Baseline**: Evaluates baseline pretrained models BEFORE considering fine-tuning.
  - **Strict No-Fake-Metrics Rule**: Unannotated tasks are explicitly reported as `NOT EVALUATED`.
  - **Standard Detection Metrics**: Evaluates IoU, True Positives, False Positives, False Negatives, Precision, Recall, and F1 aggregate and per-class (`car`, `motorcycle`, `bus`, `truck`).
  - **Decoupled OCR Evaluation**: Measures OCR exact-match and character-level edit distance separately from regex format normalization.
  - **Dual Evaluation Mode**: Supports deterministic fixture verification (labeled `FIXTURE_VERIFICATION`) and real-scene evaluation (`REAL_BASELINE`).
  - **Machine-Readable Reports**: Automatically serializes structured execution summaries to JSON.
- [x] **Milestone 10 (Indian Vehicle Dataset Preparation & YOLO Fine-Tuning Pipeline)**:
  - **Indian Taxonomy**: Preserves distinct Indian class `auto-rickshaw` alongside `car`, `motorcycle`, `bus`, and `truck`.
  - **Annotation Converter & Validator**: Converts VOC/Pascal annotations into normalized YOLO format with coordinate bounds validation and integrity reporting.
  - **Scene-Level Partitioning**: Groups frames by video/scene to guarantee zero adjacent-frame leakage between train, val, and test splits.
  - **Controlled CPU Training**: Verifies complete training and validation cycle on local CPU using Ultralytics YOLOv8n without CUDA requirement.
  - **Side-by-Side Comparator**: Evaluates baseline pretrained vs fine-tuned models on the exact same held-out test split.
  - **Drop-In Compatibility**: Verifies that custom fine-tuned weights plug directly into FlowSync's `YOLOVehicleDetector` without breaking changes.
- [x] **Automated Tests**: 84 unit and integration tests passing across all layers.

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

---

## 8. End-to-End System Architecture (Milestone 5)

```text
       [ External Clients / React Dashboard ]
                         ↓ HTTP
               [ FastAPI Layer ]
                         ↓
     [ FlowSyncService (Application Orchestrator) ]
          │              │               │
          ↓              ↓               ↓
   [ Perception ]   [ Decision ]   [ Simulation ]
   (YOLOv8n CPU)    (PCU Scoring,  (SignalActuator,
                    Fairness,      SUMOSimulator)
                    Validator)           │
                         │               │
                         └───────→ Actuate Traffic Light
                                         ↓
                                   [ TraCI Layer ]
                                         ↓
                                 [ Eclipse SUMO ]
```

### Complete Control Pipeline:
```text
Video / Reference Frame
          ↓
[ TrafficPerceptionPipeline ] (YOLOv8n detection & ByteTrack tracking)
          ↓
[ TrafficObservation ] (Vehicle category counts, quality telemetry)
          ↓
[ PerceptionContextAdapter ] (Accumulates approach waiting times)
          ↓
[ IntersectionTrafficContext ]
          ↓
[ DecisionEngine ] (Weighted PCU density scoring & fairness evaluation)
          ↓
[ SafetyValidator ] (Min/max bounds, 240s cycle budget, starvation checks)
          ↓
[ Validated SignalDecision ]
          ↓
[ SignalActuator ] (Safe corridor transitions with 3s yellow clearance intervals)
          ↓
[ SUMOSimulator / TraCI ] (Applies phase duration to junction 'C')
          ↓
[ Eclipse SUMO Traffic Simulation ]
```

### Key Architectural Standards:
- **Separation of Concerns**: FastAPI contains zero ML inference, zero decision math, and zero TraCI commands. All orchestration is managed by `FlowSyncService`.
- **Why TraCI is Encapsulated**: Raw TraCI commands (`traci.trafficlight...`) are strictly confined to `backend/simulation/`. The API never exposes raw sockets or allows arbitrary TraCI execution from untrusted clients.
- **Resource Lifecycle Management**: Uses FastAPI's `lifespan` context manager. Long-lived simulation resources are initialized and cleanly released on application shutdown, avoiding process spawning per HTTP request.
- **Non-Blocking Concurrency**: Long-running perception inference and simulation steps are dispatched via `asyncio.to_thread`, keeping the FastAPI event loop fully responsive.
- **Safe Signal Transitions**: `SignalActuator` ensures transitions between conflicting phases (e.g. North-South Green $\rightarrow$ East-West Green) safely progress through intermediate yellow clearance phases (Phase 1 or 3) before activating conflicting green phases.

---

## 9. API Endpoint Catalog

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Root service metadata and API directory |
| `GET` | `/health` | Liveness health check |
| `GET` | `/docs` | Interactive Swagger UI API documentation |
| `GET` | `/api/v1/status` | System operational state, cycle count, latest decision telemetry |
| `GET` | `/api/v1/simulation/status` | Active SUMO process telemetry (time, phase index, state, vehicle count) |
| `POST` | `/api/v1/simulation/start` | Start SUMO simulation instance (headless or `--gui`) |
| `POST` | `/api/v1/simulation/stop` | Terminate active SUMO TraCI process cleanly |
| `POST` | `/api/v1/control/run-cycle` | Execute $N$ end-to-end adaptive control cycles |
| `POST` | `/api/v1/control/reset` | Reset waiting times, counters, and decision history |
| `GET` | `/api/v1/loop/status` | Real-time continuous loop status, active approach, remaining green time |
| `POST` | `/api/v1/loop/start` | Launch continuous background perception-to-control loop thread |
| `POST` | `/api/v1/loop/stop` | Stop continuous background control loop cleanly |
| `POST` | `/api/v1/loop/step` | Advance continuous control loop by $N$ deterministic simulation steps |

---

## 10. Continuous Control Loop Architecture (Milestone 6)

```text
               [ Video / Reference Ingestion ]
                              ↓ (Perception Freq: e.g. 5 FPS via Sampler)
             [ YOLOv8n Detection & Tracking ]
                              ↓
          [ Traffic Context Accumulator & Smoother ]
                              ↓
              [ Decision Interval Gate (e.g. 10s) ]
                     ├── (Interval not reached) ──> [ HOLD CURRENT SIGNAL ]
                     ↓ (Interval reached & min-hold satisfied)
             [ Decision Engine Evaluation (PCU) ]
                              ↓
            [ Decision Hysteresis & Stability Filter ]
                     ├── (Candidate == Active Approach) ──> [ EXTEND CURRENT GREEN ]
                     ├── (Priority Margin < Threshold)  ──> [ HOLD CURRENT SIGNAL ]
                     ↓ (Corridor Switch Required)
             [ Safety Validation & Clearance Actuation ]
                              ↓ (3s Yellow Clearance Phase)
                   [ Switch Active Corridor ]
                              ↓
                 [ Advance Simulation Step ]
```

### Timing & Synchronization Model:
- **Hybrid Step-Driven Timing**: Each discrete control loop tick advances SUMO simulation time by 1.0 second (`sim.step()`). Perception observations accumulate on every tick, but signal decisions are strictly evaluated at configurable intervals (e.g., every 10 seconds of simulation time).
- **Signal Holding**: Active green allocations are guaranteed a minimum hold time (`min_hold_time_sec = 15s`) before preemption can occur, preventing rapid phase oscillations.
- **Hysteresis Stability**: Requires a significant priority delta (`hysteresis_threshold = 5.0`) to switch corridors before the active green duration expires.
- **Corridor Switching**: Any approved corridor change safely commands intermediate yellow clearance before activating the opposing green.

---

## 11. Emergency Vehicle & Light Perception (Milestone 7)

```text
                  [ Detected Vehicle from YOLO / Tracker ]
                                      ↓
           [ Emergency Vehicle Classifier (Ambulance/Police/Fire) ]
                                      ├── (Not Emergency Capable) ──> Normal Civilian Status
                                      ↓ (Emergency Capable)
                 [ Emergency Light / Strobe State Sensing ]
                                      ├── (Light State: OFF)     ──> Normal Civilian Priority
                                      ├── (Light State: UNKNOWN) ──> Priority Withheld for Safety
                                      ↓ (Light State: ON & Confidence >= 0.60)
                     [ Multi-Frame Temporal Debounce Filter ]
                                      ↓ (Confirmed ON)
             [ Emergency Priority Active on Approach Context ]
                                      ↓
                  [ Decision Engine: Emergency Preemption ]
                                      ↓
                [ Safety Validation & Safe Yellow Clearance ]
                                      ↓
                         [ Actuate Signal via TraCI ]
```

### Core Architecture & Behavioral Rules:
- **Vehicle Type Alone NEVER Grants Priority**: An ambulance or police car with its emergency flashers turned off is treated as a regular civilian vehicle in traffic scoring.
- **Explicit 3-State Model**: The light state detector outputs `ON`, `OFF`, or `UNKNOWN`. `UNKNOWN` is never coerced into an active emergency state; priority is withheld for public safety.
- **Confidence Filtering**: High vehicle classification confidence ($0.99$) accompanied by low emergency beacon confidence ($0.20$) automatically resolves to `UNKNOWN`, suppressing false preemption calls.
- **Temporal Debounce / Hysteresis Latch**: Single-frame light flickers or occlusions do not toggle emergency status. The filter requires $2$ consecutive `ON` frames to activate and $3$ consecutive `OFF` frames to deactivate.
- **Decoupled Domain Boundary**: Emergency status propagates cleanly through `TrafficObservation` $\rightarrow$ `IntersectionTrafficContext` $\rightarrow$ Decision Engine. There is zero emergency perception or ML logic in TraCI or SUMO.

### Indian Traffic Context & Custom Dataset Requirements:
- **Current Prototype vs. Future Fine-Tuning**: Off-the-shelf COCO models classify vehicles into generic categories (`car`, `bus`, `truck`). Accurately distinguishing Indian emergency fleets (such as Force Motors Traveller 108 ambulances, Maruti Gypsy / Ertiga PCR patrol vehicles, and local municipal fire engines) requires a custom fine-tuned Indian dataset.
- **Future Dataset Needs**: Production deployment will require annotated footage capturing:
  - Indian ambulance liveries (National Health Mission 108/102).
  - Indian Police vehicles across diverse state police paint schemes.
  - Rooftop lightbars, strobe flashers, and siren beacon types (LED bar vs rotating halogen).
  - Adverse weather, night, dust, monsoon rain, and heavy urban occlusion.

---

## 12. License Plate Perception & Association (Milestone 8)

```text
               [ Tracked Vehicle from ByteTrack (Track #42) ]
                                      ↓
                   [ Plate Detector: Locate Candidate BBox ]
                                      ↓
               [ Spatial Vehicle-Plate Associator (Centroid & IoP) ]
                   ├── (Plate Outside Vehicle Bounds) ──> Reject Association
                   ↓ (Contained within Vehicle ROI)
                      [ Plate Crop & Preprocessing ]
                                      ↓
                    [ OCR Engine: Optical Recognition ]
                                      ↓
              [ Indian Plate Normalizer (State RTO / BH Series) ]
                                      ↓
               [ Temporal Consensus Tracker (Multi-Frame Voting) ]
                   ├── (Consistent >= 2 Frames)  ──> State: CONFIRMED (Boosted Conf)
                   ├── (Isolated Noisy Glitch)   ──> Preserves Previous Confirmed Plate
                   ↓ (Uncertain / Low Confidence) ──> State: UNCERTAIN / UNKNOWN
               [ Attached to DetectedVehicle.plate & Observation ]
```

### Core Architecture & Behavioral Guarantees:
- **Primary vs. Auxiliary Identity**: Tracking ID remains the primary short-term vehicle identifier. License plate text serves as an auxiliary identity and cross-track verification link.
- **Spatial Containment Association**: Plates are associated only if $\ge 60\%$ of their bounding area and their centroid reside strictly within the vehicle's bounding box. Background text or adjacent vehicles cannot cross-contaminate.
- **Vehicle Counting Invariance**: Plate detection failure NEVER invalidates or discards a vehicle from traffic counts. An unplated car is counted identically to a plated car.
- **Decoupled from Signal Control**: Plate strings do not directly trigger signal decisions. FlowSync adapts purely to physical traffic pressure and emergency vehicle states.
- **Temporal Consensus Stabilization**: Avoids trusting a single noisy OCR frame. Confirms readings across multiple frames and suppresses isolated character glitches.
- **Indian Standard Normalizer**: Validates standard RTO plates (`MH12DE1433`, `DL01A1234`, `KA04MC9999`) and Bharat Series (`22BH1234AA`) while normalizing spacing and dashes without altering character identities.
- **Privacy & Security Boundary**: FlowSync treats plates as perception data only. No government databases, vehicle ownership lookups, or surveillance tracking are implemented.

---

## 13. Dataset & Perception Evaluation Framework (Milestone 9)

```text
               [ Labelled Dataset / Ground Truth Samples ]
                                      ↓
                         [ EvaluationRunner Orchestrator ]
                                      ↓
                        [ FlowSync Perception Pipeline ]
                                      ↓
                   [ Predicted Bounding Boxes & Classes ]
                                      ↓
                  [ Greedy IoU Bounding Box Matching ]
                                      ↓
          ┌───────────────────────────┼───────────────────────────┐
          ↓                           ↓                           ↓
 [ Detection Metrics ]      [ OCR & Plate Metrics ]     [ Emergency Metrics ]
 (Precision, Recall, F1)   (Exact-Match & Char Acc)    (Type & Light Accuracy)
          ↓                           ↓                           ↓
          └───────────────────────────┼───────────────────────────┘
                                      ↓
                     [ Machine-Readable JSON Report ]
                                      +
                     [ Human-Readable ASCII Summary ]
```

### Core Architecture & Evaluation Rules:
- **Baseline Before Fine-Tuning**: Quantitatively measures the pretrained models first to discover where the baseline performs poorly before undertaking expensive model training.
- **Strict No-Fake-Metrics Rule**: Tasks without valid ground truth (e.g. tracking re-identification or emergency beacon states in general vehicle datasets) are explicitly recorded as `NOT EVALUATED`. FlowSync never fabricates metrics.
- **Metric Definitions**:
  - **IoU Calculation**: Intersection over Union with configurable matching thresholds (default $\text{IoU} \ge 0.50$).
  - **Detection**: True Positives (TP), False Positives (FP), False Negatives (FN), Precision, Recall, and harmonic F1 score calculated overall and per vehicle class (`car`, `motorcycle`, `bus`, `truck`).
  - **OCR**: Exact-match string accuracy and Levenshtein character-level similarity evaluated separately from regex normalization.
  - **Emergency Perception**: Independently evaluates vehicle-type classification, beacon light-state classification (`ON`, `OFF`, `UNKNOWN`), and final preemption decision F1.
- **Data Leakage Precautions**: Prohibits random frame-level splitting across adjacent video sequences; mandates scene-level and video-level train/val/test isolation.
- **Indian Traffic Datasets Considered**:
  - *IDD (India Driving Dataset)*: Realistic Indian unstructured traffic, diverse vehicle forms (tempos, auto-rickshaws, customized buses), and non-standard lane adherence.
  - *AutoNue*: High-density traffic scenes and varying illumination.
  - *Indian Plate / HSRP Datasets*: Multi-state fonts, two-line plates, and high-security holograms.
  - *Limitation*: No public dataset contains synchronized emergency-light ON/OFF labels; future emergency fine-tuning requires custom domain annotations.

---

## 14. Indian Vehicle Dataset & YOLO Fine-Tuning Pipeline (Milestone 10)

```text
              [ Raw Indian Traffic Dataset (VOC / Pascal / JSON) ]
                                      ↓
                   [ AnnotationConverter & Coordinate Validator ]
                                      ↓
                [ Class Taxonomy Mapping (Car, Bike, Bus, Truck, Auto) ]
                                      ↓
                   [ DatasetValidator (Integrity & Box Stats) ]
                                      ↓
               [ DatasetSplitter: Scene-Level Train/Val/Test Split ]
                  (Prevents adjacent-frame leakage across splits)
                                      ↓
          ┌───────────────────────────┴───────────────────────────┐
          ↓                                                       ↓
 [ Pretrained YOLOv8n Baseline ]                       [ YOLOTrainer Fine-Tuning ]
 (Evaluated on Held-Out Test)                          (Lightweight CPU Execution)
          ↓                                                       ↓
          └───────────────────────────┬───────────────────────────┘
                                      ↓
                   [ ModelComparator: Side-by-Side Delta ]
                                      ↓
               [ Drop-In Loading via YOLOVehicleDetector ]
```

### Core Architecture & Behavioral Principles:
- **Preserving Indian Vehicle Diversity**: Preserves `auto-rickshaw` as a first-class Indian vehicle category with its own class ID (`4`) rather than collapsing three-wheelers into cars.
- **Scene-Level Partitioning**: Uses video/scene grouping rather than random frame sampling. Frames from the same camera sequence are kept within the same partition, preventing identical scenes from appearing in both training and test sets.
- **Pre-Training Validation Gate**: The pipeline validates coordinates, non-negative areas, and class boundaries before training starts, reporting anomalies.
- **Reproducible Lightweight CPU Training**: Configurable for standard laptops without dedicated GPUs (Intel i7 Iris Xe compatible, batch size 4, imgsz 320, workers 0).
- **Evaluation Discipline**: Baseline and fine-tuned models are evaluated on the exact same held-out test split, reporting actual metrics without inflating claims.
- **Scope Boundary**: Emergency beacons and license plate OCR remain separate model pipelines and are not conflated with general vehicle fine-tuning.

---

## 15. How to Run

### Running the Indian Vehicle Dataset & YOLO Fine-Tuning Demo:
```powershell
& "backend\.venv\Scripts\python.exe" backend/training/run_training_demo.py
```

### Running the Perception Evaluation Framework Demo:
```powershell
& "backend\.venv\Scripts\python.exe" backend/evaluation/run_evaluation_demo.py
```

### Running the Number Plate Perception Demonstration:
```powershell
& "backend\.venv\Scripts\python.exe" backend/perception/run_plate_demo.py
```

### Running the Emergency Perception Demonstration:
```powershell
& "backend\.venv\Scripts\python.exe" backend/perception/run_emergency_demo.py
```

### Running the Continuous Loop Demonstration:
```powershell
& "backend\.venv\Scripts\python.exe" backend/run_continuous_loop_demo.py
```

### Running the End-to-End Pipeline Demo:
```powershell
& "backend\.venv\Scripts\python.exe" backend/run_pipeline_demo.py
```

### Running the FastAPI Backend Server:
```powershell
& "backend\.venv\Scripts\python.exe" -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```
*(Visit interactive documentation at `http://127.0.0.1:8000/docs`).*

### Verifying Live HTTP Endpoints & Actuation:
```powershell
& "backend\.venv\Scripts\python.exe" backend/tests/verify_live_api.py
```

### Running the Decision Engine Demo:
```powershell
& "backend\.venv\Scripts\python.exe" backend/decision/run_decision_demo.py
```

### Running the YOLO Perception Demo:
```powershell
& "backend\.venv\Scripts\python.exe" backend/perception/run_perception.py
```

### Running the TraCI Simulation Demo:
```powershell
# Headless:
& "backend\.venv\Scripts\python.exe" backend/simulation/run_simulation.py

# With SUMO-GUI:
& "backend\.venv\Scripts\python.exe" backend/simulation/run_simulation.py --gui
```

### Running All Automated Tests (84 Tests):
```powershell
& "backend\.venv\Scripts\python.exe" -m unittest discover -s backend/tests
```

---

## 16. Future Milestones

1. [x] **Milestone 1: Project Foundation & Architecture**
2. [x] **Milestone 2: Simulation Environment & TraCI Integration (India LHT)**
3. [x] **Milestone 3: Perception Layer & Vehicle Tracking**
4. [x] **Milestone 4: Decision Engine & Safety Validation Layer**
5. [x] **Milestone 5: End-to-End Pipeline Integration & FastAPI Management**
6. [x] **Milestone 6: Continuous Perception-to-Control Loop**
7. [x] **Milestone 7: Emergency Vehicle & Light Perception**
8. [x] **Milestone 8: Number Plate Perception & Vehicle-Plate Association**
9. [x] **Milestone 9: Dataset & Perception Evaluation Framework**
10. [x] **Milestone 10: Indian Vehicle Dataset Preparation & YOLO Fine-Tuning Pipeline**
11. [ ] **Milestone 11: React Traffic Officer Dashboard**
    - Real-time web dashboard displaying intersection telemetry, camera feeds, and manual officer overrides.
12. [ ] **Milestone 12: Benchmark & Comparative Evaluation**
    - Quantitative evaluation comparing FlowSync adaptive control against static baseline timing (throughput, queue length, average delay).
