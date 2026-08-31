"""Verify live FastAPI endpoints with real running server and SUMO actuation."""

import json
import subprocess
import sys
import time
import urllib.request


def main():
    print("Starting uvicorn test server on port 8005...")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8005",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    time.sleep(2.5)

    try:
        # 1. GET /docs
        req_docs = urllib.request.Request("http://127.0.0.1:8005/docs")
        with urllib.request.urlopen(req_docs) as resp:
            print("1. GET /docs -> HTTP", resp.status)

        # 2. GET /api/v1/status
        req_status = urllib.request.Request("http://127.0.0.1:8005/api/v1/status")
        with urllib.request.urlopen(req_status) as resp:
            data = json.loads(resp.read().decode())
            print("2. GET /api/v1/status -> status:", data["status"], "| simulation_active:", data["simulation_active"])

        # 3. POST /api/v1/simulation/start
        req_start = urllib.request.Request(
            "http://127.0.0.1:8005/api/v1/simulation/start",
            data=json.dumps({"gui": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_start) as resp:
            data = json.loads(resp.read().decode())
            print("3. POST /api/v1/simulation/start -> is_running:", data["is_running"], "| TLS:", data["traffic_light_id"], "| Phase:", data["current_phase"])

        # 4. POST /api/v1/control/run-cycle
        req_cycle = urllib.request.Request(
            "http://127.0.0.1:8005/api/v1/control/run-cycle",
            data=json.dumps({"cycles": 1, "advance_steps": 5}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_cycle) as resp:
            data = json.loads(resp.read().decode())
            r0 = data["results"][0]
            print("4. POST /api/v1/control/run-cycle -> Selected:", r0["selected_approach"], "| Validated:", r0["is_validated"], "| Applied to SUMO:", r0["applied_to_simulation"], "| Phase:", r0["simulation_phase_before"], "->", r0["simulation_phase_after"])

        # 5. GET /api/v1/simulation/status
        req_sim_status = urllib.request.Request("http://127.0.0.1:8005/api/v1/simulation/status")
        with urllib.request.urlopen(req_sim_status) as resp:
            data = json.loads(resp.read().decode())
            print("5. GET /api/v1/simulation/status -> Time:", data["simulation_time"], "s | Vehicles:", data["vehicle_count"], "| Phase:", data["current_phase"])

        # 6. POST /api/v1/loop/step (Deterministic stepping)
        req_loop_step = urllib.request.Request(
            "http://127.0.0.1:8005/api/v1/loop/step",
            data=json.dumps({"steps": 3}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_loop_step) as resp:
            steps_data = json.loads(resp.read().decode())
            print("6. POST /api/v1/loop/step -> executed", len(steps_data), "steps | last action:", steps_data[-1]["action"], "| active:", steps_data[-1]["active_approach"])

        # 7. GET /api/v1/loop/status
        req_loop_status = urllib.request.Request("http://127.0.0.1:8005/api/v1/loop/status")
        with urllib.request.urlopen(req_loop_status) as resp:
            loop_status = json.loads(resp.read().decode())
            print("7. GET /api/v1/loop/status -> is_running:", loop_status["is_running"], "| active_approach:", loop_status["active_approach"], "| decisions_evaluated:", loop_status["total_decisions_evaluated"])

        # 8. POST /api/v1/simulation/stop
        req_stop = urllib.request.Request(
            "http://127.0.0.1:8005/api/v1/simulation/stop",
            data=json.dumps({}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_stop) as resp:
            data = json.loads(resp.read().decode())
            print("8. POST /api/v1/simulation/stop -> is_running:", data["is_running"])

        print("\nAll live HTTP endpoint verifications PASSED successfully!")

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        print("Uvicorn server stopped.")


if __name__ == "__main__":
    main()
