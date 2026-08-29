"""Utility script to compile the SUMO Left-Hand Traffic intersection network using netconvert."""

import os
import subprocess
import sys
from pathlib import Path

SIM_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SIM_DIR.parent


def compile_network() -> None:
    """Run netconvert with --lefthand flag to compile intersection.net.xml."""
    # Ensure SUMO bin directory is in PATH
    sumo_home = os.environ.get("SUMO_HOME", r"C:\Program Files (x86)\Eclipse\Sumo")
    bin_dir = os.path.join(sumo_home, "bin")
    env = os.environ.copy()
    if bin_dir not in env.get("PATH", ""):
        env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")
    env["SUMO_HOME"] = sumo_home

    node_file = SIM_DIR / "intersection.nod.xml"
    edge_file = SIM_DIR / "intersection.edg.xml"
    output_file = SIM_DIR / "intersection.net.xml"

    import shutil

    netconvert_bin = shutil.which("netconvert") or shutil.which("netconvert.exe", path=bin_dir)
    if not netconvert_bin:
        netconvert_bin = os.path.join(bin_dir, "netconvert.exe")

    cmd = [
        str(netconvert_bin),
        "--node-files",
        str(node_file),
        "--edge-files",
        str(edge_file),
        "--output-file",
        str(output_file),
        "--lefthand",
    ]

    print(f"Executing: {' '.join(cmd)}")
    result = subprocess.run(cmd, env=env, capture_output=True, text=True)

    if result.returncode == 0:
        print(f"Successfully generated: {output_file}")
        if result.stdout.strip():
            print(result.stdout.strip())
    else:
        print(f"Error compiling network (code {result.returncode}):")
        print(result.stderr)
        sys.exit(result.returncode)


if __name__ == "__main__":
    compile_network()
