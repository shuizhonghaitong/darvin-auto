#!/usr/bin/env python3
"""One SUT instance for the T4 offline service test.

Run by test_vop_offline_service.py as a real subprocess. Installs the x86
stubs (fake rclpy / fake engine) and then executes the real perception
`main()` — the same entry point the evaluation shell runs — serving MCP on
MCP_PORT. Role / session / RSS telemetry is written to $T4_SIDECAR.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # perception/
sys.path.insert(0, HERE)                    # tests/

import t4_offline_stubs  # noqa: E402

t4_offline_stubs.install()

import main  # noqa: E402

main.main()
