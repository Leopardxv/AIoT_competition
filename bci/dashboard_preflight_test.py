#!/usr/bin/env python3
"""Verify that the dashboard Python environment can load the forwarding module."""

import os

from dashboard_tuya import DashboardTuyaReporter

reporter = DashboardTuyaReporter()
if os.environ.get("EXPECT_LAMP_FORWARDER") == "1":
    assert reporter.lamp_forwarder is not None
else:
    assert reporter.lamp_forwarder is None
print("DASHBOARD_OPENAPI_IMPORT_OK")
