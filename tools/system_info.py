"""Read-only, non-sensitive system information tools."""

from datetime import datetime
import platform

import psutil

from core.safety import RiskClassification
from tools.registry import ToolContext, tool


@tool(
    name="current_date",
    description="Get the current local date.",
    input_schema={"type": "object", "properties": {}, "additionalProperties": False},
    risk=RiskClassification.SAFE,
)
def current_date(_context: ToolContext) -> str:
    del _context
    return datetime.now().astimezone().date().isoformat()


@tool(
    name="current_time",
    description="Get the current local time and timezone.",
    input_schema={"type": "object", "properties": {}, "additionalProperties": False},
    risk=RiskClassification.SAFE,
)
def current_time(_context: ToolContext) -> str:
    del _context
    return datetime.now().astimezone().strftime("%H:%M:%S %Z")


@tool(
    name="cpu_usage",
    description="Get current system-wide CPU utilization percentage.",
    input_schema={"type": "object", "properties": {}, "additionalProperties": False},
    risk=RiskClassification.SAFE,
)
def cpu_usage(_context: ToolContext) -> dict[str, float]:
    del _context
    return {"percent": psutil.cpu_percent(interval=0.1)}


@tool(
    name="ram_usage",
    description="Get system memory usage and capacity.",
    input_schema={"type": "object", "properties": {}, "additionalProperties": False},
    risk=RiskClassification.SAFE,
)
def ram_usage(_context: ToolContext) -> dict[str, float]:
    del _context
    memory = psutil.virtual_memory()
    return {
        "percent": memory.percent,
        "total_gb": round(memory.total / (1024**3), 2),
        "available_gb": round(memory.available / (1024**3), 2),
    }


@tool(
    name="battery_status",
    description="Get battery charge and power status if a battery is available.",
    input_schema={"type": "object", "properties": {}, "additionalProperties": False},
    risk=RiskClassification.SAFE,
)
def battery_status(_context: ToolContext) -> dict[str, float | bool | str]:
    del _context
    try:
        battery = psutil.sensors_battery()
    except (NotImplementedError, OSError):
        battery = None
    if battery is None:
        return {"available": False, "status": "No battery detected."}
    return {
        "available": True,
        "percent": battery.percent,
        "plugged_in": battery.power_plugged,
    }


@tool(
    name="operating_system_info",
    description="Get operating system name, release, version, and machine type.",
    input_schema={"type": "object", "properties": {}, "additionalProperties": False},
    risk=RiskClassification.SAFE,
)
def operating_system_info(_context: ToolContext) -> dict[str, str]:
    del _context
    return {
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "machine": platform.machine(),
    }
