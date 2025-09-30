"""
MCP (Model Context Protocol) integrations for external data sources
"""

from .weather_mcp import WeatherMCPClient

__all__ = ["WeatherMCPClient"]