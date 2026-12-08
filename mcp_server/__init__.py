"""
Read-only MCP server that exposes Aether's analysis to Claude.

tools.py holds plain functions (testable without MCP); server.py registers
them as MCP tools over stdio. Nothing here trains a model, logs a prediction,
resolves a prediction log, or writes to storage/.
"""
