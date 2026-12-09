# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adapt Anthropic-defined declarations to client-executed function tools.

This module supplies schemas, not Anthropic's hosted tool runtimes. All calls
still use the normal tool_use/tool_result round trip.
"""

import json
from copy import deepcopy
from typing import Any

from vllm.entrypoints.anthropic.toolset_schemas import TOOLSET_SCHEMAS

BUILTIN_NAMES = {
    "bash_20250124": "bash",
    "text_editor_20250124": "str_replace_editor",
    "text_editor_20250429": "str_replace_based_edit_tool",
    "text_editor_20250728": "str_replace_based_edit_tool",
    "memory_20250818": "memory",
    "browser_toolset_20260801": "browser",
    "computer_toolset_20260801": "computer",
    **{
        f"code_execution_{version}": "code_execution"
        for version in ("20250522", "20250825", "20260120", "20260521")
    },
    **{
        f"web_search_{version}": "web_search"
        for version in ("20250305", "20260209", "20260318")
    },
    **{
        f"web_fetch_{version}": "web_fetch"
        for version in ("20250910", "20260209", "20260309", "20260318")
    },
    **{
        f"tool_search_tool_{method}{version}": f"tool_search_tool_{method}"
        for method in ("regex", "bm25")
        for version in ("", "_20251119")
    },
}


def _schema(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required}


def builtin_input_schema(tool_type: str) -> dict[str, Any]:
    name = BUILTIN_NAMES[tool_type]
    string = {"type": "string"}
    integer = {"type": "integer"}
    if "_toolset_" in tool_type:
        return {"type": "object"}  # Expanded into individual members below.
    if name == "bash":
        return {
            **_schema({"command": string, "restart": {"type": "boolean"}}, []),
            "anyOf": [{"required": ["command"]}, {"required": ["restart"]}],
        }
    if name in ("str_replace_editor", "str_replace_based_edit_tool", "memory"):
        commands = ["view", "create", "str_replace", "insert"]
        if tool_type == "text_editor_20250124":
            commands.append("undo_edit")
        if name == "memory":
            commands += ["delete", "rename"]
        return _schema(
            {
                "command": {"type": "string", "enum": commands},
                "path": string,
                "file_text": string,
                "old_str": string,
                "new_str": string,
                "insert_line": integer,
                "insert_text": string,
                "old_path": string,
                "new_path": string,
                "view_range": {"type": "array", "items": integer},
            },
            ["command"],
        )
    if name == "web_fetch":
        return _schema({"url": string}, ["url"])
    if name == "code_execution":
        return _schema({"code": string}, ["code"])
    if name == "tool_search_tool_regex":
        return _schema({"pattern": string, "limit": integer}, ["pattern"])
    if name == "tool_search_tool_bm25":
        return _schema({"query": string, "limit": integer}, ["query"])
    return _schema({"query": string}, ["query"])


def normalize_builtin_tool(data: Any) -> Any:
    if not isinstance(data, dict) or data.get("type") in (None, "custom"):
        return data
    tool_type = data.get("type")
    if not isinstance(tool_type, str) or tool_type not in BUILTIN_NAMES:
        raise ValueError(f"tool type {tool_type!r} is not supported")
    result = dict(data)
    name = BUILTIN_NAMES[tool_type]
    if "_toolset_" in tool_type:
        result.setdefault("name", name)
        configs = result.get("configs")
        if configs is None:
            configs = {}
        if not isinstance(configs, dict):
            raise ValueError("toolset configs must be an object")
        for member, config in configs.items():
            if member not in TOOLSET_SCHEMAS[name]:
                raise ValueError(f"unknown {name} toolset member {member!r}")
            if config is None:
                continue
            if not isinstance(config, dict) or any(
                key not in ("enabled", "defer_loading")
                or (value is not None and not isinstance(value, bool))
                for key, value in config.items()
            ):
                raise ValueError("toolset member options must be booleans")
            if config.get("defer_loading"):
                raise ValueError("deferred toolset members are not supported")
    if result.get("name") != name:
        raise ValueError(f"tool type {tool_type!r} requires name {name!r}")
    schema = builtin_input_schema(tool_type)
    if "input_schema" in result and result["input_schema"] != schema:
        raise ValueError("predefined tool input_schema cannot be overridden")
    result["input_schema"] = schema
    return result


def builtin_tool_functions(tool: dict[str, Any]) -> list[dict[str, Any]]:
    """Keep declaration metadata while providing concrete schemas to the model."""
    tool_type = tool.get("type")
    builtin = tool_type in BUILTIN_NAMES
    metadata = {
        key: value
        for key, value in tool.items()
        if key not in ("input_schema", "description")
    }
    description = tool.get("description")
    if builtin:
        description = (
            (description + "\n" if description else "")
            + "Request this tool from the caller and wait for its tool_result. "
            "The caller executes it; declaring a tool does not execute it. "
            "Declaration: " + json.dumps(metadata, ensure_ascii=False, sort_keys=True)
        )
    function = {
        "name": tool["name"],
        "description": description,
        "parameters": tool["input_schema"],
        "strict": tool.get("strict"),
        "defer_loading": tool.get("defer_loading"),
    }
    if not isinstance(tool_type, str) or "_toolset_" not in tool_type:
        return [{"type": "function", "function": function}]
    family = tool["name"]
    configs = tool.get("configs") or {}
    default_disabled = {
        "file_upload",
        "javascript_exec",
        "read_console",
        "read_network",
    }
    functions = []
    for member, schema in TOOLSET_SCHEMAS[family].items():
        config = configs.get(member) or {}
        enabled = config.get("enabled")
        if enabled is False or (enabled is None and member in default_disabled):
            continue
        functions.append(
            {
                "type": "function",
                "function": {
                    **function,
                    "name": f"{family}__{member}",
                    "description": f"{family}.{member}. {description}",
                    "parameters": deepcopy(schema),
                    "defer_loading": config.get("defer_loading"),
                },
                "anthropic_toolset_name": family,
            }
        )
    return functions


def toolset_name_map(tools: list[Any] | None) -> dict[str, str]:
    return {
        tool.function.name: tool.anthropic_toolset_name
        for tool in tools or []
        if tool.anthropic_toolset_name is not None
    }


def tool_call_identity(name: str, toolsets: dict[str, str] | None) -> dict[str, str]:
    family = (toolsets or {}).get(name)
    if family:
        return {"name": name.removeprefix(f"{family}__"), "toolset_name": family}
    return {"name": name}
