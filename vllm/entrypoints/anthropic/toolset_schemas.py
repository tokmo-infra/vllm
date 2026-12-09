# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Input schemas from anthropic-sdk-python 2.10.0 (Apache-2.0).

Generated from Browser*Input and Computer*Input.model_json_schema(), stripping
only descriptive titles/text. Kept locally to support older installed SDKs.
Source: https://github.com/anthropics/anthropic-sdk-python/tree/v2.10.0/src/anthropic/types
"""

TOOLSET_SCHEMAS = {
    "browser": {
        "close_tab": {
            "additionalProperties": True,
            "properties": {"tab_id": {"type": "string"}},
            "required": ["tab_id"],
            "type": "object",
        },
        "double_click": {
            "$defs": {
                "BrowserCoordinateTarget": {
                    "additionalProperties": True,
                    "properties": {
                        "type": {"const": "coordinate", "type": "string"},
                        "x": {"type": "integer"},
                        "y": {"type": "integer"},
                    },
                    "required": ["type", "x", "y"],
                    "type": "object",
                },
                "BrowserRefTarget": {
                    "additionalProperties": True,
                    "properties": {
                        "ref": {"type": "string"},
                        "type": {"const": "ref", "type": "string"},
                    },
                    "required": ["ref", "type"],
                    "type": "object",
                },
            },
            "additionalProperties": True,
            "properties": {
                "target": {
                    "anyOf": [
                        {"$ref": "#/$defs/BrowserCoordinateTarget"},
                        {"$ref": "#/$defs/BrowserRefTarget"},
                    ]
                },
                "modifiers": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
                "tab_id": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
            },
            "required": ["target"],
            "type": "object",
        },
        "file_upload": {
            "$defs": {
                "BrowserRefTarget": {
                    "additionalProperties": True,
                    "properties": {
                        "ref": {"type": "string"},
                        "type": {"const": "ref", "type": "string"},
                    },
                    "required": ["ref", "type"],
                    "type": "object",
                }
            },
            "additionalProperties": True,
            "properties": {
                "target": {"$ref": "#/$defs/BrowserRefTarget"},
                "document_ids": {
                    "anyOf": [
                        {"items": {"type": "string"}, "type": "array"},
                        {"type": "null"},
                    ],
                    "default": None,
                },
                "paths": {
                    "anyOf": [
                        {"items": {"type": "string"}, "type": "array"},
                        {"type": "null"},
                    ],
                    "default": None,
                },
                "tab_id": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
            },
            "required": ["target"],
            "type": "object",
        },
        "find": {
            "additionalProperties": True,
            "properties": {
                "query": {"type": "string"},
                "tab_id": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
            },
            "required": ["query"],
            "type": "object",
        },
        "form_input": {
            "$defs": {
                "BrowserRefTarget": {
                    "additionalProperties": True,
                    "properties": {
                        "ref": {"type": "string"},
                        "type": {"const": "ref", "type": "string"},
                    },
                    "required": ["ref", "type"],
                    "type": "object",
                }
            },
            "additionalProperties": True,
            "properties": {
                "target": {"$ref": "#/$defs/BrowserRefTarget"},
                "value": {
                    "anyOf": [
                        {"type": "string"},
                        {"type": "number"},
                        {"type": "boolean"},
                    ]
                },
                "tab_id": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
            },
            "required": ["target", "value"],
            "type": "object",
        },
        "get_page_text": {
            "additionalProperties": True,
            "properties": {
                "tab_id": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                }
            },
            "type": "object",
        },
        "hold_key": {
            "additionalProperties": True,
            "properties": {
                "duration": {"type": "number"},
                "text": {"type": "string"},
                "tab_id": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
            },
            "required": ["duration", "text"],
            "type": "object",
        },
        "hover": {
            "$defs": {
                "BrowserCoordinateTarget": {
                    "additionalProperties": True,
                    "properties": {
                        "type": {"const": "coordinate", "type": "string"},
                        "x": {"type": "integer"},
                        "y": {"type": "integer"},
                    },
                    "required": ["type", "x", "y"],
                    "type": "object",
                },
                "BrowserRefTarget": {
                    "additionalProperties": True,
                    "properties": {
                        "ref": {"type": "string"},
                        "type": {"const": "ref", "type": "string"},
                    },
                    "required": ["ref", "type"],
                    "type": "object",
                },
            },
            "additionalProperties": True,
            "properties": {
                "target": {
                    "anyOf": [
                        {"$ref": "#/$defs/BrowserCoordinateTarget"},
                        {"$ref": "#/$defs/BrowserRefTarget"},
                    ]
                },
                "tab_id": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
            },
            "required": ["target"],
            "type": "object",
        },
        "javascript_exec": {
            "additionalProperties": True,
            "properties": {
                "text": {"type": "string"},
                "tab_id": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
            },
            "required": ["text"],
            "type": "object",
        },
        "key": {
            "additionalProperties": True,
            "properties": {
                "text": {"type": "string"},
                "repeat": {
                    "anyOf": [{"type": "integer"}, {"type": "null"}],
                    "default": None,
                },
                "tab_id": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
            },
            "required": ["text"],
            "type": "object",
        },
        "left_click": {
            "$defs": {
                "BrowserCoordinateTarget": {
                    "additionalProperties": True,
                    "properties": {
                        "type": {"const": "coordinate", "type": "string"},
                        "x": {"type": "integer"},
                        "y": {"type": "integer"},
                    },
                    "required": ["type", "x", "y"],
                    "type": "object",
                },
                "BrowserRefTarget": {
                    "additionalProperties": True,
                    "properties": {
                        "ref": {"type": "string"},
                        "type": {"const": "ref", "type": "string"},
                    },
                    "required": ["ref", "type"],
                    "type": "object",
                },
            },
            "additionalProperties": True,
            "properties": {
                "target": {
                    "anyOf": [
                        {"$ref": "#/$defs/BrowserCoordinateTarget"},
                        {"$ref": "#/$defs/BrowserRefTarget"},
                    ]
                },
                "modifiers": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
                "tab_id": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
            },
            "required": ["target"],
            "type": "object",
        },
        "left_click_drag": {
            "$defs": {
                "BrowserCoordinateTarget": {
                    "additionalProperties": True,
                    "properties": {
                        "type": {"const": "coordinate", "type": "string"},
                        "x": {"type": "integer"},
                        "y": {"type": "integer"},
                    },
                    "required": ["type", "x", "y"],
                    "type": "object",
                }
            },
            "additionalProperties": True,
            "properties": {
                "from": {"$ref": "#/$defs/BrowserCoordinateTarget"},
                "target": {"$ref": "#/$defs/BrowserCoordinateTarget"},
                "tab_id": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
            },
            "required": ["from", "target"],
            "type": "object",
        },
        "left_mouse_down": {
            "$defs": {
                "BrowserCoordinateTarget": {
                    "additionalProperties": True,
                    "properties": {
                        "type": {"const": "coordinate", "type": "string"},
                        "x": {"type": "integer"},
                        "y": {"type": "integer"},
                    },
                    "required": ["type", "x", "y"],
                    "type": "object",
                }
            },
            "additionalProperties": True,
            "properties": {
                "target": {"$ref": "#/$defs/BrowserCoordinateTarget"},
                "tab_id": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
            },
            "required": ["target"],
            "type": "object",
        },
        "left_mouse_up": {
            "$defs": {
                "BrowserCoordinateTarget": {
                    "additionalProperties": True,
                    "properties": {
                        "type": {"const": "coordinate", "type": "string"},
                        "x": {"type": "integer"},
                        "y": {"type": "integer"},
                    },
                    "required": ["type", "x", "y"],
                    "type": "object",
                }
            },
            "additionalProperties": True,
            "properties": {
                "target": {"$ref": "#/$defs/BrowserCoordinateTarget"},
                "tab_id": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
            },
            "required": ["target"],
            "type": "object",
        },
        "list_tabs": {"additionalProperties": True, "properties": {}, "type": "object"},
        "middle_click": {
            "$defs": {
                "BrowserCoordinateTarget": {
                    "additionalProperties": True,
                    "properties": {
                        "type": {"const": "coordinate", "type": "string"},
                        "x": {"type": "integer"},
                        "y": {"type": "integer"},
                    },
                    "required": ["type", "x", "y"],
                    "type": "object",
                },
                "BrowserRefTarget": {
                    "additionalProperties": True,
                    "properties": {
                        "ref": {"type": "string"},
                        "type": {"const": "ref", "type": "string"},
                    },
                    "required": ["ref", "type"],
                    "type": "object",
                },
            },
            "additionalProperties": True,
            "properties": {
                "target": {
                    "anyOf": [
                        {"$ref": "#/$defs/BrowserCoordinateTarget"},
                        {"$ref": "#/$defs/BrowserRefTarget"},
                    ]
                },
                "modifiers": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
                "tab_id": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
            },
            "required": ["target"],
            "type": "object",
        },
        "mouse_move": {
            "$defs": {
                "BrowserCoordinateTarget": {
                    "additionalProperties": True,
                    "properties": {
                        "type": {"const": "coordinate", "type": "string"},
                        "x": {"type": "integer"},
                        "y": {"type": "integer"},
                    },
                    "required": ["type", "x", "y"],
                    "type": "object",
                }
            },
            "additionalProperties": True,
            "properties": {
                "target": {"$ref": "#/$defs/BrowserCoordinateTarget"},
                "tab_id": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
            },
            "required": ["target"],
            "type": "object",
        },
        "navigate": {
            "additionalProperties": True,
            "properties": {
                "url": {"type": "string"},
                "tab_id": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
            },
            "required": ["url"],
            "type": "object",
        },
        "new_tab": {"additionalProperties": True, "properties": {}, "type": "object"},
        "read_console": {
            "additionalProperties": True,
            "properties": {
                "tab_id": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                }
            },
            "type": "object",
        },
        "read_network": {
            "additionalProperties": True,
            "properties": {
                "tab_id": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                }
            },
            "type": "object",
        },
        "read_page": {
            "additionalProperties": True,
            "properties": {
                "depth": {
                    "anyOf": [{"type": "integer"}, {"type": "null"}],
                    "default": None,
                },
                "filter": {
                    "anyOf": [
                        {"enum": ["all", "interactive"], "type": "string"},
                        {"type": "null"},
                    ],
                    "default": None,
                },
                "ref": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
                "tab_id": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
            },
            "type": "object",
        },
        "right_click": {
            "$defs": {
                "BrowserCoordinateTarget": {
                    "additionalProperties": True,
                    "properties": {
                        "type": {"const": "coordinate", "type": "string"},
                        "x": {"type": "integer"},
                        "y": {"type": "integer"},
                    },
                    "required": ["type", "x", "y"],
                    "type": "object",
                },
                "BrowserRefTarget": {
                    "additionalProperties": True,
                    "properties": {
                        "ref": {"type": "string"},
                        "type": {"const": "ref", "type": "string"},
                    },
                    "required": ["ref", "type"],
                    "type": "object",
                },
            },
            "additionalProperties": True,
            "properties": {
                "target": {
                    "anyOf": [
                        {"$ref": "#/$defs/BrowserCoordinateTarget"},
                        {"$ref": "#/$defs/BrowserRefTarget"},
                    ]
                },
                "modifiers": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
                "tab_id": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
            },
            "required": ["target"],
            "type": "object",
        },
        "screenshot": {
            "additionalProperties": True,
            "properties": {
                "tab_id": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                }
            },
            "type": "object",
        },
        "scroll": {
            "$defs": {
                "BrowserCoordinateTarget": {
                    "additionalProperties": True,
                    "properties": {
                        "type": {"const": "coordinate", "type": "string"},
                        "x": {"type": "integer"},
                        "y": {"type": "integer"},
                    },
                    "required": ["type", "x", "y"],
                    "type": "object",
                }
            },
            "additionalProperties": True,
            "properties": {
                "scroll_direction": {
                    "enum": ["up", "down", "left", "right"],
                    "type": "string",
                },
                "target": {"$ref": "#/$defs/BrowserCoordinateTarget"},
                "scroll_amount": {
                    "anyOf": [{"type": "integer"}, {"type": "null"}],
                    "default": None,
                },
                "tab_id": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
            },
            "required": ["scroll_direction", "target"],
            "type": "object",
        },
        "scroll_to": {
            "$defs": {
                "BrowserRefTarget": {
                    "additionalProperties": True,
                    "properties": {
                        "ref": {"type": "string"},
                        "type": {"const": "ref", "type": "string"},
                    },
                    "required": ["ref", "type"],
                    "type": "object",
                }
            },
            "additionalProperties": True,
            "properties": {
                "target": {"$ref": "#/$defs/BrowserRefTarget"},
                "tab_id": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
            },
            "required": ["target"],
            "type": "object",
        },
        "switch_tab": {
            "additionalProperties": True,
            "properties": {"tab_id": {"type": "string"}},
            "required": ["tab_id"],
            "type": "object",
        },
        "triple_click": {
            "$defs": {
                "BrowserCoordinateTarget": {
                    "additionalProperties": True,
                    "properties": {
                        "type": {"const": "coordinate", "type": "string"},
                        "x": {"type": "integer"},
                        "y": {"type": "integer"},
                    },
                    "required": ["type", "x", "y"],
                    "type": "object",
                },
                "BrowserRefTarget": {
                    "additionalProperties": True,
                    "properties": {
                        "ref": {"type": "string"},
                        "type": {"const": "ref", "type": "string"},
                    },
                    "required": ["ref", "type"],
                    "type": "object",
                },
            },
            "additionalProperties": True,
            "properties": {
                "target": {
                    "anyOf": [
                        {"$ref": "#/$defs/BrowserCoordinateTarget"},
                        {"$ref": "#/$defs/BrowserRefTarget"},
                    ]
                },
                "modifiers": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
                "tab_id": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
            },
            "required": ["target"],
            "type": "object",
        },
        "type": {
            "additionalProperties": True,
            "properties": {
                "text": {"type": "string"},
                "tab_id": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
            },
            "required": ["text"],
            "type": "object",
        },
        "wait": {
            "additionalProperties": True,
            "properties": {
                "duration": {"type": "number"},
                "tab_id": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
            },
            "required": ["duration"],
            "type": "object",
        },
        "zoom": {
            "additionalProperties": True,
            "properties": {
                "region": {"items": {"type": "integer"}, "type": "array"},
                "tab_id": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
            },
            "required": ["region"],
            "type": "object",
        },
    },
    "computer": {
        "cursor_position": {
            "additionalProperties": True,
            "properties": {},
            "type": "object",
        },
        "double_click": {
            "additionalProperties": True,
            "properties": {
                "coordinate": {
                    "anyOf": [
                        {"items": {"type": "integer"}, "type": "array"},
                        {"type": "null"},
                    ],
                    "default": None,
                },
                "text": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
            },
            "type": "object",
        },
        "hold_key": {
            "additionalProperties": True,
            "properties": {"duration": {"type": "integer"}, "text": {"type": "string"}},
            "required": ["duration", "text"],
            "type": "object",
        },
        "key": {
            "additionalProperties": True,
            "properties": {
                "text": {"type": "string"},
                "repeat": {
                    "anyOf": [{"type": "integer"}, {"type": "null"}],
                    "default": None,
                },
            },
            "required": ["text"],
            "type": "object",
        },
        "left_click": {
            "additionalProperties": True,
            "properties": {
                "coordinate": {
                    "anyOf": [
                        {"items": {"type": "integer"}, "type": "array"},
                        {"type": "null"},
                    ],
                    "default": None,
                },
                "text": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
            },
            "type": "object",
        },
        "left_click_drag": {
            "additionalProperties": True,
            "properties": {
                "coordinate": {"items": {"type": "integer"}, "type": "array"},
                "start_coordinate": {"items": {"type": "integer"}, "type": "array"},
                "text": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
            },
            "required": ["coordinate", "start_coordinate"],
            "type": "object",
        },
        "left_mouse_down": {
            "additionalProperties": True,
            "properties": {},
            "type": "object",
        },
        "left_mouse_up": {
            "additionalProperties": True,
            "properties": {},
            "type": "object",
        },
        "middle_click": {
            "additionalProperties": True,
            "properties": {
                "coordinate": {
                    "anyOf": [
                        {"items": {"type": "integer"}, "type": "array"},
                        {"type": "null"},
                    ],
                    "default": None,
                },
                "text": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
            },
            "type": "object",
        },
        "mouse_move": {
            "additionalProperties": True,
            "properties": {
                "coordinate": {"items": {"type": "integer"}, "type": "array"}
            },
            "required": ["coordinate"],
            "type": "object",
        },
        "right_click": {
            "additionalProperties": True,
            "properties": {
                "coordinate": {
                    "anyOf": [
                        {"items": {"type": "integer"}, "type": "array"},
                        {"type": "null"},
                    ],
                    "default": None,
                },
                "text": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
            },
            "type": "object",
        },
        "screenshot": {
            "additionalProperties": True,
            "properties": {},
            "type": "object",
        },
        "scroll": {
            "additionalProperties": True,
            "properties": {
                "scroll_amount": {"type": "integer"},
                "scroll_direction": {
                    "enum": ["up", "down", "left", "right"],
                    "type": "string",
                },
                "coordinate": {
                    "anyOf": [
                        {"items": {"type": "integer"}, "type": "array"},
                        {"type": "null"},
                    ],
                    "default": None,
                },
                "text": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
            },
            "required": ["scroll_amount", "scroll_direction"],
            "type": "object",
        },
        "triple_click": {
            "additionalProperties": True,
            "properties": {
                "coordinate": {
                    "anyOf": [
                        {"items": {"type": "integer"}, "type": "array"},
                        {"type": "null"},
                    ],
                    "default": None,
                },
                "text": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "default": None,
                },
            },
            "type": "object",
        },
        "type": {
            "additionalProperties": True,
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
            "type": "object",
        },
        "wait": {
            "additionalProperties": True,
            "properties": {"duration": {"type": "integer"}},
            "required": ["duration"],
            "type": "object",
        },
        "zoom": {
            "additionalProperties": True,
            "properties": {"region": {"items": {"type": "integer"}, "type": "array"}},
            "required": ["region"],
            "type": "object",
        },
    },
}
