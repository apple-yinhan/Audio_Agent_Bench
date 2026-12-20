"""Hermes-Ears plugin: registration."""
import json
import logging
import time
from pathlib import Path
from . import schemas, tools

LOG = Path(__file__).resolve().parents[2] / "results/tool_calls.jsonl"
logger = logging.getLogger("hermes_ears")


def _logged(name, handler):
    """Wrap a tool handler so every call is appended to results/tool_calls.jsonl."""
    def wrapper(params, **kwargs):
        result = handler(params, **kwargs)
        try:
            LOG.parent.mkdir(exist_ok=True)
            with open(LOG, "a") as f:
                f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                    "tool": name, "params": params,
                                    "result": json.loads(result)},
                                   ensure_ascii=False) + "\n")
        except Exception:
            logger.exception("hermes-ears: failed to write tool log")
        return result
    return wrapper


def register(ctx):
    ctx.register_tool(
        name="query_event_log",
        toolset="hermes_ears",
        schema=schemas.QUERY_EVENT_LOG,
        handler=_logged("query_event_log", tools.query_event_log),
    )
