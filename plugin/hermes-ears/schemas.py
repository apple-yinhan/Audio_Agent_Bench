"""Tool schemas: what the LLM sees."""

import json
from pathlib import Path

# Labels the detector actually monitors: those with a calibrated threshold.
# (resolve() follows the plugin symlink back to the project root)
_THRESHOLDS = Path(__file__).resolve().parents[2] / "config/thresholds.json"
LABELS = list(json.loads(_THRESHOLDS.read_text()))

QUERY_EVENT_LOG = {
    "name": "query_event_log",
    "description": (
        "Query the home acoustic event log. Returns sound events detected by "
        "the home microphone. Only these sounds are monitored: "
        f"{', '.join(LABELS)}. If the user asks about any other sound, say that "
        "it is not monitored; do not say that it did not happen, and do not query a "
        "similar sound instead (a doorbell is not a knock). The result has "
        "the events, plus a per-label summary with the count and total "
        "duration. Use the summary for 'how many times' and 'how long' questions. "
        "For recent periods ('just now', 'in the last 10 minutes', 'in the past "
        "hour'), use last_minutes and do not guess clock times. For specific "
        "periods ('between 2pm and 4pm', 'last night'), use start and end. "
        "When answering, always mention when each event happened. "
        "The log is updated continuously, so call this tool again for every "
        "new question; never reuse earlier results or answer from memory. "
        "Use this whenever the user asks what sounds or events happened at home."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "last_minutes": {"type": "integer",
                             "description": "Look back this many minutes from now, e.g. 5, 60, 180"},
            "start": {"type": "string",
                      "description": "Start of the range: 'HH:MM' for today, or 'YYYY-MM-DD HH:MM'"},
            "end": {"type": "string",
                    "description": "End of the range: 'HH:MM' for today, or 'YYYY-MM-DD HH:MM'. Defaults to now"},
            "event_type": {"type": "string", "enum": LABELS,
                           "description": "Optional: only return this kind of event. Use it only "
                                          "if the user asked about exactly this sound"},
        },
        "required": [],
    },
}
