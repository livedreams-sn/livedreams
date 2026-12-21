"""Generate docs/obs/events.md from EVENT_CATALOG (WP16)."""

from __future__ import annotations

from pathlib import Path

from livecam.obs.schema import EVENT_CATALOG


def render_events_markdown() -> str:
    """Render deterministic Markdown documentation for all registered WP16 events."""
    lines = [
        "# LiveCam Observability Event Catalog (WP16)",
        "",
        "> Auto-generated from `livecam/obs/schema.py`. Do not edit manually; run "
        "`livecam obs generate-catalog`.",
        "",
        "| Event | Component | When | Key `inputs` | Dashboards | Alerts |",
        "|---|---|---|---|---|---|",
    ]
    for name in sorted(EVENT_CATALOG):
        spec = EVENT_CATALOG[name]
        inputs = ", ".join(f"`{k}`" for k in spec.key_inputs) or "—"
        dash = ", ".join(f"`{d}`" for d in spec.dashboards) or "—"
        alerts = ", ".join(f"`{a}`" for a in spec.alerts) or "—"
        lines.append(
            f"| `{spec.name}` | `{spec.component}` | {spec.when} | {inputs} | {dash} | {alerts} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_events_catalog(path: Path) -> Path:
    """Write the rendered catalog to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_events_markdown(), encoding="utf-8")
    return path
