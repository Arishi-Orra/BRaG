"""Render a dependency-free diagnostic chart from the realized trading ledger."""

from html import escape
from pathlib import Path

import numpy as np


def write_chart(rows, maximum: float, output: Path):
    """Show returns, drawdown and the dates on which Eq. 16 had no solution."""
    wealth = np.r_[rows.value.iloc[0], rows.next_value.to_numpy()]
    returns = 100 * (wealth / wealth[0] - 1)
    drawdown = 100 * np.r_[0.0, rows.drawdown.to_numpy()]
    dates = [rows.date.iloc[0], *rows.next_date]
    x = np.linspace(88, 955, len(wealth))

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 565" role="img">',
        "<title>BRaG portfolio return and realized drawdown</title>",
        "<desc>Dots mark decisions where the predicted barrier was infeasible.</desc>",
        '<rect width="1000" height="565" fill="#f9fafb"/>',
        '<g font-family="system-ui, sans-serif" fill="#152c40">',
    ]

    def label(left, top, value, size=14, anchor="start", bold=400):
        parts.append(
            f'<text x="{left}" y="{top}" font-size="{size}" font-weight="{bold}" '
            f'text-anchor="{anchor}">{escape(str(value))}</text>'
        )

    def plot(values, levels, top, bottom, color):
        y = np.interp(values, [levels[0], levels[-1]], [bottom, top])
        for level in levels:
            line = np.interp(level, [levels[0], levels[-1]], [bottom, top])
            parts.append(f'<path d="M88 {line} H955" stroke="#dce4e8"/>')
            label(76, line + 5, f"{level:.0f}%", anchor="end")
        points = " ".join(f"{a:.2f},{b:.2f}" for a, b in zip(x, y))
        parts.append(
            f'<polyline fill="none" points="{points}" stroke="{color}" '
            'stroke-width="2.2" stroke-linejoin="round"/>'
        )
        return y

    label(36, 40, "BRaG   /   DJI", 22, bold=700)
    label(955, 40, f"{len(rows)} decisions    ·    {dates[0]} to {dates[-1]}", anchor="end")
    label(88, 90, f"Cumulative return    {returns[-1]:+.2f}%", 18, bold=600)
    levels = np.arange(
        min(0, np.floor(returns.min() / 10)) * 10, max(1, np.ceil(returns.max() / 10)) * 10 + 1, 10
    )
    # Limit tick density even for a very large move.
    if len(levels) > 9:
        levels = np.linspace(levels[0], levels[-1], 7)
    y = plot(returns, levels, 116, 292, "#087c71")
    events = np.flatnonzero(rows["filter"].eq("infeasible").to_numpy())
    for i in events:
        parts.append(
            f'<circle cx="{x[i]:.2f}" cy="{y[i]:.2f}" r="3" fill="#bc5319">'
            f"<title>Infeasible decision on {escape(dates[i])}</title></circle>"
        )
    parts.append('<circle cx="735" cy="84" r="4" fill="#bc5319"/>')
    label(748, 89, f"Infeasible decisions ({len(events)})")
    label(88, 347, f"Maximum drawdown    {drawdown.max():.2f}%", 18, bold=600)
    bound = max(maximum * 100, 5 * np.ceil(drawdown.max() / 5))
    plot(drawdown, np.linspace(0, bound, 5), 490, 375, "#365b99")
    threshold = 375 + 115 * maximum * 100 / bound
    parts.append(f'<path d="M88 {threshold} H955" stroke="#bc5319" stroke-dasharray="6 4"/>')
    label(955, 347, f"Dashed line    {maximum:.0%} target", anchor="end")
    for i in np.linspace(0, len(x) - 1, min(6, len(x)), dtype=int):
        label(x[i], 535, dates[i], 13, "end" if i == len(x) - 1 else "middle")
    output.write_text("\n".join(parts + ["</g></svg>"]), encoding="utf-8")
