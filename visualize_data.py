#!/usr/bin/env python3
"""Utilities for visualizing one or multiple stock DataFrames with matplotlib."""

from __future__ import annotations

from collections.abc import Iterable

import matplotlib.pyplot as plt
import pandas as pd


DataFrameInput = pd.DataFrame | Iterable[pd.DataFrame]


def _normalize_dataframes(dataframes: DataFrameInput) -> list[pd.DataFrame]:
    """Normalize input to a list of DataFrames."""
    if isinstance(dataframes, pd.DataFrame):
        return [dataframes]

    normalized = list(dataframes)
    if not normalized:
        raise ValueError("No DataFrames were provided.")

    for idx, df in enumerate(normalized):
        if not isinstance(df, pd.DataFrame):
            raise TypeError(
                f"Item at index {idx} is not a pandas DataFrame: {type(df).__name__}"
            )
    return normalized


def plot_dataframes(
    dataframes: DataFrameInput,
    x_col: str = "timestamp",
    y_col: str = "close",
    labels: list[str] | None = None,
    title: str | None = None,
    figsize: tuple[int, int] = (12, 6),
) -> tuple[plt.Figure, plt.Axes]:
    """Plot one or multiple DataFrames and return the matplotlib figure + axes.

    Args:
        dataframes: A single DataFrame or an iterable of DataFrames.
        x_col: Column to use on the x-axis (default: ``timestamp``).
        y_col: Column to use on the y-axis (default: ``close``).
        labels: Optional labels for each DataFrame curve.
        title: Optional chart title.
        figsize: Matplotlib figure size.

    Returns:
        tuple(fig, ax): Matplotlib Figure and Axes objects.
    """
    dfs = _normalize_dataframes(dataframes)

    if labels is not None and len(labels) != len(dfs):
        raise ValueError("Length of labels must match number of DataFrames.")

    fig, ax = plt.subplots(figsize=figsize)

    for idx, df in enumerate(dfs):
        if x_col not in df.columns:
            raise ValueError(f"Missing x column '{x_col}' in DataFrame index {idx}.")
        if y_col not in df.columns:
            raise ValueError(f"Missing y column '{y_col}' in DataFrame index {idx}.")

        plot_df = df[[x_col, y_col]].copy().dropna(subset=[x_col, y_col])
        plot_df[x_col] = pd.to_datetime(plot_df[x_col], errors="ignore")
        plot_df = plot_df.sort_values(x_col)

        curve_label = labels[idx] if labels else f"df_{idx + 1}"
        ax.plot(plot_df[x_col], plot_df[y_col], label=curve_label)

    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title(title or f"{y_col} over {x_col}")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()

    return fig, ax
