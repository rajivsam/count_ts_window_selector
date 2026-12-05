# Count Window Selection: Conceptual Summary

## The problem

Event data often has predictable quiet periods. For example, a fire service dataset may receive many events during the day but almost none overnight.

Including those quiet hours in every analysis can make the data look too sparse. It can also make the count pattern appear more variable only because active and inactive hours were mixed together.

The package therefore first asks whether activity is concentrated in a recurring part of each day.

## Step 1: Find the daily active window

The first API studies the full daily profile. It counts events in regular time slots, such as hourly slots, across all complete days.

For each time-of-day slot, it records:

- how often the slot contains events;
- the average event count; and
- whether the slot appears active on enough days.

The API then looks for a contiguous active block. It either returns a proposed active window, such as `08:00-23:00`, or raises an error recommending a hurdle or zero-inflated model when no useful active block is found.

The result also reports what would be excluded. This includes the number and proportion of events outside the proposed window. The user can review that report before deciding whether to accept the window.

The package does not silently apply the proposed window to later analysis. The user supplies the approved active window to the next API.

## Step 2: Set the candidate grids

The analyst supplies a range of candidate macro-window lengths and candidate micro-window widths. A macro-horizon is the number of dates grouped for one block. A 7-day horizon means seven separate daily active intervals.

Global horizon tuning remains available as an exploratory comparison across the dataset. The planned operational workflow does not use that global choice as a fixed authority. Each rolling increment re-estimates both H and W from its current candidate grid.

## Step 3: Estimate the macro/micro pair for the current increment

For each current start date, the package tests every supplied candidate macro horizon. A candidate macro block is split into complete calendar days, and every day's approved active period starts a new batch. Candidate micro-windows are aggregated independently within each day so no window crosses inactive overnight time.

For every `(macro window, micro window)` pair, the package pools the completed daily micro-window counts inside that one macro block. It calculates one Fano factor and its confidence interval. The pair passes when the Fano value is inside the interval and all suitability and coverage checks pass.

The package first selects the narrowest accepted micro-window. If more than one macro horizon supports that same width, it selects the macro horizon using the configured shorter- or longer-horizon preference. The result is one valid `(H, W)` pair for the current increment, plus the matching daily table.

After the increment is reported, the start advances by `roll_step`, which defaults to one calendar day. The package does not carry the previous H or W forward as an answer. It evaluates the complete candidate `(H, W)` grid again on the new data. The selected macro length and micro width may therefore change.

If no candidate pair passes the Fano confidence rule, that increment returns `no_reliable_pair` and no recommended daily table. The overlap between rolled increments is retained as an operational evaluation choice, not treated as independent statistical replication.

## Daily count export

The daily export has one row per date. Its columns are labeled by their actual time periods rather than by generic names.

For example:

```text
date,08:00-10:00,10:00-12:00,12:00-14:00,...
```

Zero counts inside the active window are retained. Inactive periods outside the active window are not created as operational columns. Their original activity is described in the active-window screening report.

## TSEDA intensity export

The TSEDA export uses the selected micro-window as its sampling period within the approved daily active window.

It contains:

- `window_midpoint`: the midpoint of the sampled interval; and
- `arrival_intensity`: the event count divided by the window duration.

Samples restart at the active-window boundary on each date. The export does not synthesize overnight samples, and a plot must not connect a late sample on one day to an early sample on the next day through inactive time.

## What the result means

A passing Fano result means that the selected counts are compatible with Poisson equidispersion at that scale. It does not prove that the full point process is Poisson.

The main output is a transparent sequence: identify the operational day, approve it, evaluate candidate H and W values on the current data, select the narrowest Fano-compatible W and a supporting H, export that increment, advance by the configured roll step, and re-estimate both H and W without hiding inactive or excluded activity.
