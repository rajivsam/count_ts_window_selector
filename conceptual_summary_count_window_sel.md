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

## Step 2: Select the micro-window

The second API treats the user-approved active interval as the working day. It tests candidate sampling widths, such as 1, 2, or 3 hours, only inside that interval.

The candidate windows are checked for:

- enough complete observations;
- a sufficiently high event rate;
- a low enough proportion of zero counts; and
- compatibility with Poisson equidispersion using the Fano factor.

A micro-window cannot cross the end of one active period and continue into the next day.

For example, with an active window of `08:00-23:00` and a 2-hour micro-window, each date starts again at 08:00. The active interval is 15 hours long, so 2-hour windows leave one hour at the end. The default policy rejects that width. If a partial-window policy is explicitly selected, the final sample must be labeled `22:00-23:00`, reported as partial, and excluded from Fano calculations.

This behavior is the **day reset policy**. Every date begins a new partition at the active-window start. Inactive overnight time is never carried into the next partition.

## Macro-horizons

A macro-horizon is the number of calendar dates grouped for one evaluation. A 7-day horizon means seven daily active intervals.

The active intervals remain separate. A 7-day macro-horizon does not turn seven active periods into one continuous stream, and it does not allow windows to cross from one date into the next.

Macro-horizon tuning is still used to see over how many days the micro-window result remains stable. It is a separate question from choosing the active window.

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

The main output is a transparent sequence: identify the operational day, let the user approve it, select the sampling window inside it, and export the resulting daily counts and intensities without hiding inactive or excluded activity.
