# `instruments`

Hand-rolled SVG/CSS instruments — no chart library. Data volumes are
per-task or per-seed scale.

Rules every instrument follows:

- **Honest geometry.** Marks are drawn to one scale; bars are exact counts
  (`BootstrapDistribution` draws a non-empty bin at ≥1px so it is not
  invisible — no other minimum); nothing is smoothed, clipped or rescaled
  to hide a value (out-of-range estimates sit at their true position).
- **Text equivalent always.** Each chart has a plain-language caption /
  summary and, where it shows values, a table view (`ChartTableToggle`) or
  is itself a real `<table>` (`PartitionMatrix`, `BehaviorFunnel`).
- **Keyboard.** Selection-driving instruments are one tab stop
  (`RankLadder`, `ExposureLadder` via `SelectableList`; `RankShift` and
  `PoolSizeStrip` take arrow keys on the focused chart).
- **Color carries meaning, never alone.** signal = model, uncertainty =
  propensity/CI/bootstrap, bias = exposure divergence, structural = axes.
  States use shapes (`ExposureMarker`, `TaskSupportStrip`) plus text.
- **Not comparable ⇒ not on one axis.** B0 and B1 raw scores never share a
  scale (`SeedTrace` small multiples); each estimator's CI in the
  Inference tabs is printed as numbers rather than drawn on a shared axis.
- **Labels never below 12px** — SVGs render at 1:1 inside a scroll area
  (`ui/ScrollArea`, focusable only while it overflows) instead of scaling
  down.
- Non-component helpers live in `helpers.ts` / `ticks.ts`.
