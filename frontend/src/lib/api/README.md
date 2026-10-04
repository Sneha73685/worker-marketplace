# `lib/api`

This is the **only** boundary between UI code (`pages/`, `components/`) and
data. Pages and components must call functions exported from here — they
must never import files under `lib/mock-data/` directly.

Today every function in this folder is mock-backed and synchronous: it
returns data held in memory, shaped like the canonical schemas in
`canonical-architecture.md` §5. There is no network call anywhere in this
folder.

When a real backend exists (`demo/app.py`, milestone M11), the functions
in this folder — and only these functions — will change to call it. Their
call sites in `pages/` and `components/` should not need to change shape
beyond awaiting a promise. Until then, nothing here talks to a server, a
file on disk, or any Python module.
