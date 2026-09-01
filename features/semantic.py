"""
features/semantic.py

Will own the frozen sentence-transformer used for M2's semantic_similarity
feature (canonical-architecture.md Sections 4, 14, 17): embeds task free-text
and worker (bio + tags) text separately, emits one scalar column. Semantic
embedding is feature engineering and lives here, never under models/ (an
earlier draft placed it under models/ and that was corrected -- see Section
34).

Frozen inference only, no fine-tuning. Embedding checkpoint choice is an
IMPLEMENTATION DETAIL (Section 33); determinism comes from pinning the
checkpoint/library version, not from a random seed.

Implementation deferred to milestone M5.
"""
