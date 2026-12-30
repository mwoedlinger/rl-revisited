"""Per-book configuration for the reinforcement learning book."""

import sys

sys.path.insert(0, "/Users/matthias/.claude/skills/educational-book/toolchain")
from epub import BookMeta

META = BookMeta(
    title="Reinforcement Learning, Revisited",
    subtitle="From Bellman Equations to LLM Post-Training",
    author="Prepared for Matthias Woedlinger",
    identifier="urn:uuid:reinforcement-learning-revisited-2026",
    language="en",
    subject="Machine Learning",
    modified="2026-12-30T00:00:00Z",
)

OUTPUT_NAME = "Reinforcement_Learning_Revisited.epub"
