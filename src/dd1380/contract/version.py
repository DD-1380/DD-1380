"""Published component versions. Outputs echo these; nothing else selects behavior."""

CONTRACT_VERSION = "1"

SCAN_VERSION = "1"
ALIGN_VERSION = "1"
CHECKBOX_VERSION = "1"
TEXT_VERSION = "1"
DIAGRAM_VERSION = "1"
JOB_VERSION = "1"

# What "the reference matches its declared aspect" means in the publisher.
ASPECT_TOLERANCE = 0.02

# Geometry smaller than this has no positive area.
MIN_AREA = 1e-8
