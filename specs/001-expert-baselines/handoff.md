---
id: 001-expert-baselines
status: in-progress
---

How well do the standard and compact experts detect vehicles and classify
vehicle presence when trained independently on single-class LTDv2?

Reproduce the paper's standard expert baseline and extend the compact profile
to LTDv2. Use only LTDv2 for training, validation and testing. Retain each
pair's initial backbone, selected checkpoints and evidence for later merging.
