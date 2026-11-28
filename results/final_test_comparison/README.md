# Final SOMBench WAC held-out test

All three methods use the same unchanged 30-epoch checkpoint and all 100 official test tiles. Configurations were chosen using validation only.

- Standard: full-image confidence 0.10
- Tiled: 256 px crops, 50% overlap, confidence 0.10 + full-image pass
- Hybrid: full-image confidence 0.10; tiled confidence 0.35; max added tile diameter 24 original-image pixels
- One-to-one mask matching at IoU >= 0.50; NOT mAP.
- Source labels are catalog-derived circular approximations.
- See frozen_protocol.json for exact checkpoint/data hashes and settings.
