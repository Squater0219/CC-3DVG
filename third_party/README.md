# Frozen backbone integration

The released artifact bundle contains predictions produced by the unmodified
single-stage PV-Ground backbone. The public evaluation path numerically
re-evaluates those predictions before permitting CC-3DVG evaluation.

Dataset and backbone licenses prevent redistributing ScanNet/ScanRefer data and
pretrained weights. Place those artifacts under the paths documented in the
repository README. If predictions are regenerated, retain the validation cache
manifest: the baseline gate checks its dataset, split, preprocessing, query
count, decoder, and checkpoint metadata before evaluating it.

