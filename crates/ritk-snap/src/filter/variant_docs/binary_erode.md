ITK `BinaryErodeImageFilter` parity.

Erodes all foreground voxels that are not fully surrounded by foreground
within the structuring element of the given radius. Out-of-bounds voxels
are treated as background.

`foreground` is the shared `ritk_filter::Foreground` predicate (#1623):
`Foreground::BINARY_MASK` (`v > 0.5`) keeps a `255`-valued mask, while
`Foreground::Exactly` is ITK's equality on `ForegroundValue`.
