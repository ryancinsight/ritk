ITK `BinaryDilateImageFilter` parity.

Expands each foreground voxel into the neighbourhood defined by `radius`.

`foreground` is the shared `ritk_filter::Foreground` predicate (#1623):
`Foreground::BINARY_MASK` (`v > 0.5`) keeps a `255`-valued mask, while
`Foreground::Exactly` is ITK's equality on `ForegroundValue`.
