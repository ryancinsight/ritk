ITK `BinaryMorphologicalOpeningImageFilter` parity (erosion then dilation).

Removes bright protrusions / noise blobs smaller than the structuring element.

`foreground` is the shared `ritk_filter::Foreground` predicate (#1623):
`Foreground::BINARY_MASK` (`v > 0.5`) keeps a `255`-valued mask, while
`Foreground::Exactly` is ITK's equality on `ForegroundValue`.
