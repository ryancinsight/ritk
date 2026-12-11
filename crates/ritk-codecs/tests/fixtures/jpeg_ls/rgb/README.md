These 13 × 9 RGB JPEG-LS codestreams and pixel-interleaved little-endian
16-bit sample oracles were generated with CharLS 2.4.2 (commit
`36dd3307e070d8fbc765c3ba890b7e681046fa39`). No clinical data is used.
Modes 0, 1 and 2 are separate scans, line interleave and sample interleave.
The 12-bit streams use NEAR=2 and use CharLS reconstruction as the sample
oracle. The lossless streams are independently checked against encoder input.

Compile `generate.cpp` as C++17 with the CharLS include path and library,
then run it with the output directory as its only argument. CharLS is a
fixture generator only, not a RITK build or runtime dependency.

The high-NEAR 8-bit reconstruction uses NEAR=100 to cover default
thresholds that exceed MAXVAL before the standard fallback is applied.

Mixed two-component plus singleton lossless scans were generated and verified
with CharLS 3.0.0 revision `71019a64997c74654b2f5f6100a5ebb4ae270c69` using
`generate_mixed.cpp` (C++20). All four layouts produce the same oracle
(`rgb8-mixed.rgb16le`), so only one copy of that oracle is stored.
