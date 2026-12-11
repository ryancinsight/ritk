These 13 × 9 RGB JPEG-LS codestreams and pixel-interleaved little-endian
16-bit sample oracles were generated with CharLS 2.4.2 (commit
`36dd3307e070d8fbc765c3ba890b7e681046fa39`). No clinical data is used.
Modes 0, 1 and 2 are separate scans, line interleave and sample interleave.
The 12-bit streams use NEAR=2 and use CharLS reconstruction as the sample
oracle. The lossless streams are independently checked against encoder input.

Compile `generate.cpp` as C++17 with the CharLS include path and library,
then run it with the output directory as its only argument. CharLS is a
fixture generator only, not a RITK build or runtime dependency.
