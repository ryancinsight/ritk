# Measured Enhanced PET rejection and display values

Balcerzyk M. [FDG and NaBF4 PET DICOM files of rat thyroid tumor study](https://doi.org/10.5281/zenodo.3968290)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Use Python 3.13,
pydicom 3.0.2 and NumPy 2.6.0. Keep the original ZIP outside the checkout.
The [oracle](verify.py) pins its SHA-256 and each unmodified DICOM member.

```sh
curl -fL https://zenodo.org/api/records/3968290/files/BF4FDGrat0121.zip/content -o "$DATA/study.zip"
cargo build --locked -p ritk-snap --bin asterslice --example qualify_pmod
BIN="${CARGO_TARGET_DIR:-target}/debug"
python scripts/qualify_pet/pmod/verify.py "$BIN/asterslice" "$BIN/examples/qualify_pmod" "$DATA/study.zip"
```

PMOD 3.302 wrote both PET objects as DERIVED. Frame k has dimension
indices [k, 1] for stack and time. Reference time is 916 seconds into
a 1,832-second acquisition. Elapsed times since injection are 2,318 and
8,458 seconds. The nominal CT planes run in reverse. Matching counts
and positions cannot establish registration across distinct studies
with empty CT frame references.

The [reader check](../../../crates/ritk-snap/examples/qualify_pmod.rs)
passes the original Part 10 allocation to the strict scanner, checks
the retained allocation and decodes its contents. On the readable object
it requires cancellation to stop decoding, then repeats the decode after
the guard drops. It bounds input to one object and output to two display-width
carriers plus a packed mask. At 1,078 frames, all 126,087,192 display
values match the independent per-plane transform by SHA-256. The exact
workspace fits and one byte less fails. UCUM `{SUV}` leaves normalization
unspecified. No SUVbw volume is available. At 1,180 frames the declared
[concatenation total](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.16.html)
of one triggers rejection.

The original 0.20.0 desktop stopped at its 64 MiB member limit before
registration. The desktop now chooses a 320 MiB parser budget automatically
for native files. No launch flag is needed. Keep the shared parser,
browser and preview limits unchanged. Require the specific refusal in both
orders, empty standard output, no capture and unchanged source hashes.
The 1,078-frame pair lacks a shared spatial reference. The 1,180-frame
object has an invalid concatenation total even before its two output
buffers would exceed 1 GiB. Neither case qualifies scanner export.
Dispatch AsterSlice Windows registration with `pmod=true` to publish
the two aggregate results. [Scanner qualification remains open](https://github.com/ryancinsight/ritk/issues/1929).

The [package check](portable.sh) runs against the app extracted from
the Apple silicon ZIP and the inventory-verified Windows executable.
It overlaps the download with the native fixture suite. Either failure
blocks publication. Both jobs retain the aggregate results in their logs.
The source images stay outside the package and evidence directories.

On Linux, repeat the two CT-first attempts in separate concurrent native
processes. Run `python scripts/qualify_pet/pmod/pressure.py "$BIN/asterslice" "$DATA/study.zip"`.
This check reuses the exact diagnostics and hashes. It samples both resident
sets every 50 ms, requires overlap above 64 MiB per process and reports a
combined peak and elapsed wall times. The paired RSS at that peak follows
the frame-count order. Each process can reach its own maximum at a different
time. The check also integrates the sampled sum over the actual monotonic
intervals with the trapezoid rule. MiB-seconds capture both resident memory
and how long the images stay live. The 3 GiB regression threshold applies
only to these two pinned inputs. Sampling can miss brief spikes and counts
shared pages in both processes. The test creates separate temporary folders
and leaves the original archive unchanged.
