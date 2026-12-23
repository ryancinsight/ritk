# Windows GPU projection preview

In Windows PowerShell, enable interactive rendering for one session with a
local scalar study. Replace the example path with your own folder.

```powershell
$env:RITK_NATIVE_GPU = "1"
.\AsterSlice.exe "C:\Studies\Phantom" --metis-native --metis-native-layout orthogonal-with-vr
Remove-Item Env:RITK_NATIVE_GPU
```

Change opacity with the 3%, 6% and 12% buttons in the fourth pane.
For axial maximum intensity projection use `orthogonal-with-mip`.
The initial frame uses the CPU. Subsequent eligible updates use GPU
readback. The projection clears while the next frame is pending so the
viewer cannot show an old projection as current. Capture mode, unsupported
acquisitions and other slab modes retain CPU rendering. A device failure
or five-second readback timeout returns the session to CPU rendering.

## Registered PET

Open a pane menu in a workspace with calibrated secondary PET. Select
**PET Hot** or **PET Gray** beside Labels to toggle the palette. The button
shows the current setting. The change applies to calibrated PET layers
in that pane, including fused overlays. Primary windowing, SUVbw cursor
values, labels and stored data are unchanged. Reopening restores Hot.
Uncalibrated counts remain uncalibrated.

## What the performance checks measure

The release test alternates 3% and 12% opacity on two native sessions
sharing synthetic 16 × 512 × 512 input. Each pair of settings reverses
execution order. The report records step, GPU nanoseconds, CPU nanoseconds
and maximum absolute channel difference. Timing starts with input and
ends with a completed frame. It excludes initialization, desktop event
scheduling and monitor presentation.

Each Windows memory trial starts a fresh application, opens the same
synthetic registered workspace, captures a frame and exits. Peak working
set and sampled private memory cover the application process. Neither
counter measures dedicated GPU memory.
