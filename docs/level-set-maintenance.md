# Maintaining a moving level set

[Issue 1797](https://github.com/ryancinsight/ritk/issues/1797) concerns the
four negative-inside solvers. Chan–Vese has a different sign convention and
does not use this engine.

## Choice of method

| Property | ITK sparse field | Periodic subvoxel restoration here |
| --- | --- | --- |
| Work | Update an active layer and its neighbours | Visit the volume, skipping the rate on flat stencils |
| Storage | Track layers, membership and transitions | Reuse the two f64 fields and z-slice reductions |
| Stopping | Active-layer changes | Existing whole-volume max or RMS of the PDE update |
| Geometry | Rebuild layers as the front moves | Interpolate cut edges, then extend in millimetres |

The engine measures the interval in units of its existing explicit stability
bound. It restores the field at the midpoint of each interval of
twelve such units, only if another step is needed. When a row and all its
axial neighbours have one common value, every PDE term vanishes. Such
rows are copied and contribute zero to the reduction. A mask threshold at voxel centres would discard the fraction
of a voxel already traversed. Instead, on each crossed axis the seed uses
the nearer interpolated intercept. An uncut axis contributes the centred
slope (one-sided at a boundary) to retain the normal of an oblique plane.
A zero sample stays zero. Each output takes its sign from the same input
sample. Neighbouring seeds can still move an interpolated crossing on a
curved surface.

An axis sweep in both directions sets an L1 upper bound from the seeds.
Without this step a flattened area could masquerade as a second front,
especially along a thick slice axis. Three synchronous Eikonal relaxations
improve that bound near the interface. The distance saturates far from the
front. The result is a local approximation for binary segmentation.
Use the dedicated distance filters for full quantitative distance images.

## Reference interpretation

The December report gives a minimum speed and elapsed time. It does not
supply the volume, speed profile, initial field, coefficients or ITK
stopping settings. The synthetic controls therefore have separate purposes.

* For Shape Detection with zero advection, a positive speed of 0.028 can
  slow a front without stopping it. The thin shell is a positive-speed
  escape control. With the same 2,000-iteration budget and the default
  ITK RMS tolerance of 0.02 the isotropic run stopped after 25 steps
  (1,189 inside). Disabling early stopping led to 2,000 steps and 11,883
  inside. This is a control for the stopping rule. The original run's
  settings remain unknown.
* Geodesic Active Contour adds attraction from the gradient of the speed.
  Compare the mask and its furthest extent, including the noisy long run.
  In the planar case the held front must also have advanced from its seed.
* Compare the interpolated distance on a 3 × 0.5 × 0.5 mm plane under
  axis permutations, small and large input scale and reversed sign.
* ITK chooses its own time steps. Equal iteration counts compare outcomes
  and do not establish equal elapsed physical time.

The qualification workflow generates the f32 inputs and masks with
SimpleITK 2.5.2, then passes the same bytes to the historical and current
engines. The allocation measurement covers the owned input copy, spare
field, reductions and scheduler. The precomputed feature map and fixture
are outside the measurement. It records incremental live heap and allocation
calls, not operating-system RSS. Timings alternate order after warm-up
on one runner and use the median of five 96³ runs, both 40 steps without advection and 160 steps
with advection around a Gaussian edge.

## Provider handoff

[Atlas decision 9](https://github.com/ryancinsight/atlas/blob/main/docs/coordination/v1-release/roadmap.md)
assigns these kernels to Coeus using Gaia spacing.
[Coeus 758](https://github.com/ryancinsight/Coeus/issues/758) follows
[757](https://github.com/ryancinsight/Coeus/issues/757). RITK currently
pins coeus-ops 0.17. The existing ritk-filter crossing and fast-marching
calculations remain the common CPU implementation here.

On adopting the provider, map the physical z, y, x axes explicitly.
Pass the two buffers, sign convention and spacing, with no tensor copy
per step. Replace the interpolation, extension, Eikonal and upwind kernels
together after the anisotropy, sign, capture, topology, memory and timing
tests pass. Keep schedule, convergence, feature construction and mask
polarity in RITK. An exact binary Euclidean transform has different seeds.
It cannot replace subvoxel interpolation.
