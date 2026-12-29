# AsterSlice DICOM anonymization manual

**0.19.1 preview · CT and MRI · Authorized local use**

[Download the desktop preview](https://github.com/ryancinsight/ritk/releases/tag/asterslice-v0.19.1)
or the [illustrated PDF](https://github.com/ryancinsight/ritk/releases/download/asterslice-v0.19.1/AsterSlice-0.19.1-Anonymization-Manual.pdf).
Pages 5–10 show how to code a study, review masks, reopen a copy and compare Basic and Strict profiles. For 0.12.1,
follow the [instructions for that version](https://github.com/ryancinsight/ritk/blob/4aa339716f7ff967f0adc188a22d8d0ad51ce233/docs/manual/dicom-workflow.md).

Use **Anonymize → Anonymize study...** to make a separate coded copy of one
CT or MRI study. AsterSlice detects the image type and applies one assigned
code to every image. The originals stay untouched.

**Check permission first.** The copy retains known study dates and times
and preserves decoded pixel values unless you turn on masking. The SUNRISE-II
trial instructions specify CT. MRI support here is for preparation and planning
review. Confirm permission before transferring a copy.

**Working with JPEG 2000?** Use the same study command. AsterSlice
automatically converts supported lossless and lossy JPEG 2000 images to
uncompressed DICOM. **Review only** means keep the whole copy local.
Request the original acquisition for delivery or treatment planning.
[Check the encoding and see an example](#automatic-conversion-to-uncompressed-dicom).

## Open and inspect one study

On Windows, the viewer opens without a console. To collect diagnostics,
run `./asterslice.exe --console` in PowerShell.

1. On the approved workstation, choose **File → Open Study...**. Open the
   complete source image folder. Keep plans, reports, videos and the subject
   key separate. Never upload identifiable files to a demonstration site.
2. While the counters advance, select a ready series and scroll through it.
   Before exporting, wait for loading to finish and compare the series and
   image counts with the source inventory. Inspect every slice and scout for identifying text or
   recognizable features. Resolve missing images before export.
3. Select a populated pane. Choose **Anonymize → Anonymize study...**.
   Check the detected modality and series count. Include one modality per
   study. Resolve any mismatch with the source before export.

![The first menu item starts anonymization for CT or MRI](images/study-anonymization-menu.png)

**Practice with either public MRI-DIR folder.** The [CT example](../../test_data/3_head_ct_mridir/DICOM)
has 409 images. The [T2 MRI example](../../test_data/2_head_mri_t2/DICOM)
has 94. Each contains one series. Three viewing panes show different planes
through the same volume. Read the image count in the series list.

## Mask burned-in text

In **Anonymize → Anonymize study...**, click **Mask burned-in text** or press
**F2**. The switch starts **Off** and also controls **Advanced...** exports in
this session. Changing it keeps the typed code and resets confirmation.

- **Off** preserves the [decoded image values across conversion](#automatic-conversion-to-uncompressed-dicom), including any text inside the image.
- **On** scans every retained frame for text-like strokes. Local OCR reads
  likely text and selects patient fields, dates and record numbers. It runs
  independently of strokes on projection images. On unflagged CT, MRI, PET
  and ultrasound, frames without candidates skip recognition. AsterSlice
  keeps recognized strings in memory only during detection. It overwrites
  selected rectangles in the copy and reports region and frame counts.
- **Review each frame** starts off. With masking on, click the second row
  or press **F3** to check every frame before completing the export, including
  those without detected text. Drag across the source to add a mask. Click
  an existing mask to remove it. **Space** toggles the filled preview, **R**
  restores the proposals for this frame, and **Enter** accepts this frame.
  **Esc** cancels the entire export. To change a previously accepted frame,
  cancel and start again.
- Desktop shows progress while scanning. Browser review keeps grayscale
  previews in local memory and verifies the approved selection again before
  downloading. Large studies can take substantial memory. The browser adds
  **Masked-Review** to the ZIP name and keeps any clock warning.
- **Inspect every exported image at full resolution** even if the count is
  zero. Initials, isolated names, low-contrast, rotated or misread text can
  survive. Measurement labels, laterality markers and tissue can be lost.
  The fit-to-window preview can hide small details. Never deliver a modified
  image where original pixel values are required.

Masking runs after [automatic conversion](#automatic-conversion-to-uncompressed-dicom).
With no previous loss, RLE Lossless, JPEG Lossless selection 1 and JPEG-LS Lossless stay compressed
and require masking off. If those images need cleaning, withhold them and
obtain an approved uncompressed source. A positive or
invalid Burned In Annotation flag (0028,0301) still blocks coded and Strict
exports. An absent flag or **NO** does not skip scanning. Hiding the viewer
overlay never changes the export.
See [datasets and validation](#datasets-and-validation) for examples of
missed short marks and remaining tissue overlap.

## Enter and check the assigned code

1. Type only the assigned code in **S2-NN-NNN** format. Each N represents
   one digit. AsterSlice checks the format. Compare the assignment with the
   authorized record. Never enter a name, hospital ID or birth date.
2. For practice only, type **S2-99-018**, press **Backspace**, then type **7**.
   Press **Enter** once to review. Both Patient Name and Patient ID must show
   **S2-99-017**. Editing the code changes both fields and requires another review. **Esc** cancels.

![The MRI review shows the code that will fill both fields](images/study-anonymization-mri-review.png)

![A CT study with masking enabled for a review copy](images/study-anonymization-review.png)

3. Confirm the code, image review and permission to retain dates. Press
   **Enter** again. On desktop choose an empty folder outside the source
   tree. In the approved local browser build, save the ZIP in restricted
   storage. Read the export report before closing it. Keep a record of
   which fields the report says were filled.

<a id="automatic-lossless-conversion"></a>
## Automatic conversion to uncompressed DICOM

**Leave Mask burned-in text Off to keep every decoded value.** Use the same
**Anonymize study...** command. You do not need a converter or a format
setting. Allow extra space for the uncompressed copy. Each image must be
classic single-frame CT or MR Image Storage, MONOCHROME2, with 16 bits
allocated and 12–16 stored. The review path also accepts 8 bits allocated and stored.

The SUNRISE-II CT request v1.0 §6.5 lists five encodings for delivery
and excludes JPEG 2000. AsterSlice can read additional encodings and write
a listed **output format**. Only consider lossless copies for delivery. Confirm acceptance
with the receiving site. The CT instructions do not qualify MRI for the trial.

| Source encoding | What happens in the coded copy |
| --- | --- |
| Implicit or Explicit VR Little Endian, RLE Lossless, JPEG Lossless Process 14 selection 1, JPEG-LS Lossless | Keeps the encoding. With masking off, the pixel payload stays unchanged. |
| JPEG 2000 Lossless Only (.4.90), HTJ2K Lossless Only (.4.201 or .4.202) | Automatically writes uncompressed Explicit VR Little Endian. |
| JPEG Lossless Process 14 (.4.57) with zero point transform, JPEG XL Lossless (.4.110) with one supported integer modular grayscale fragment | Same automatic conversion. |
| Encapsulated Uncompressed (.1.98), Deflated Image Frame (.8.1), Deflated Explicit VR Little Endian (.1.99), Explicit VR Big Endian (.2) | Same automatic conversion. |
| JPEG Baseline (.4.50), Extended (.4.51), JPEG-LS Near-Lossless (.4.81), JPEG 2000 (.4.91), HTJ2K (.4.203) or JPEG XL (.4.111 or .4.112) | Decodes supported images and writes uncompressed Explicit VR Little Endian for **review only**. |
| Prior lossy compression, even with a current lossless or uncompressed encoding | **Review only** takes precedence over the rows above. Images already in Explicit VR Little Endian need no conversion. |
| Unknown encoding, malformed compression history, incompatible pixel layout, Enhanced multiframe images or failed verification | Stops the coded export. Obtain a supported original. |

The suffixes above follow `1.2.840.10008.1.2`. See DICOM PS3.5
[Explicit VR Little Endian](https://dicom.nema.org/medical/dicom/current/output/chtml/part05/sect_A.2.html),
[JPEG 2000 and HTJ2K](https://dicom.nema.org/medical/dicom/current/output/chtml/part05/sect_A.4.4.html)
and [JPEG XL](https://dicom.nema.org/medical/dicom/current/output/chtml/part05/sect_A.4.12.html).

### When the report says Review only

**Keep the entire study local. Do not use it for treatment planning.** One
flagged image is enough. The report counts flagged images separately from
conversions. The browser adds `Review-Only` to the ZIP name. On desktop,
keep the output folder separate and label it for review.

![All 94 MRI images were converted, with a review warning and a separate clock warning](images/study-anonymization-lossy.png)

In this practice MRI, the 94 uncompressed images match the pixels decoded
from the lossy JPEG 2000 source. Compression already discarded information.
Decompression cannot restore those earlier values. The clock warning is
independent of the pixel check.

**Which values must match?** With masking off, the uncompressed samples
must match AsterSlice’s decoded source exactly. Different decoders can round
lossy images differently. In separate JPEG and JPEG XL tests, a second
decoder differed by up to one stored unit. That observation applies only to
those tests. AsterSlice allows no rounding difference during conversion.

- **Transfer Syntax UID (0002,0010).** JPEG 2000 `.4.90` requires lossless
  coding. The mixed-mode UID `.4.91` allows either mode. AsterSlice flags
  both modes under `.4.91` for review. The UID alone does not prove loss.
- **Lossy Image Compression (0028,2110).** AsterSlice keeps `01` after
  decompression and records it when it detects irreversible coding. Valid
  compression ratios (0028,2112) and methods (0028,2114) stay with the image.
  See [DICOM PS3.3 C.7.6.1.1.5](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.html#sect_C.7.6.1.1.5).
- **Derivation Description (0008,2111).** AsterSlice writes its own review
  warning on affected images. Re-exporting them keeps the restriction.
  Never edit the UID, clear a warning or remove compression history to pass a check.

### If the image opens but the coded export stops

**Cannot verify source pixels or compression.** The viewer may display an
image that fails export checks. If one image fails, withhold the entire
copy. Check the source encoding and pixel layout in an approved local reader.
Ask the source site for the complete classic CT or MRI study from the original
acquisition, uncompressed or in a supported lossless encoding.

### Example with a complete CT study

1. Open a 409-image practice study encoded as JPEG 2000 Lossless Only.
   Check the count, leave masking off, enter the practice code and confirm.
   The public CT folder above is already uncompressed. It only exercises
   conversion if you use a losslessly compressed copy.
2. Read the report. For this example it shows **409 images. 409 converted
   to uncompressed. 0 omitted.** The converted count is part of the total.
   AsterSlice only reports conversions when at least one image changed encoding.
3. Reopen the copy. In a local DICOM reader check Transfer Syntax UID
   (0002,0010) changed from `1.2.840.10008.1.2.4.90` to
   `1.2.840.10008.1.2.1`. Pixel Data (7FE0,0010) now contains uncompressed
   16-bit words (OW). Match the series, instance number and image position.
   Compare decoded stored values before windowing or rescaling. File sizes
   and compressed bytes will differ.

![The complete practice CT report shows 409 conversions and a separate warning about the original study dates](images/study-anonymization-conversion.png)

The time warning above comes from the source study. Changing the encoding
does not fill study dates or times. [Check the clock separately](#study-dates-and-times).

AsterSlice compares every converted sample with its decoded source, including
padding, before any optional masking. It reads the saved copy back and checks
the expected pixel bytes, bit layout, geometry and rescale fields. A decode
error or mismatch stops the whole export. Masking intentionally overwrites
selected rectangles. It cannot preserve the original values inside them.

## What AsterSlice changes

| Action | Check in a local DICOM header reader |
| --- | --- |
| Fill or replace | Patient Name (0010,0010) and Patient ID (0010,0020) both equal the confirmed code on every image. |
| Create if missing and leave empty | Birth Date (0010,0030), Sex (0010,0040), Referring Physician (0008,0090), Accession Number (0008,0050) and Study ID (0020,0010). |
| Remove | Age (0010,1010), private tags, contact details, institution and operator details, study and series descriptions, optional procedure and scheduling codes, image comments and separate overlay planes. Review remaining text and nested sequences. |
| Remap | Study, Series and SOP Instance UIDs change consistently. The media storage instance UID matches each new SOP Instance UID. |
| Preserve | Known Study Date (0008,0020), Study Time (0008,0030), modality, geometry, pixel spacing, bit layout, image numbers and pixels outside any requested masks. CT retains rescale values. MRI keeps existing window and rescale pairs when present. Missing pairs stay absent. |

Only the code is editable as text. The software can discard an unreadable four-byte
Patient Age value when the element is safely identifiable. It never guesses
an age or repairs an unrelated parsing error.

## Study dates and times

AsterSlice checks **Study Date (0008,0020)** and **Study Time (0008,0030)**
separately across the selected images. You can continue after a timing
warning if the export completed and your importer does not use study timing.

| Source across all selected images | What the copy contains |
| --- | --- |
| One consistent valid value | The source value, including true midnight or fractional seconds. |
| Date absent or empty throughout | 1900-01-01, stored as `19000101`. A known time stays unchanged. |
| Time absent or empty throughout | 00:00:00, stored as `000000`. A known date stays unchanged. |
| Both unknown throughout | Both substitutes. Neither value establishes when the study began. |
| Conflicting, malformed or partly missing values | AsterSlice does not produce a copy. Check that the images belong to the same study and retry with a consistent source. |

![Demonstration with Study Time removed from three practice images](images/study-anonymization-clock.png)

This short exercise uses three practice images with Study Time deliberately
removed. The complete CT example below has 409 images. AsterSlice writes
**Longitudinal Temporal Information Modified (0028,0303) = MODIFIED** when
it fills a field. That flag covers the instance as a whole. The export report
identifies which field AsterSlice filled. A prior MODIFIED or REMOVED flag
also triggers a warning. A genuine midnight alone cannot identify a substitute.

**Importing a completed copy.** For an image import that does not use
study timing, continue with the image and header checks below.
On desktop, read the export report. In the browser, **Check-Clock** in the
ZIP name marks the same warning. If you need scan order or elapsed time,
use verified source timestamps. A substitute value cannot establish either.

## Reopen and check the copy

1. Compare the reported count to the source. Investigate any omissions.
   The browser example includes all 409 CT images. The source already
   reports modified temporal information, so the warning is expected.

![Prior temporal modification warning for the complete CT series](images/study-anonymization-report.png)

2. Press **Esc**. Select **Anonymize → Open exported copy**. Check that
   Patient Name and Patient ID show the assigned code. Compare the series,
   geometry and image values with the source. A local DICOM header reader
   can show which fields changed.

![Reopened CT with one code and 409 images](images/study-anonymization-reopened.png)

3. Review every image again, including all three planes where available.
   Check the saved files and names before any authorized transfer.

![All 409 CT slices reopened in three planes](images/study-anonymization-volume.png)

![All 94 MRI slices reopened in three planes](images/study-anonymization-mri-volume.png)

## Check the copy before import

If the report says **Review only**, withhold the copy and request the original study.

| Check | What to look for |
| --- | --- |
| Study and series | The copy contains the expected series and image counts. For the CT practice study, expect one series and 409 images. |
| Assigned code | Patient Name and Patient ID both show the confirmed code. |
| Image geometry | Compare orientation, position and pixel spacing with the source. Review the first, middle and last slices for alignment. |
| Encoding and pixels | Compare the reported [conversion count](#automatic-conversion-to-uncompressed-dicom) with the selected images. Check the output transfer syntax and stored pixel values in a local reader. |
| Image content | Review every image for visible identifiers. Check that masks leave anatomy and useful labels visible. |
| Study timing | If the export succeeded, a date or time warning alone does not prevent an import that uses only the images and geometry. |

- **Wrong code, mixed sources or missing images.** Isolate any incorrect
  copy and return to the authorized original. Quarantine the destination if
  cleanup fails.
- **Visible identifiers, recognizable features or uncertain text.** Withhold
  the copy for site review. Hiding a viewer overlay cannot clean stored pixels.
- **Conversion failed or encoding uncertain.** Check the [source encoding](#automatic-conversion-to-uncompressed-dicom)
  and obtain a supported lossless export. Withhold any partial output.
  Report only tag numbers and counts to support staff.

## Datasets and validation

**Inspect every frame before sharing.** In the examples below the clearest
patient identifiers appear on projection images. These tests do not establish
how often OCR finds identifying text on a new CT or MRI study. When text
overlies tissue, the original signal behind the lettering cannot be recovered
from the exported copy.

### What we tested

| Source | Test | What to check |
| --- | --- | --- |
| Public MRI-DIR [head CT](../../test_data/3_head_ct_mridir/DICOM) and [T2 MRI](../../test_data/2_head_mri_t2/DICOM) | Export and reopen one 409-image CT series and one 94-image MRI series. Repeat CT with masking enabled. | Image counts, volume dimensions, coded patient fields and original image values on these unmarked studies. |
| Lossless and lossy JPEG 2000 copies of both public studies | Encode and decode with OpenJPEG. Export with masking off. Read the uncompressed images independently with pydicom. | In **each** mode, all 131,858,432 samples matched the decoded input across 409 CT and 94 MR images. The receiving workstation was outside this test. |
| [Microsoft Presidio sample DICOMs](https://github.com/microsoft/presidio/tree/0fab7d8fcddf1de11a48ce4e0b7b2a5f6e3a0b5f/docs/samples/python/sample_data) | Four images spanning CR, DX and CT. Map the supplied boxes back to stored pixels by removing the 25-pixel coordinate offset. | All 19 labeled boxes were fully masked. Some surrounding pixels also changed. |
| Generated DICOM controls | Five layouts in each grayscale polarity. Include names and dates, a record number, a birth date alone, labels alone and an unmarked ramp. | All planted identifier strokes were masked. Position and measurement labels stayed intact. Neither negative control changed in either polarity. |
| [TCIA MIDI-B synthetic and curated validation and test sets](https://doi.org/10.7937/cf2p-aw56) | Run Basic on every synthetic image and coded study export on CT and MRI. Use automatic masks without manual corrections. | Compare original and exported pixels, then review identifying fields, useful labels and visible tissue separately. |

We also tested 72 antialiased birth dates using four fonts, three sizes,
left, center and right placement, and both polarities. The old and new masks
covered every rendered text pixel. The tighter masks preserved more background
on 54 images. The other 18 stayed unchanged.

Desktop and browser checks also exercise the switch, per-frame review,
cancellation and reopening exported copies. A separate whole-series check
toggled masking on and off for 28 MIDI-B selections. One 143-image ultrasound
series exported only with masking off. Never turn masking off to bypass an
error when the study needs pixel cleaning.

### MIDI-B findings

The evaluation includes **53,517 images in 644 series** (71,172 frames).
It excludes 64 structured reports. At least one tested profile returned
35,763 images. The other 17,754 were blocked, including one image with a
clear patient block. A blocked image has no output to score.

| Outcome on returned images | 0.12.0 | 0.12.1 |
| --- | ---: | ---: |
| Name and both dates fully obscured | 24/24 | 24/24 |
| Short marks alone left untouched, possibly including initials | 33/33 | 33/33 |
| Useful label damaged | 1 CT index | 1 CT index |
| Visible tissue or contour under a mask | 13 | 13 |
| Uncertain tissue overlap | 1 | 1 |
| Pixels changed on the 13 images with clear overlap | 1,496,546 | 1,124,849 |

In six computed radiographs (CR) and seven digital radiographs (DX), the
text sits over tissue or a body contour. Version 0.12.1 trims extra padding
around strong, repeated bright print. It keeps a solid mask over each line.
All 13 images retain more of their source pixels. The 371,697 additional
pixels include background. No one traced the tissue boundaries.

We matched sources by DICOM identifier and file hash. The 904 curated
comparisons include all 181 single-frame CR, DX and mammography images.
Curated edits locate areas to inspect. They can also include blank margins.
One AI-assisted visual review assessed legibility and visible overlap. Both
splits informed development. The official SQLite answer keys were unavailable,
and no independent clinical reader graded the results. These are development
checks. They cannot certify that an image is safe to share.

See [test commands, scoring and limitations](development.md#midi-b-results)
for the detailed comparison.

## Standards and guidelines behind the checks

**Privacy.** [DICOM PS3.15 Annex E, Table E.1-1](https://dicom.nema.org/medical/dicom/current/output/chtml/part15/chapter_E.html)
and the [Basic Application Level Confidentiality Profile](https://dicom.nema.org/medical/dicom/current/output/chtml/part15/sect_E.2.html)
guide removal, emptying, replacement and consistent UID remapping. The
[temporal options](https://dicom.nema.org/medical/dicom/current/output/chtml/part15/sect_E.3.6.html)
explain the risk of retaining dates. AsterSlice applies a selected set of
actions, preserves known study fields and makes no claim of full Annex E
conformance. It removes inherited de-identification assertions. Optional
masking modifies stored pixels as described in [Clean Pixel Data](https://dicom.nema.org/medical/dicom/current/output/chtml/part15/sect_e.3.html).
Detection alone cannot establish that every identifier has been removed.
AsterSlice does not perform [recognizable feature removal](https://dicom.nema.org/medical/dicom/current/output/chtml/part15/sect_E.3.2.html).
Check text, anatomy and all pixels under the site's privacy procedure.

**Required elements.** [PS3.5 §7.4](https://dicom.nema.org/medical/dicom/current/output/chtml/part05/sect_7.4.html)
defines Type 1 (present with a valid value), Type 2 (present, may be empty
if unknown), Type 1C and 2C (required under stated conditions) and Type 3
(optional). In [PS3.3 C.7.1 Patient](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.html)
and [C.7.2 General Study](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.2.html),
the two coded fields, five empty fields and study date and time above are
Type 2. Study Instance UID is Type 1. [PS3.5 §6.2](https://dicom.nema.org/medical/dicom/current/output/chtml/part05/sect_6.2.html)
defines the date (DA), time (TM) and age (AS) formats.
[PS3.3 C.12.1](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.12.html)
defines the temporal change flag. DICOM permits an unknown Type 2 field to
be empty. The two substitute values are local compatibility choices.

**Receiver requirements.** The SUNRISE-II CT de-identification request v1.0,
§§4–6, specifies the assigned code, [Table A removals](https://github.com/ryancinsight/ritk/issues/1335),
[Table B retention checks](https://github.com/ryancinsight/ritk/issues/1336)
and [transfer syntax limits](https://github.com/ryancinsight/ritk/issues/1337).
For trial records that require original study timing, use verified source
timestamps. Image import and trial documentation are separate checks.
Use the table below to inspect a coded CT copy. These 32 checks reflect the
receiving workflow. Other DICOM objects can have different requirements.

| Group | Fields checked in the copy |
| --- | --- |
| [PS3.10 §7 file metadata](https://dicom.nema.org/medical/dicom/current/output/chtml/part10/chapter_7.html) · 4 | Group 0002 elements 0001 version, 0002 SOP Class UID, 0003 new SOP Instance UID, 0010 output transfer syntax. Check both SOP UIDs against the dataset and the encoding against the delivery list. |
| [Study and series](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.3.html) · 12 | Group 0008 elements 0005 character set, 0008 image type, 0016 SOP Class UID, 0018 new SOP Instance UID, 0020 date, 0030 time and 0060 modality. Patient ID (0010,0020). Group 0020 elements 000D and 000E new study and series UIDs, 0011 series number and 0013 instance number. |
| [Image plane](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.2.html) · 3 | Image position (0020,0032), orientation (0020,0037) and pixel spacing (0028,0030). |
| [Image pixels](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.3.html) · 9 | Group 0028 elements 0002 samples per pixel, 0004 photometric interpretation, 0010 rows, 0011 columns, 0100 bits allocated, 0101 bits stored, 0102 high bit and 0103 pixel representation. Pixel Data (7FE0,0010). |
| Display and values · 4 | Group 0028 elements 1050 window center, 1051 window width, 1052 rescale intercept and 1053 rescale slope. |

**Modality differences.** [Classic CT](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.8.2.html)
uses rescale values. This CT workflow also requires a declared character set
and a window pair. For [classic MR](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.8.3.html)
the default character repertoire may be implicit. Window and rescale pairs
can be absent. AsterSlice preserves complete pairs and rejects half pairs.
It never creates CT scaling for MR. These checks cover selected fields and
cannot certify the entire DICOM object or acceptance by a workstation.

## Desktop anonymization exercise

For a separate general-purpose copy, **Anonymize → Advanced...** contains
Basic and Strict for the active study or series. Both remove study and series
descriptions. Basic keeps study, series, acquisition and content dates and
times. Strict clears those fields.
Neither supplies the assigned code. Start the coded workflow from the
authorized original. A prior Strict copy has lost the study clock.

**Advanced... → Mask burned-in text** changes the same setting. Reopen
**Advanced...** to choose a profile. **Review masks** enables the same
per-frame review and turns on masking if needed. Turning off masking disables
review. Masking here accepts native 8- or 16-bit
monochrome and 8-bit RGB. With masking on, Basic blocks invalid annotation
flags and positive flags with no detections. A positive flag still requires
review even if a region was masked.

![The Advanced menu shows the current mask setting](images/study-anonymization-advanced.png)

## Export and verify a Strict DICOM copy

With the 409-image phantom, choose **Advanced... → Active study (Strict)...**.
Use a separate empty folder and reopen the exported copy. Expect 409 images,
**ANONYMOUS**, **ANON001** and **Date N/A**. For multiple series check every
acquisition. See the [independent checks](development.md#export-a-de-identified-study-or-series).

**Example images** · [MRI-DIR, The Cancer Imaging Archive](https://doi.org/10.7937/K9/TCIA.2018.3f08iejt)
· [Ger et al. (2018)](https://doi.org/10.1002/mp.13090)
· [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Screenshots show the porcine phantom with a practice code.
