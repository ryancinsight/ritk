## Export and verify a Strict DICOM copy

1. Click **Open Study** and choose **2_skull_ct**. The series list should
   contain five acquisitions, with the 34-slice CT open. Click its image pane.
2. Choose **Anonymize → Active study (Basic)...** or **Active study (Strict)...**.
   Both include all five series. Choose **Active series** to export only the
   acquisition in the selected pane. The table below lists what each profile keeps.

![The Anonymize menu over the cranial CT: Active study and Active series in Basic and Strict, and Open exported copy](images/dicom-browser-ct-anonymize-menu.png)
3. In the browser, save **AsterSlice-Basic.zip** or **AsterSlice-Strict.zip**.
   The ZIP contains 303 numbered DICOM files for the complete CT, named
   `000001.dcm`, `000002.dcm`, and so on in source path order, so no source
   folder or file name reaches the copy. In Windows, choose an empty
   destination folder outside the source; AsterSlice refuses a destination
   that overlaps the source or already holds files. Both viewers keep
   the source files in place.
4. Choose **Anonymize → Open exported copy** to inspect the copy immediately.
   The browser opens the verified DICOM bytes from the download. Windows
   reads the destination folder. The series list should show **ANONYMOUS** and
   **ANON001**. A Strict export also clears the study date.
5. To return to the saved browser copy later, extract the ZIP and choose its
   folder with **Open Study**. To compare profiles, reopen the original
   **2_skull_ct** folder before exporting the other profile.

Before a copy is delivered, AsterSlice re-reads every exported instance and
scans it for the source identifiers: the patient name and ID, the name
components of three characters or more, the other patient IDs and names, and
the accession number. The scan covers free-text fields and byte payloads
(OB, OW, OF, UN) as well as nested sequence items; it does not scan the pixel
data itself. If the scan or any earlier step fails, the export fails as a
whole: Windows removes the files the run wrote and the status line shows the
error, and the browser delivers no ZIP. A file the viewer could not remove
stays in place and is counted in the error it reports.

When you open a whole study, AsterSlice tries acquisitions in **DICOM Series
Number** order, lowest first. A series with an empty or invalid number follows
the numbered series. Ties use modality, then the larger number of instances,
then the first filename in source path order. Both viewers number the exported
files in that same path order. Both viewers skip acquisitions they cannot
display as a volume. On Windows, opening a specific instance or requesting a
Series Instance UID at startup selects that acquisition explicitly.

For example, the five-series CT opens on **series 2, with 34 images**, in the
source, Basic and Strict copies. Series 1 contains two differently oriented
images. They cannot form one volume. You can still use the series list to
choose another acquisition.

| What to check | Basic copy | Strict copy |
| --- | --- | --- |
| Patient name and ID | Replaced with ANONYMOUS and ANON001 | Replaced with ANONYMOUS and ANON001 |
| Study, series and instance UIDs | Remapped for this export | Remapped for this export |
| Study, series, acquisition and content dates and times | Retained | Cleared |
| Study and series descriptions | Retained | Removed |
| Private tags | Removed | Removed |
| Stored overlay planes (groups 6000–601E) | Removed | Removed |
| File meta information | Fresh envelope with RITK identifiers | Fresh envelope with RITK identifiers |
| Stored pixels | Preserved | Preserved |

The viewer's two profiles are the middle and top of the four profiles the
RITK library applies. **Basic** in the viewer is the library's
BasicReplaceUids profile, and **Strict** is its Enhanced profile. Every
library profile, Basic included, removes private tags and the stored overlay
planes, and acts on the identifying attributes listed in DICOM PS 3.15
Annex E, Table E.1-1. The library's own Basic profile additionally retains
the study, series and instance UIDs; an Aggressive level between
BasicReplaceUids and Enhanced empties the dates and times and removes the
descriptions without the Enhanced level's further removals. The
[developer reference](development.md#export-a-de-identified-study-or-series)
lists the profiles in full.

**A copy makes no de-identification claim of its own.** If a source file
carries Patient Identity Removed (0012,0062), De-identification Method
(0012,0063) or De-identification Method Code Sequence (0012,0064), the copy
removes them and writes none of its own: a scoped export does not attest to
identity removal or to PS 3.15 Annex E conformance. The source file's
Implementation Class UID and Implementation Version Name never reach the
copy either; the fresh file meta envelope carries RITK's own identifiers.

**Review the pixels before sharing.** Both profiles retain burned-in text and
recognizable anatomy. Hiding viewer overlays only changes what appears on screen.
Use a local DICOM header inspector to check which fields a copy contains.
The developer reference explains how to repeat the pixel and metadata comparison
for this phantom. [Export verification](development.md#export-a-de-identified-study-or-series) · [DICOM Clean Pixel Data Option](https://dicom.nema.org/medical/dicom/current/output/chtml/part15/sect_E.3.html).

