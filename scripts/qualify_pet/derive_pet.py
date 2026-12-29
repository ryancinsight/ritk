"""Repackage measured classic TCIA frames as derived Enhanced PET reader fixtures.

Run python derive_pet.py SOURCE DEST after fetch_open_pet.py SOURCE. Requires
pydicom 3.0.2 and NumPy. Source citations and licenses are in fetch_open_pet.py.
No interpolation, invented gates, inferred injection dates, or synthetic samples.
Each frame retains its measured signedness, bytes, affine, and source reference.
These are research test inputs, not native acquisitions or complete IODs.
Missing source attributes (e.g. administration route, RIDER injection dates)
remain unavailable. Retain the matching TCIA pseudonym and issuer only in the
local DICOM for identity checks. No names, private tags or scanner serials.
"""

import argparse
from datetime import datetime
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from pydicom import Dataset, FileMetaDataset, dcmread, dcmwrite
from pydicom.tag import Tag
from pydicom.uid import EnhancedPETImageStorage, ExplicitVRLittleEndian

from fetch_open_pet import SERIES, load_series


def item(**fields):
    result = Dataset()
    for name, value in fields.items():
        setattr(result, name, value)
    return result


def code(scheme, value, meaning):
    return item(CodingSchemeDesignator=scheme, CodeValue=value, CodeMeaning=meaning)


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def verify_inputs(pet, ct):
    first = pet[0]
    for s in pet + ct:
        require(s.StudyInstanceUID == first.StudyInstanceUID and
                s.FrameOfReferenceUID == first.FrameOfReferenceUID and
                s.PatientID == first.PatientID and
                s.get("IssuerOfPatientID") == first.get("IssuerOfPatientID"),
                "Mixed source identity")
        require(list(s.ImageOrientationPatient) == [1, 0, 0, 0, 1, 0], "Nonaxial input")
    shared = (
        "Rows Columns SamplesPerPixel PhotometricInterpretation BitsAllocated BitsStored "
        "HighBit PixelRepresentation PixelSpacing SliceThickness PatientWeight "
        "SeriesDate SeriesTime CorrectedImage RadiopharmaceuticalInformationSequence"
    ).split()
    for s in pet:
        require(all(s[name].value == first[name].value for name in shared),
                "Inconsistent shared PET attributes")
        require(s.file_meta.TransferSyntaxUID == ExplicitVRLittleEndian and
                s.BitsStored == s.BitsAllocated == 16 and "PixelPaddingValue" not in s,
                "Expected native little-endian 16-bit PET without padding")
        require(s.Units == "BQML" and s.DecayCorrection == "START" and
                "DECY" in s.CorrectedImage and "ATTN" in s.CorrectedImage,
                "Expected attenuation-corrected BQML at series start")


def isotope(source):
    classic, = source.RadiopharmaceuticalInformationSequence
    result = item(
        RadiopharmaceuticalAgentNumber=1,
        RadionuclideCodeSequence=classic.RadionuclideCodeSequence,
        RadiopharmaceuticalCodeSequence=classic.RadiopharmaceuticalCodeSequence,
        RadionuclideHalfLife=classic.RadionuclideHalfLife,
        RadionuclidePositronFraction=classic.RadionuclidePositronFraction,
    )
    # PS3.3 C.8.9.2 uses Bq, C.8.22.4 uses MBq for this same element.
    dose = classic.get("RadionuclideTotalDose")
    result.RadionuclideTotalDose = None if dose is None else str(Decimal(str(dose)) / 10**6)
    if "RadiopharmaceuticalStartDateTime" in classic:
        result.RadiopharmaceuticalStartDateTime = classic.RadiopharmaceuticalStartDateTime
    return result


def gates(pet):
    first = pet[0]
    if first.SeriesType[0] != "GATED":
        return 1
    slots = int(first.NumberOfTimeSlots)
    require(first.NumberOfRRIntervals == 1 and len(pet) == 9 * slots,
            "Expected nine complete planes with one R-R interval")
    triggers = sorted({s.TriggerTime for s in pet})
    require(len(triggers) == slots, "Missing or ambiguous source gates")
    # PS3.3 C.8.9.4.1.9, Image Index orders time slots by increasing trigger.
    for index, source in enumerate(pet):
        plane, slot = divmod(index, slots)
        require(source.TriggerTime == triggers[slot] and
                source.ImagePositionPatient == pet[plane * slots].ImagePositionPatient and
                source.ImageIndex == pet[0].ImageIndex + plane + slot * first.NumberOfSlices,
                "Gated source index disagrees with trigger or position")
    return slots


def frame(source, index, slots):
    plane, slot = divmod(index, slots)
    ordinal = plane + 1
    content = item(
        StackID="1", InStackPositionNumber=ordinal, DimensionIndexValues=[1, ordinal],
        FrameAcquisitionDateTime=source.AcquisitionDate + source.AcquisitionTime,
        FrameAcquisitionDuration=float(source.ActualFrameDuration),
    )
    if slots > 1:
        # Classic (0018,1060) times acquisition start. Preserve this as a label,
        # without asserting an R-peak-to-frame-reference delay (0020,9153).
        content.FrameLabel = f"Trigger {source.TriggerTime} ms"
        content.DimensionIndexValues = [1, slot + 1, ordinal]
    reference = item(
        ReferencedSOPClassUID=source.SOPClassUID,
        ReferencedSOPInstanceUID=source.SOPInstanceUID,
        SpatialLocationsPreserved="YES",
        PurposeOfReferenceCodeSequence=[
            code("DCM", "121322", "Source image for image processing operation")],
    )
    derivation = item(
        DerivationCodeSequence=[
            code("DCM", "113091", "Spatially-related frames extracted from the volume")],
        DerivationDescription="Lossless axial subset of measured TCIA PET",
        SourceImageSequence=[reference],
    )
    # Display and RWVM both apply directly to stored samples. Their composition
    # would apply a second, incorrect scale. PS3.3 C.7.6.16.2.9 specifies US.
    display = item(RescaleSlope=source.RescaleSlope,
                   RescaleIntercept=source.RescaleIntercept, RescaleType="US")
    mapping = item(
        LUTLabel="BQML", LUTExplanation="Activity concentration",
        MeasurementUnitsCodeSequence=[code("UCUM", "Bq/ml", "Becquerels per milliliter")],
        RealWorldValueSlope=float(source.RescaleSlope),
        RealWorldValueIntercept=float(source.RescaleIntercept),
    )
    limits = np.iinfo(source.pixel_array.dtype)
    vr = "SS" if source.PixelRepresentation else "US"
    mapping.add_new(0x00409216, vr, int(limits.min))
    mapping.add_new(0x00409211, vr, int(limits.max))
    return item(
        FrameContentSequence=[content],
        DerivationImageSequence=[derivation],
        PlanePositionSequence=[item(ImagePositionPatient=source.ImagePositionPatient)],
        PixelValueTransformationSequence=[display],
        RealWorldValueMappingSequence=[mapping],
    )


def enhanced(study, pet):
    first = pet[0]
    identity = SERIES[study, "PT"][2]

    def uid(role):
        # DICOM UUID-derived UIDs. Bind all three to the exact input and format.
        return "2.25." + str(uuid5(NAMESPACE_URL, f"urn:sha256:{identity}:pet-v2:{role}").int)

    result = item(
        SOPClassUID=EnhancedPETImageStorage, SOPInstanceUID=uid("instance"),
        SeriesInstanceUID=uid("series"), SeriesNumber=1, InstanceNumber=1,
        SeriesDescription="TCIA derived Enhanced PET research fixture",
        ImageType=["DERIVED", "PRIMARY", "VOLUME", "NONE"],
        ContentQualification="RESEARCH", PresentationLUTShape="IDENTITY",
        NumberOfFrames=len(pet), PatientName="", PatientBirthDate="",
        PatientSex="", AccessionNumber="", ReferringPhysicianName="", StudyID="",
        PositionReferenceIndicator="", AcquisitionContextSequence=[],
        RadiopharmaceuticalInformationSequence=[isotope(first)],
        DecayCorrected="YES", DecayCorrectionDateTime=first.SeriesDate + first.SeriesTime,
        AttenuationCorrected="YES", PixelData=b"".join(s.PixelData for s in pet),
    )
    for key in (
        "PatientID IssuerOfPatientID StudyInstanceUID FrameOfReferenceUID StudyDate StudyTime "
        "Modality SeriesDate SeriesTime "
        "ContentDate ContentTime Rows Columns SamplesPerPixel PhotometricInterpretation "
        "BitsAllocated BitsStored HighBit PixelRepresentation CountsSource LossyImageCompression"
    ).split():
        if key in first:
            setattr(result, key, first[key].value)
    if first.PatientWeight > 0:
        result.PatientWeight = first.PatientWeight
    result.file_meta = FileMetaDataset()
    result.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    dimension = uid("dimensions")
    result.DimensionOrganizationSequence = [item(DimensionOrganizationUID=dimension)]
    slots = gates(pet)
    attributes = ["StackID", "InStackPositionNumber"]
    if slots > 1:
        attributes.insert(1, "FrameLabel")
    result.DimensionIndexSequence = [
        item(DimensionOrganizationUID=dimension, DimensionIndexPointer=Tag(attribute),
             FunctionalGroupPointer=Tag("FrameContentSequence"))
        for attribute in attributes
    ]
    result.SharedFunctionalGroupsSequence = [item(
        PixelMeasuresSequence=[item(PixelSpacing=first.PixelSpacing,
                                    SliceThickness=first.SliceThickness)],
        PlaneOrientationSequence=[item(ImageOrientationPatient=first.ImageOrientationPatient)],
        RadiopharmaceuticalUsageSequence=[item(RadiopharmaceuticalAgentNumber=1)],
        PETFrameTypeSequence=[item(FrameType=result.ImageType)],
    )]
    result.PerFrameFunctionalGroupsSequence = [frame(s, i, slots) for i, s in enumerate(pet)]
    buffer = io.BytesIO()
    dcmwrite(buffer, result, enforce_file_format=True)
    check = dcmread(io.BytesIO(buffer.getvalue()))
    require(np.array_equal(check.pixel_array, np.stack([s.pixel_array for s in pet])),
            "Stored samples changed")
    for source, fg in zip(pet, check.PerFrameFunctionalGroupsSequence, strict=True):
        transform = fg.PixelValueTransformationSequence[0]
        mapping = fg.RealWorldValueMappingSequence[0]
        require(transform.RescaleSlope == mapping.RealWorldValueSlope == source.RescaleSlope and
                transform.RescaleIntercept == mapping.RealWorldValueIntercept == source.RescaleIntercept and
                fg.PlanePositionSequence[0].ImagePositionPatient == source.ImagePositionPatient,
                "Changed measurement or patient position")
    return buffer.getvalue()


def suv_factor(source):
    """Classic BQML reference independent of all derived DICOM metadata."""
    agent, = source.RadiopharmaceuticalInformationSequence
    stamp = agent.get("RadiopharmaceuticalStartDateTime")
    if not stamp:
        return None
    start = datetime.strptime(stamp, "%Y%m%d%H%M%S.%f")
    corrected = datetime.strptime(source.SeriesDate + source.SeriesTime, "%Y%m%d%H%M%S.%f")
    elapsed = (corrected - start).total_seconds()
    require(elapsed >= 0, "Injection after decay correction")
    dose = float(agent.RadionuclideTotalDose) * 2 ** (-elapsed / float(agent.RadionuclideHalfLife))
    return float(source.PatientWeight) * 1000 / dose


def geometry(series):
    return {
        "shape_zyx": [len(series), series[0].Rows, series[0].Columns],
        "orientation": list(map(float, series[0].ImageOrientationPatient)),
        "spacing_yx_mm": list(map(float, series[0].PixelSpacing)),
        "origins_xyz_mm": [list(map(float, s.ImagePositionPatient)) for s in series],
    }


def oracle(pet, ct):
    factor = suv_factor(pet[0])
    rows = []
    start = pet[0].Rows // 2 - 8
    roi = slice(start, start + 16)
    for s in pet:
        # Double precision independent of RITK and derived metadata.
        values = s.pixel_array.astype(np.float64) * float(s.RescaleSlope) + float(s.RescaleIntercept)
        region = values[roi, roi]
        stats = [float(region.min()), float(region.mean()), float(region.max())]
        rows.append({
            "stored_sha256": hashlib.sha256(s.PixelData).hexdigest(),
            "range_bqml": [float(values.min()), float(values.max())],
            "roi_min_mean_max_bqml": stats,
            "roi_min_mean_max_suvbw": None if factor is None else [v * factor for v in stats],
        })
    slots = gates(pet)
    result = {"pet": geometry(pet[::slots]), "ct": geometry(ct),
              "roi_xy_half_open": [start, start + 16], "suvbw_per_bqml": factor, "frames": rows}
    if slots > 1:
        result["trigger_ms"] = [float(s.TriggerTime) for s in pet[:slots]]
        result["frame_order"] = "plane then trigger, both ascending"
    return result


def generate(source, dest, study):
    pet = load_series(source, study, "PT")
    ct = load_series(source, study, "CT")
    verify_inputs(pet, ct)
    encoded = enhanced(study, pet)
    values = oracle(pet, ct)
    values["derived_sha256"] = hashlib.sha256(encoded).hexdigest()
    folder = dest / study
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in [("PT.dcm", encoded), ("oracle.json", json.dumps(values, indent=2).encode())]:
        path = folder / name
        if not path.is_file() or path.read_bytes() != data:
            with path.open("xb") as fp:
                fp.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    for key in ["fdg", "rider-a", "rider-c", "rider-gated"]:
        generate(args.source, args.dest, key)
