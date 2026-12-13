"""Write synthetic AsterSlice picker fixtures to a new directory. No patient data."""
# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["pydicom==3.0.2", "highdicom==0.27.0", "nibabel==5.3.2", "numpy==2.3.5"]
# ///
from pathlib import Path
import datetime
from copy import deepcopy
import sys
import uuid
import nibabel as nib
import numpy as np
from pydicom import dcmread
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian
from pydicom.sr.coding import Code
import highdicom as hd

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")
folder = Path(sys.argv[1])
folder.mkdir()
study = folder / 'study'
study.mkdir()
masks = folder / 'masks'
masks.mkdir()
now = datetime.datetime.now(datetime.UTC)
def uid(key):
    return '2.25.' + str(uuid.uuid5(uuid.NAMESPACE_URL, 'urn:asterslice:picker:1480:' + key).int)

def plane(z):
    path = study / f"slice-{z+1}.dcm"
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = uid(f"slice{z}")
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    d = FileDataset(str(path), {}, file_meta=meta, preamble=bytes(128))
    d.SOPClassUID = meta.MediaStorageSOPClassUID
    d.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    d.StudyInstanceUID, d.SeriesInstanceUID = uid("study"), uid("series")
    d.FrameOfReferenceUID = uid("frame")
    d.PatientName, d.PatientID = "SYNTHETIC^PICKER", "TEST1480"
    d.PatientBirthDate = d.PatientSex = d.AccessionNumber = ""
    d.StudyID = "1480"
    d.StudyDate = d.ContentDate = now.strftime("%Y%m%d")
    d.StudyTime = d.ContentTime = now.strftime("%H%M%S")
    d.ReferringPhysicianName = d.PositionReferenceIndicator = ""
    d.Manufacturer = "Synthetic"
    d.ImageType = ["DERIVED","SECONDARY","AXIAL"]
    d.Modality = "CT"
    d.SeriesDescription = "Synthetic geometry check"
    d.InstanceNumber, d.SeriesNumber = z+1, 1
    d.ImageOrientationPatient = [1,0,0,0,1,0]
    d.ImagePositionPatient = [-5,-4,5*z]
    d.PixelSpacing = [0.5,0.5]
    d.SliceThickness = d.SpacingBetweenSlices = 5
    d.Rows, d.Columns = 16,20
    d.BitsAllocated = d.BitsStored = 16
    d.HighBit, d.PixelRepresentation = 15, 1
    d.SamplesPerPixel, d.PhotometricInterpretation = 1, "MONOCHROME2"
    d.RescaleIntercept, d.RescaleSlope = 0,1
    d.WindowCenter, d.WindowWidth = 160,384
    d.KVP = d.AcquisitionNumber = ""
    d.PixelData = (np.arange(320, dtype='<i2') + 10*z).tobytes()
    d.save_as(path, enforce_file_format=True)
    return dcmread(path)

slices = [plane(z) for z in range(3)]
labels = np.zeros((3,16,20),dtype=np.uint8)
labels[1,2:5,3:5] = 1
labels[1,10:13,13:17] = 2
labels[0,2,3] = 1
labels[2,12,16] = 2
assert np.bincount(labels.ravel()).tolist() == [940,7,13]

# Image array indices (x,y,z) in RAS mm. Positive LPS x/y mean negative RAS x/y.
sparse = np.array([0,2,7],dtype=np.uint8)[labels].transpose(2,1,0)
for tag, offset in [('match',0),('shift',0.5)]:
    affine = np.diag([-0.5,-0.5,5.0,1.0])
    affine[:3,3] = [5-offset,4,0]
    mask = nib.Nifti1Image(sparse,affine)
    mask.header.set_xyzt_units("mm")
    mask.set_qform(affine,1)
    mask.set_sform(affine,1)
    path = masks/f"{tag}.nii"
    nib.save(mask,path)
    loaded = nib.load(path)
    np.testing.assert_array_equal(np.asarray(loaded.dataobj),sparse)
    np.testing.assert_array_equal(loaded.affine,affine)

segments = [hd.seg.SegmentDescription(i, name, Code('REG','99ASTER','Synthetic region'),
             Code(str(i),'99ASTER',name),'MANUAL') for i,name in [(1,'Short block'),(2,'Long block')]]
seg = hd.seg.Segmentation(
    source_images=slices, pixel_array=labels, segmentation_type='BINARY',
    segment_descriptions=segments, series_instance_uid=uid('segseries'), series_number=2,
    sop_instance_uid=uid('seg'), instance_number=1, manufacturer='Synthetic',
    manufacturer_model_name='Picker inputs', software_versions=hd.__version__,
    device_serial_number='TEST1480',omit_empty_frames=True)
for index, tag in enumerate(['match','shift','wrong-frame','missing-frame'],start=1):
    d = deepcopy(seg)
    d.InstanceNumber = index
    d.SOPInstanceUID = d.file_meta.MediaStorageSOPInstanceUID = uid(tag)
    d.SeriesInstanceUID = uid('series-'+tag)
    if tag == 'shift':
        for frame in d.PerFrameFunctionalGroupsSequence:
            frame.PlanePositionSequence[0].ImagePositionPatient[0] = -4.5
    if tag == 'wrong-frame':
        d.FrameOfReferenceUID = uid('other')
    if tag == 'missing-frame':
        del d.FrameOfReferenceUID
    path = masks/f"{tag}.dcm"
    d.save_as(path,enforce_file_format=True)
    data = dcmread(path)
    reconstructed = np.zeros_like(labels)
    for pixels, frame in zip(data.pixel_array,data.PerFrameFunctionalGroupsSequence,strict=True):
        pos = frame.PlanePositionSequence[0].ImagePositionPatient
        assert float(pos[0]) == (-4.5 if tag == 'shift' else -5)
        z = int(float(pos[2])/5)
        ident = frame.SegmentIdentificationSequence[0].ReferencedSegmentNumber
        reconstructed[z][pixels!=0] = ident
    np.testing.assert_array_equal(reconstructed,labels)
