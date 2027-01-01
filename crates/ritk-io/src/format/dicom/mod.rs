pub mod anonymize;
mod classic;
#[cfg(feature = "test-util")]
pub mod classic_pet_fixture;
mod codec;
mod color;
#[cfg(test)]
mod color_codec_fixture;
mod color_common;
mod color_multiframe;
mod export_source;
mod export_tree;
/// Conformant Part 10 file-set index construction for consumers' tests.
///
/// Always available to this crate's own tests; consumers opt in through
/// `test-util` so nothing enters a default build.
#[cfg(any(test, feature = "test-util"))]
pub mod file_set_index_fixture;
mod identity;
pub mod inventory;
mod multiframe;
pub mod networking;
mod object_model;
mod pet_datetime;
mod reader;
pub mod repair;
mod rt_dose;
mod rt_plan;
mod rt_struct;
mod seg;
mod series;
mod sop_class;
mod tag_parse;
mod transfer_syntax;
mod writer;
mod writer_object;

mod value_units;
pub use value_units::{DicomModalityValue, DicomValueUnit, SuvNormalization};

pub use anonymize::{
    anonymize_dicom_directory, anonymize_dicom_directory_verified,
    anonymize_dicom_directory_with_source_paths, anonymize_dicom_file,
    anonymize_dicom_file_verified, anonymize_dicom_study, anonymize_object, verify,
    AnonymizationProfile, AnonymizeError, AnonymizeOptions, AnonymizeResult, AnonymizeStats,
    CleaningPolicy, StudyAnonymizeError, StudyAnonymizeReport, TagAction,
};
pub use color::{
    decode_color_series, decode_color_series_with_budget, is_rgb_dicom_series,
    load_color_volume_flat, load_color_volume_flat_from_path,
};
pub use color_multiframe::{
    load_atlas_color_multiframe, load_color_multiframe_flat, load_color_multiframe_flat_from_bytes,
    load_color_multiframe_flat_from_bytes_with_budget, ColorMultiFrameVolume,
};
pub use export_tree::ExportTreeError;
pub use inventory::dicom_metadata_losses;
pub use multiframe::BodyWeightSuvVolume;
pub use multiframe::{
    load_dicom_multiframe, load_dicom_multiframe_flat, load_dicom_multiframe_flat_from_bytes,
    load_dicom_multiframe_flat_from_bytes_with_budget,
    load_dicom_multiframe_flat_from_owned_with_budget, load_dicom_multiframe_flat_with_policy,
    load_dicom_multiframe_native, read_multiframe_info, read_multiframe_info_from_bytes,
    read_multiframe_info_from_bytes_with_budget, write_dicom_multiframe,
    write_dicom_multiframe_native, write_dicom_multiframe_native_with_config,
    write_dicom_multiframe_native_with_options, write_dicom_multiframe_with_config,
    write_dicom_multiframe_with_options, InspectedDicomMember, MultiFrameInfo,
    MultiFrameSpatialMetadata, MultiFrameVolume, MultiFrameWriterConfig,
};
pub use multiframe::{
    load_initial_mr_stack, load_initial_mr_stack_with_budget, load_selected_mr_stack,
    load_selected_mr_stack_with_budget, mr_stacks, mr_stacks_with_budget, MrStack,
};
pub use networking::dimse::{CommandField, DimseMessage, DimseStatus};
pub use networking::pdu::{AssociateAcPdu, AssociateRqPdu, Pdu};
pub use networking::{
    echo as dicom_echo, find as dicom_find, retrieve as dicom_retrieve,
    retrieve_series as dicom_retrieve_series, store as dicom_store, AeTitle, Association,
    AssociationConfig, DicomAddress, EchoResponse, FindLevel, FindQuery, FindResult,
    MoveDestination, MoveResponse, MoveResult, NetworkingError, ScpConfig, StoreResponse, StoreScp,
    StoreScpHandle, StoredInstance,
};
pub use object_model::{
    is_private_tag, DicomObjectModel, DicomObjectNode, DicomPreservationSet, DicomPreservedElement,
    DicomRetentionLoss, DicomRetentionReason, DicomSequenceItem, DicomSourceFraming, DicomTag,
    DicomValue, VoiLut, VoiLutError,
};
pub use reader::geometry::{SliceProvenance, SliceSource, SliceSpacingError, COLLINEAR_TOLERANCE};
pub use reader::{
    decode_dicom_series, decode_dicom_series_borrowed, decode_dicom_series_borrowed_with_policy,
    decode_dicom_series_with_policy, literal_arraystring, load_dicom_from_series,
    load_dicom_from_series_with_budget, load_dicom_series_stored, load_dicom_series_with_metadata,
    load_dicom_series_with_metadata_with_budget, read_dicom_display_metadata_with_budget,
    read_dicom_series_stored, read_dicom_series_with_metadata,
    read_dicom_series_with_metadata_with_budget, scan_dicom_directory_with_budget,
    scan_dicom_files, scan_dicom_files_with_budget, scan_dicom_import_bytes,
    scan_dicom_import_bytes_with_budget, scan_dicom_import_catalog_owned, scan_dicom_instances,
    scan_dicom_instances_with_budget, scan_dicom_part10_bytes, scan_dicom_part10_bytes_with_budget,
    scan_dicom_part10_catalog, scan_dicom_part10_catalog_owned,
    scan_dicom_part10_owned_with_budget, scan_dicom_path, scan_dicom_path_with_budget,
    scan_dicom_stack_from_files, scan_dicom_stack_from_files_with_budget, CtStackGeometry,
    CtStackPolicy, CtTrajectoryPolicy, DecodedDicomSeries, DicomReadBudget, DicomReadMetadata,
    DicomSliceMetadata, DicomStoredImportError, DicomStoredSeries, HounsfieldFillError,
    OutOfFieldFill, PatientPosition, PixelPaddingPolicy, Radioactivity, ScannedDicomSeries,
    DICOM_STORED_SOURCE,
};
pub use reader::{
    image_sort_permutation, parse_dicom_time_of_day, DicomClockTime, ImageSortMode, ImageSortRecord,
};
pub use reader::{is_likely_dicom_input_bytes, is_likely_dicom_input_file};
pub use reader::{ClassicPetCalibration, StandaloneCt};
pub use reader::{DicomPixelAspect, DicomPixelAspectError, DicomPixelAspectSource};
pub use rt_dose::{
    read_rt_dose, write_rt_dose, RtDoseGrid, RtDoseSummationType, RtDoseType, RT_DOSE_SOP_CLASS_UID,
};
pub use rt_plan::{
    read_rt_plan, write_rt_plan, RtBeamInfo, RtFractionGroup, RtPlanInfo, RT_PLAN_SOP_CLASS_UID,
};
pub use rt_struct::{
    label_map_to_rt_struct, read_rt_struct, rt_roi_to_polydata, try_rt_roi_to_polydata,
    write_rt_struct, ContourGeometricType, RtContour, RtRoiInfo, RtRoiInterpretedType,
    RtStructureSet,
};
pub use seg::{
    dicom_seg_to_label_map, label_map_to_dicom_seg, read_dicom_seg, write_dicom_seg,
    DicomSegmentInfo, DicomSegmentation, FractionalCoding, FractionalType, SegEncoding,
    SegmentAlgorithmType, SegmentationType,
};
// Re-export series types and functions from the series submodule.
pub use ritk_dicom::diffusion::{
    read_dicom_gradient_scheme_from_file, read_dicom_gradient_scheme_from_files,
};
pub use ritk_dicom::PixelSignedness;
pub use series::{
    load_dicom_series, load_native_dicom_series, read_dicom_series, read_native_dicom_series,
    read_native_dicom_series_with_uid, scan_dicom_directory, DicomDisplayEvent, DicomReader,
    DicomSeriesInfo, DicomStudyCatalog,
};
pub use transfer_syntax::TransferSyntaxKind;
pub use writer::{
    write_dicom_series, write_dicom_series_native, write_dicom_series_with_metadata,
    CorrectedSeries, DicomWriteError, DicomWriter,
};
pub use writer_object::{model_to_in_mem, write_object as write_dicom_object};

/// Atlas-native-substrate DICOM reader implementing the unified image reader contract.
pub mod native {
    use crate::domain::{to_io_err, ImageReader};
    use coeus_core::ComputeBackend;
    use ritk_image::Image;
    use std::path::Path;

    /// Backend-bound DICOM series reader.
    pub struct DicomReader<B: ComputeBackend> {
        backend: B,
    }

    impl<B: ComputeBackend> DicomReader<B> {
        /// Create a reader that constructs images on `backend`.
        pub fn new(backend: B) -> Self {
            Self { backend }
        }
    }

    impl<B: ComputeBackend> ImageReader<Image<f32, B, 3>> for DicomReader<B> {
        fn read<P: AsRef<Path>>(&self, path: P) -> std::io::Result<Image<f32, B, 3>> {
            super::read_dicom_series_with_metadata(path, &self.backend)
                .map(|(image, _metadata)| image)
                .map_err(to_io_err)
        }
    }
}

pub use multiframe::{
    load_enhanced_pet_volumes, load_enhanced_pet_volumes_from_bytes,
    load_enhanced_pet_volumes_from_instances, EnhancedPetCoordinate, EnhancedPetDimension,
    EnhancedPetSelection, EnhancedPetVolume,
};

#[cfg(feature = "test-util")]
pub use multiframe::test_fixture::write_dynamic_gated_pet_concatenation;
