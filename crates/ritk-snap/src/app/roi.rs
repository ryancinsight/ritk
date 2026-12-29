//! Measure a region on its stored physical plane without extracting a slice.
use crate::tools::interaction::{
    Annotation, AnnotationLocation, MeasurementError, RoiIntensity, RoiShape,
};
use crate::ui::map_view_row_col_to_voxel;
use crate::LoadedVolume;
use ritk_statistics::population::IntensityPopulation;

impl RoiShape {
    pub(crate) fn retained(annotation: &Annotation) -> Option<Self> {
        match *annotation {
            Annotation::RoiRect {
                top_left,
                bottom_right,
                ..
            } => Some(Self::Rect(top_left, bottom_right)),
            Annotation::RoiEllipse { center, radii, .. } => Some(Self::Ellipse(center, radii)),
            _ => None,
        }
    }

    pub(super) fn measure(
        self,
        volume: &LoadedVolume,
        location: AnnotationLocation,
        spacing: [f32; 2],
    ) -> Result<RoiIntensity, MeasurementError> {
        let AnnotationLocation { plane, slice } = location;
        if volume.shape.get(plane).is_none_or(|&n| slice >= n) {
            return Err(MeasurementError::MissingVolume);
        }
        let (width, height) = volume.slice_dimensions(plane);
        let mut population = IntensityPopulation::default();
        let area = self.visit(width, height, spacing, |row, col| {
            let voxel @ [z, y, x] = map_view_row_col_to_voxel(plane, slice, row, col);
            population.push_if(volume.pixel_at(z, y, x), !volume.is_padding_at(voxel));
        });
        let kind = match self {
            Self::Rect(..) => "rectangle ROI",
            Self::Ellipse(..) => "ellipse ROI",
        };
        RoiIntensity::from_population(population, area).finite(kind)
    }

    pub(super) fn measured(self, location: AnnotationLocation, stats: RoiIntensity) -> Annotation {
        let RoiIntensity {
            mean,
            standard_deviation: std_dev,
            min,
            max,
            area_mm2,
            excluded,
            ..
        } = stats;
        let location = Some(location);
        match self {
            Self::Rect(a, b) => Annotation::RoiRect {
                location,
                top_left: [a[0].min(b[0]), a[1].min(b[1])],
                bottom_right: [a[0].max(b[0]), a[1].max(b[1])],
                mean,
                std_dev,
                min,
                max,
                area_mm2,
                excluded,
            },
            Self::Ellipse(center, radii) => Annotation::RoiEllipse {
                location,
                center,
                radii,
                mean,
                std_dev,
                min,
                max,
                area_mm2,
                excluded,
            },
        }
    }
}
