// SPDX-FileCopyrightText: 2026 Pierre Moulon and OpenMVG Rust contributors
// SPDX-License-Identifier: MIT OR Apache-2.0

//! EXIF-based per-image focal-length detection.
//!
//! The API distinguishes missing EXIF data from I/O and parse errors, so the dataset
//! loader can fall back to a focal length derived from the image size when EXIF gives none.

use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

const FULL_FRAME_WIDTH_MM: f64 = 36.0;
/// Diagonal of the 36 x 24 mm frame, which defines the 35 mm-equivalent focal length.
const FULL_FRAME_DIAGONAL_MM: f64 = 43.266_615_305_567_87;
const MIN_PLAUSIBLE_EQUIVALENT_MM: f64 = 3.0;
const MAX_PLAUSIBLE_EQUIVALENT_MM: f64 = 3_000.0;
const MAX_FOCAL_PLANE_AXIS_DISAGREEMENT: f64 = 0.02;
/// Long side of the smallest and largest sensors a focal-plane resolution may imply: below a
/// phone's, or above medium format's, the resolution is the wrong one.
const MIN_SENSOR_LONG_SIDE_MM: f64 = 2.0;
const MAX_SENSOR_LONG_SIDE_MM: f64 = 70.0;
/// How far a focal-plane or known-sensor-width focal may differ from the 35 mm-equivalent one
/// before the 35 mm equivalent wins: past rounding and the cameras that round it to a marketing
/// value, a density the image no longer matches or a width for another crop mode.
const MAX_FOCAL_PLANE_EQUIVALENT_DISAGREEMENT: f64 = 0.08;
const MAX_SENSOR_WIDTH_EQUIVALENT_DISAGREEMENT: f64 = 0.10;
/// Relative tolerance on an image aspect ratio matching the sensor's.
const ASPECT_TOLERANCE: f64 = 0.02;

#[derive(Debug, Clone, Copy)]
struct SensorWidthProfile {
    make: &'static str,
    model: &'static str,
    width_mm: f64,
}

/// Exact camera profiles used only when EXIF provides the physical focal length
/// but no focal-plane pixel density. Exact make+model matching avoids silently
/// assigning the wrong sensor to similarly named cameras.
const SENSOR_WIDTH_PROFILES: &[SensorWidthProfile] = &[
    SensorWidthProfile {
        make: "Canon",
        model: "Canon EOS 5D Mark II",
        width_mm: 36.0,
    },
    SensorWidthProfile {
        make: "Canon",
        model: "Canon EOS 70D",
        width_mm: 22.5,
    },
    // Values are independently recorded camera specifications, cross-checked
    // against the established openMVG camera-width database. Only the small
    // set needed by this workspace is retained here rather than copying that
    // separately licensed database wholesale.
    // The camera writes a rounded 24 mm equivalent even for 16:9 crops; the
    // physical 4.49 mm focal and sensor width are substantially more accurate.
    SensorWidthProfile {
        make: "DJI",
        model: "FC7303",
        width_mm: 6.16,
    },
    SensorWidthProfile {
        make: "EASTMAN KODAK COMPANY",
        model: "KODAK Z612 ZOOM DIGITAL CAMERA",
        width_mm: 5.744,
    },
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExifFocalSource {
    FocalPlaneResolution,
    KnownSensorWidth,
    Equivalent35mm,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExifFocalEstimate {
    pub focal_px: f64,
    pub source: ExifFocalSource,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExifCameraIdentity {
    pub make: Option<String>,
    pub model: Option<String>,
    pub body_serial_number: Option<String>,
    pub lens_model: Option<String>,
    pub lens_serial_number: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExifImageMetadata {
    pub camera: ExifCameraIdentity,
    /// The lens focal length in millimetres (`FocalLength`), whether or not it converts to pixels.
    pub focal_mm: Option<f64>,
    pub focal: Option<ExifFocalEstimate>,
    /// Why a source was overruled or ignored, when one was.
    pub warning: Option<String>,
}

#[derive(Debug, thiserror::Error)]
pub enum ExifFocalError {
    #[error("invalid image dimensions {width}x{height} for `{path}`")]
    InvalidDimensions {
        path: PathBuf,
        width: u32,
        height: u32,
    },
    #[error("failed to open image `{path}` for EXIF: {source}")]
    Open {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse EXIF from `{path}`: {source}")]
    Parse {
        path: PathBuf,
        #[source]
        source: exif::Error,
    },
}

/// Parse camera identity and focal metadata in one pass.
///
/// Focal sources are tried in descending reliability:
///
/// 1. Physical `FocalLength` with focal-plane X/Y pixel density, when the density implies a real
///    sensor size (2 to 70 mm on the long side).
/// 2. Physical `FocalLength` with an exact make+model sensor-width profile.
/// 3. Rounded `FocalLengthIn35mmFilm`, converted against the full-frame diagonal for the
///    camera's native sensor format. It comes last because it is integer-valued and some cameras
///    round it to a marketing value.
///
/// When the 35 mm equivalent is present, it also checks the first two: a focal-plane focal more
/// than 8% away, or a sensor-width focal more than 10% away, gives way to it with a warning.
pub fn exif_image_metadata(
    path: &Path,
    width: u32,
    height: u32,
) -> Result<Option<ExifImageMetadata>, ExifFocalError> {
    if width == 0 || height == 0 {
        return Err(ExifFocalError::InvalidDimensions {
            path: path.to_path_buf(),
            width,
            height,
        });
    }

    let file = File::open(path).map_err(|source| ExifFocalError::Open {
        path: path.to_path_buf(),
        source,
    })?;
    let exif = match read_exif(&mut BufReader::new(file)) {
        Ok(exif) => exif,
        Err(exif::Error::NotFound(_)) | Err(exif::Error::BlankValue(_)) => return Ok(None),
        Err(source) => {
            return Err(ExifFocalError::Parse {
                path: path.to_path_buf(),
                source,
            });
        }
    };

    let camera = ExifCameraIdentity {
        make: exif_ascii(&exif, exif::Tag::Make),
        model: exif_ascii(&exif, exif::Tag::Model),
        body_serial_number: exif_ascii(&exif, exif::Tag::BodySerialNumber),
        lens_model: exif_ascii(&exif, exif::Tag::LensModel),
        lens_serial_number: exif_ascii(&exif, exif::Tag::LensSerialNumber),
    };

    let fields = FocalFields::read(&exif, &camera);
    let (focal, warning) = estimate_focal(&fields, width, height);
    Ok(Some(ExifImageMetadata {
        camera,
        focal_mm: fields.focal_mm,
        focal,
        warning,
    }))
}

/// The tags [`exif_image_metadata`] reads, all from the primary image: the camera identity and
/// [`FocalFields::read`] read nothing else.
const READ_TAGS: [exif::Tag; 12] = [
    exif::Tag::Make,
    exif::Tag::Model,
    exif::Tag::BodySerialNumber,
    exif::Tag::LensModel,
    exif::Tag::LensSerialNumber,
    exif::Tag::FocalLength,
    exif::Tag::FocalLengthIn35mmFilm,
    exif::Tag::FocalPlaneXResolution,
    exif::Tag::FocalPlaneYResolution,
    exif::Tag::FocalPlaneResolutionUnit,
    exif::Tag::PixelXDimension,
    exif::Tag::PixelYDimension,
];

/// Largest EXIF block a JPEG can hold, its APP1 segment length being 16 bits: a longer PNG `eXIf`
/// chunk or TIFF tag value is not camera metadata.
const MAX_EXIF_BYTES: u64 = 0xFFFF;

const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// Parse the EXIF of a JPEG, PNG or TIFF file.
///
/// `kamadak-exif` reads containers without a bound: it loads a TIFF whole, buffers a JPEG up to
/// each `0xFF` byte, and reads a PNG `eXIf` chunk of any length. Here each format's EXIF block is
/// located and read with a bound, then parsed by [`exif::Reader::read_raw`]:
///
/// - JPEG: the APP1 `Exif` segment, among the segments before the scan, at most 64 KiB by its
///   16-bit length; the other segments are skipped, not read.
/// - PNG: the `eXIf` chunk before the image data, when at most [`MAX_EXIF_BYTES`] long; the
///   other chunks are skipped, not read.
/// - TIFF: the tags the focal estimate reads, through [`compact_tiff_exif`].
///
/// A JPEG or PNG without such a block, a malformed one, or another format has no EXIF:
/// [`exif::Error::NotFound`].
fn read_exif<R: BufRead + Seek>(reader: &mut R) -> Result<exif::Exif, exif::Error> {
    let head = reader.fill_buf()?;
    let block = if head.starts_with(b"II*\0") || head.starts_with(b"MM\0*") {
        Some(compact_tiff_exif(reader)?)
    } else if head.starts_with(&[0xFF, 0xD8]) {
        jpeg_exif(reader)
    } else if head.starts_with(&PNG_SIGNATURE) {
        png_exif(reader)
    } else {
        None
    };
    match block {
        Some(block) => exif::Reader::new().read_raw(block),
        None => Err(exif::Error::NotFound("no EXIF block")),
    }
}

/// The TIFF data of a JPEG's APP1 `Exif` segment. It walks the segments after SOI by their
/// lengths up to the scan, reading only APP1 segments, and stops at anything that is not a
/// segment marker.
fn jpeg_exif<R: Read + Seek>(reader: &mut R) -> Option<Vec<u8>> {
    const APP1: u8 = 0xE1;
    const START_OF_SCAN: u8 = 0xDA;
    reader.seek(SeekFrom::Start(2)).ok()?;
    loop {
        let mut marker = [0_u8; 4];
        reader.read_exact(&mut marker).ok()?;
        // A marker with a length: not a fill byte, SOI, EOI, TEM, or RSTn.
        if marker[0] != 0xFF
            || matches!(marker[1], 0x00 | 0x01 | 0xD0..=0xD9 | START_OF_SCAN | 0xFF)
        {
            return None;
        }
        let length = u16::from_be_bytes([marker[2], marker[3]]).checked_sub(2)?;
        if marker[1] == APP1 {
            let mut segment = vec![0_u8; usize::from(length)];
            reader.read_exact(&mut segment).ok()?;
            if let Some(tiff) = segment.strip_prefix(b"Exif\0\0") {
                return Some(tiff.to_vec());
            }
        } else {
            reader.seek(SeekFrom::Current(i64::from(length))).ok()?;
        }
    }
}

/// The data of a PNG's `eXIf` chunk. It walks the chunks by their lengths up to the image data,
/// reading only an `eXIf` chunk of at most [`MAX_EXIF_BYTES`].
fn png_exif<R: Read + Seek>(reader: &mut R) -> Option<Vec<u8>> {
    reader
        .seek(SeekFrom::Start(PNG_SIGNATURE.len() as u64))
        .ok()?;
    loop {
        let mut header = [0_u8; 8];
        reader.read_exact(&mut header).ok()?;
        let length = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
        match &header[4..] {
            b"eXIf" if u64::from(length) <= MAX_EXIF_BYTES => {
                let mut data = vec![0_u8; usize::try_from(length).ok()?];
                reader.read_exact(&mut data).ok()?;
                return Some(data);
            }
            b"eXIf" | b"IDAT" | b"IEND" => return None,
            // The chunk data, then its CRC.
            _ => {
                reader.seek(SeekFrom::Current(i64::from(length) + 4)).ok()?;
            }
        }
    }
}

/// The byte order of a TIFF file.
#[derive(Clone, Copy)]
struct ByteOrder {
    little: bool,
}

impl ByteOrder {
    fn u16(self, bytes: &[u8]) -> u16 {
        let bytes = [bytes[0], bytes[1]];
        if self.little {
            u16::from_le_bytes(bytes)
        } else {
            u16::from_be_bytes(bytes)
        }
    }

    fn u32(self, bytes: &[u8]) -> u32 {
        let bytes = [bytes[0], bytes[1], bytes[2], bytes[3]];
        if self.little {
            u32::from_le_bytes(bytes)
        } else {
            u32::from_be_bytes(bytes)
        }
    }

    fn bytes16(self, value: u16) -> [u8; 2] {
        if self.little {
            value.to_le_bytes()
        } else {
            value.to_be_bytes()
        }
    }

    fn bytes(self, value: u32) -> [u8; 4] {
        if self.little {
            value.to_le_bytes()
        } else {
            value.to_be_bytes()
        }
    }
}

/// A 12-byte TIFF directory entry, and its value when the value lies outside the entry.
type TiffEntry = ([u8; 12], Vec<u8>);

/// A small TIFF holding only the [`READ_TAGS`] of a TIFF's IFD0 and of its EXIF directory.
///
/// It reads the header, the two directories, and the values of the kept entries, the first of
/// each tag and at most [`MAX_EXIF_BYTES`] long, and never the pixels.
fn compact_tiff_exif<R: Read + Seek>(reader: &mut R) -> std::io::Result<Vec<u8>> {
    const EXIF_POINTER: u16 = 0x8769;
    let mut header = [0_u8; 8];
    reader.seek(SeekFrom::Start(0))?;
    reader.read_exact(&mut header)?;
    let order = ByteOrder {
        little: header[0] == b'I',
    };
    let ifd0 = tiff_directory(reader, order, order.u32(&header[4..]))?;
    let exif = match ifd0
        .iter()
        .find(|entry| order.u16(&entry[..2]) == EXIF_POINTER)
    {
        Some(pointer) => tiff_directory(reader, order, order.u32(&pointer[8..]))?,
        None => Vec::new(),
    };
    let ifd0 = read_tag_entries(reader, order, ifd0)?;
    let exif = read_tag_entries(reader, order, exif)?;

    // Header, IFD0 with the EXIF pointer last, the EXIF directory, then the values.
    let directory_len = |count: usize| 2 + 12 * count + 4;
    let exif_offset = 8 + directory_len(ifd0.len() + 1);
    let mut value_offset = exif_offset + directory_len(exif.len());
    let to_u32 = |value: usize| u32::try_from(value).map_err(std::io::Error::other);
    // The EXIF pointer: one LONG (type 4), its offset filled below.
    let mut pointer = [0_u8; 12];
    pointer[..2].copy_from_slice(&order.bytes16(EXIF_POINTER));
    pointer[2..4].copy_from_slice(&order.bytes16(4));
    pointer[4..8].copy_from_slice(&order.bytes(1));
    let mut out = header[..4].to_vec();
    out.extend(order.bytes(8));
    let mut values = Vec::new();
    for (entries, extra) in [(ifd0, Some(pointer)), (exif, None)] {
        let count = entries.len() + usize::from(extra.is_some());
        out.extend(order.bytes16(u16::try_from(count).map_err(std::io::Error::other)?));
        for (mut entry, value) in entries {
            if !value.is_empty() {
                entry[8..].copy_from_slice(&order.bytes(to_u32(value_offset)?));
                value_offset += value.len();
                values.extend(value);
            }
            out.extend(entry);
        }
        if let Some(mut pointer) = extra {
            pointer[8..].copy_from_slice(&order.bytes(to_u32(exif_offset)?));
            out.extend(pointer);
        }
        out.extend([0_u8; 4]);
    }
    out.extend(values);
    Ok(out)
}

/// The 12-byte entries of the TIFF directory at `offset`.
fn tiff_directory<R: Read + Seek>(
    reader: &mut R,
    order: ByteOrder,
    offset: u32,
) -> std::io::Result<Vec<[u8; 12]>> {
    reader.seek(SeekFrom::Start(u64::from(offset)))?;
    let mut count = [0_u8; 2];
    reader.read_exact(&mut count)?;
    let mut entries = vec![[0_u8; 12]; usize::from(order.u16(&count))];
    for entry in &mut entries {
        reader.read_exact(entry)?;
    }
    Ok(entries)
}

/// The first entry of each [`READ_TAGS`] tag among `entries`, with its value read when it lies
/// outside the entry; a value longer than [`MAX_EXIF_BYTES`] or of an unknown type is
/// dropped.
fn read_tag_entries<R: Read + Seek>(
    reader: &mut R,
    order: ByteOrder,
    entries: Vec<[u8; 12]>,
) -> std::io::Result<Vec<TiffEntry>> {
    let mut kept: Vec<TiffEntry> = Vec::new();
    for entry in entries {
        let tag = order.u16(&entry[..2]);
        if !READ_TAGS.iter().any(|read| read.number() == tag)
            || kept.iter().any(|(other, _)| order.u16(&other[..2]) == tag)
        {
            continue;
        }
        let unit: u64 = match order.u16(&entry[2..4]) {
            1 | 2 | 6 | 7 => 1,
            3 | 8 => 2,
            4 | 9 | 11 => 4,
            5 | 10 | 12 => 8,
            _ => continue,
        };
        let length = u64::from(order.u32(&entry[4..8])) * unit;
        if length > MAX_EXIF_BYTES {
            continue;
        }
        let mut value = Vec::new();
        if length > 4 {
            value = vec![0_u8; usize::try_from(length).map_err(std::io::Error::other)?];
            reader.seek(SeekFrom::Start(u64::from(order.u32(&entry[8..]))))?;
            reader.read_exact(&mut value)?;
        }
        kept.push((entry, value));
    }
    Ok(kept)
}

/// The EXIF values the focal estimate reads; a tag read here must be in [`READ_TAGS`], or a TIFF
/// never provides it.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct FocalFields {
    focal_mm: Option<f64>,
    focal_35mm: Option<f64>,
    /// `FocalPlaneXResolution` and `FocalPlaneYResolution`.
    plane_resolution: (Option<f64>, Option<f64>),
    plane_unit_mm: Option<f64>,
    /// `PixelXDimension` and `PixelYDimension`, the image size at capture.
    pixel_dimensions: (Option<u32>, Option<u32>),
    sensor_width_mm: Option<f64>,
}

impl FocalFields {
    fn read(exif: &exif::Exif, camera: &ExifCameraIdentity) -> Self {
        let field = |tag| exif.get_field(tag, exif::In::PRIMARY);
        let positive_rational = |tag| {
            field(tag)
                .and_then(|field| rational_value(&field.value))
                .filter(|value| *value > 0.0)
        };
        let positive_unsigned = |tag| {
            field(tag)
                .and_then(|field| unsigned_value(&field.value))
                .filter(|value| *value > 0)
        };
        Self {
            focal_mm: positive_rational(exif::Tag::FocalLength),
            focal_35mm: positive_unsigned(exif::Tag::FocalLengthIn35mmFilm).map(f64::from),
            plane_resolution: (
                positive_rational(exif::Tag::FocalPlaneXResolution),
                positive_rational(exif::Tag::FocalPlaneYResolution),
            ),
            plane_unit_mm: field(exif::Tag::FocalPlaneResolutionUnit)
                .map(|field| resolution_unit_mm(&field.value))
                .unwrap_or(Some(25.4)),
            pixel_dimensions: (
                positive_unsigned(exif::Tag::PixelXDimension),
                positive_unsigned(exif::Tag::PixelYDimension),
            ),
            sensor_width_mm: sensor_width_for(camera),
        }
    }
}

/// The focal estimate of a `width` x `height` image from `fields`, and why a source was
/// overruled or ignored, when one was. See [`exif_image_metadata`] for the order and the checks.
fn estimate_focal(
    fields: &FocalFields,
    width: u32,
    height: u32,
) -> (Option<ExifFocalEstimate>, Option<String>) {
    let estimate = |focal_px: f64, source| {
        plausible_focal(focal_px, width, height).then_some(ExifFocalEstimate { focal_px, source })
    };
    let equivalent = fields.focal_35mm.and_then(|focal_35mm| {
        estimate(
            focal_from_35mm(focal_35mm, fields.focal_mm, width, height),
            ExifFocalSource::Equivalent35mm,
        )
    });
    // A candidate the 35 mm equivalent contradicts gives way to it.
    let checked = |candidate: ExifFocalEstimate, tolerance: f64, name: &str| match equivalent {
        Some(equivalent)
            if relative_difference(candidate.focal_px, equivalent.focal_px) > tolerance =>
        {
            let warning = format!(
                "the {name} gives a focal length of {:.0} px and the 35 mm equivalent {:.0} px; \
                 using the 35 mm equivalent",
                candidate.focal_px, equivalent.focal_px
            );
            (Some(equivalent), Some(warning))
        }
        _ => (Some(candidate), None),
    };

    let mut warning = None;
    if let Some(focal_mm) = fields.focal_mm {
        let plane = fields
            .plane_unit_mm
            .and_then(|unit_mm| {
                focal_from_plane_resolution(fields, focal_mm, unit_mm, width, height)
            })
            .and_then(|focal_px| estimate(focal_px, ExifFocalSource::FocalPlaneResolution));
        if let Some(plane) = plane {
            let sensor_mm = f64::from(width.max(height)) * focal_mm / plane.focal_px;
            if (MIN_SENSOR_LONG_SIDE_MM..=MAX_SENSOR_LONG_SIDE_MM).contains(&sensor_mm) {
                return checked(
                    plane,
                    MAX_FOCAL_PLANE_EQUIVALENT_DISAGREEMENT,
                    "focal-plane resolution",
                );
            }
            warning = Some(format!(
                "the focal-plane resolution implies a {sensor_mm:.1} mm sensor; it is ignored"
            ));
        }
        let known_width = fields.sensor_width_mm.and_then(|sensor_width_mm| {
            estimate(
                focal_from_sensor_width(focal_mm, sensor_width_mm, width.max(height)),
                ExifFocalSource::KnownSensorWidth,
            )
        });
        if let Some(known_width) = known_width {
            let (focal, overruled) = checked(
                known_width,
                MAX_SENSOR_WIDTH_EQUIVALENT_DISAGREEMENT,
                "known sensor width",
            );
            return (focal, overruled.or(warning));
        }
    }
    (equivalent, warning)
}

/// `|a - b|` relative to the larger of the two.
fn relative_difference(a: f64, b: f64) -> f64 {
    (a - b).abs() / a.max(b)
}

/// Aspect ratio of a camera's native sensor format, which its 35 mm equivalent refers to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NativeFormat {
    ThreeByTwo,
    FourByThree,
}

impl NativeFormat {
    /// The format of a camera whose 35 mm equivalent is `focal_35mm` at `focal_mm`. Full frame
    /// and APS-C (crop factor up to 1.6) and 1-inch sensors (2.7) are 3:2; Four Thirds (2.0) and
    /// the small sensors of phones, compacts, drones, and action cameras (above 3.2) are 4:3.
    /// Without the physical focal length, a 4:3 image is taken for its sensor's format.
    fn of(focal_35mm: f64, focal_mm: Option<f64>, image_aspect: f64) -> Self {
        match focal_mm.map(|focal_mm| focal_35mm / focal_mm) {
            Some(crop) if crop < 1.8 || (2.3..3.2).contains(&crop) => Self::ThreeByTwo,
            Some(_) => Self::FourByThree,
            None if (image_aspect / (4.0 / 3.0) - 1.0).abs() < ASPECT_TOLERANCE => {
                Self::FourByThree
            }
            None => Self::ThreeByTwo,
        }
    }

    /// Long-side over short-side ratio.
    fn aspect(self) -> f64 {
        match self {
            Self::ThreeByTwo => 1.5,
            Self::FourByThree => 4.0 / 3.0,
        }
    }

    /// Long side, in millimetres, of the full-frame frame with the same diagonal and this aspect.
    fn equivalent_long_side_mm(self) -> f64 {
        match self {
            Self::ThreeByTwo => FULL_FRAME_WIDTH_MM,
            Self::FourByThree => FULL_FRAME_DIAGONAL_MM * 0.8,
        }
    }
}

/// Read a focal estimate while preserving I/O and EXIF parse failures.
#[cfg(test)]
fn exif_focal_estimate(
    path: &Path,
    width: u32,
    height: u32,
) -> Result<Option<ExifFocalEstimate>, ExifFocalError> {
    Ok(exif_image_metadata(path, width, height)?.and_then(|metadata| metadata.focal))
}

/// Focal length in pixels from a 35 mm equivalent, which makers define by the diagonal of the
/// camera's native sensor. An image as wide as that sensor, or wider (16:9), spans its long side;
/// a narrower one (1:1, or 4:3 from a 3:2 sensor) spans its short side.
fn focal_from_35mm(focal_35mm: f64, focal_mm: Option<f64>, width: u32, height: u32) -> f64 {
    let long_side = f64::from(width.max(height));
    let image_aspect = long_side / f64::from(width.min(height));
    let format = NativeFormat::of(focal_35mm, focal_mm, image_aspect);
    let format_long_side_mm = format.equivalent_long_side_mm();
    let image_long_side_mm = if image_aspect >= format.aspect() * (1.0 - ASPECT_TOLERANCE) {
        format_long_side_mm
    } else {
        format_long_side_mm * image_aspect / format.aspect()
    };
    focal_35mm / image_long_side_mm * long_side
}

fn focal_from_sensor_width(focal_mm: f64, sensor_width_mm: f64, long_image_side: u32) -> f64 {
    focal_mm / sensor_width_mm * f64::from(long_image_side)
}

/// Whether `focal_px` is a 3 mm to 3000 mm full-frame equivalent for a `width` x `height` image.
pub(super) fn plausible_focal(focal_px: f64, width: u32, height: u32) -> bool {
    if !focal_px.is_finite() || focal_px <= 0.0 || width == 0 || height == 0 {
        return false;
    }
    let equivalent_mm = focal_px * FULL_FRAME_WIDTH_MM / f64::from(width.max(height));
    (MIN_PLAUSIBLE_EQUIVALENT_MM..=MAX_PLAUSIBLE_EQUIVALENT_MM).contains(&equivalent_mm)
}

fn focal_from_plane_resolution(
    fields: &FocalFields,
    focal_mm: f64,
    unit_mm: f64,
    width: u32,
    height: u32,
) -> Option<f64> {
    let (pixel_x, pixel_y) = fields.pixel_dimensions;
    // Pixels rotated after capture, with the capture size left in EXIF: the sensor's X and Y run
    // along the stored height and width.
    let rotated = matches!(
        (pixel_x, pixel_y),
        (Some(x), Some(y)) if x != y && (width, height) == (y, x)
    );
    let (along_x, along_y) = if rotated {
        (height, width)
    } else {
        (width, height)
    };
    let estimate_axis = |resolution: Option<f64>, recorded_dimension: Option<u32>, current: u32| {
        let resolution = resolution?;
        let scale = recorded_dimension
            .map(|dimension| f64::from(current) / f64::from(dimension))
            .unwrap_or(1.0);
        let focal_px = focal_mm * resolution / unit_mm * scale;
        (focal_px.is_finite() && focal_px > 0.0).then_some(focal_px)
    };

    let focal_x = estimate_axis(fields.plane_resolution.0, pixel_x, along_x);
    let focal_y = estimate_axis(fields.plane_resolution.1, pixel_y, along_y);
    match (focal_x, focal_y) {
        (Some(x), Some(y)) => select_consistent_focal_plane_axes(x, y),
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    }
}

fn select_consistent_focal_plane_axes(focal_x: f64, focal_y: f64) -> Option<f64> {
    let disagreement = (focal_x - focal_y).abs() / focal_x.max(focal_y);
    (disagreement <= MAX_FOCAL_PLANE_AXIS_DISAGREEMENT).then_some((focal_x + focal_y) * 0.5)
}

fn sensor_width_for(camera: &ExifCameraIdentity) -> Option<f64> {
    let make = camera.make.as_deref()?.trim();
    let model = camera.model.as_deref()?.trim();
    SENSOR_WIDTH_PROFILES
        .iter()
        .find(|profile| {
            make.eq_ignore_ascii_case(profile.make) && model.eq_ignore_ascii_case(profile.model)
        })
        .map(|profile| profile.width_mm)
}

fn rational_value(value: &exif::Value) -> Option<f64> {
    let value = match value {
        exif::Value::Rational(values) => values.first().map(|value| value.to_f64()),
        exif::Value::SRational(values) => values.first().map(|value| value.to_f64()),
        _ => None,
    }?;
    value.is_finite().then_some(value)
}

fn unsigned_value(value: &exif::Value) -> Option<u32> {
    match value {
        exif::Value::Byte(values) => values.first().copied().map(u32::from),
        exif::Value::Short(values) => values.first().copied().map(u32::from),
        exif::Value::Long(values) => values.first().copied(),
        _ => None,
    }
}

fn resolution_unit_mm(value: &exif::Value) -> Option<f64> {
    match unsigned_value(value)? {
        2 => Some(25.4),
        3 => Some(10.0),
        4 => Some(1.0),
        5 => Some(0.001),
        _ => None,
    }
}

fn ascii_value(value: &exif::Value) -> Option<String> {
    match value {
        exif::Value::Ascii(values) => values.first().map(|bytes| {
            String::from_utf8_lossy(bytes)
                .trim_matches(|character: char| character == '\0' || character.is_whitespace())
                .to_owned()
        }),
        _ => None,
    }
}

fn exif_ascii(exif: &exif::Exif, tag: exif::Tag) -> Option<String> {
    exif.get_field(tag, exif::In::PRIMARY)
        .and_then(|field| ascii_value(&field.value))
        .filter(|value| !value.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, Luma};
    use tempfile::TempDir;

    #[test]
    fn missing_file_is_reported_by_checked_api() {
        let path = Path::new("/nonexistent/path.jpg");
        assert!(matches!(
            exif_focal_estimate(path, 100, 100),
            Err(ExifFocalError::Open { .. })
        ));
    }

    #[test]
    fn image_without_exif_is_not_an_error() {
        let root = TempDir::new().unwrap();
        let path = root.path().join("plain.jpg");
        GrayImage::from_pixel(32, 24, Luma([127]))
            .save(&path)
            .unwrap();

        assert_eq!(exif_focal_estimate(&path, 32, 24).unwrap(), None);
    }

    /// A classic little-endian TIFF whose IFD0, with `Make` and the EXIF pointer, and EXIF
    /// directory, with `FocalLength` and `FocalLengthIn35mmFilm`, lie after `pixel_bytes` bytes
    /// of image data, as libtiff writes them: the header, then what follows the image data.
    fn tiff_with_exif_after(pixel_bytes: u64) -> (Vec<u8>, Vec<u8>) {
        let ifd0 = u32::try_from(8 + pixel_bytes).unwrap();
        let entry = |tag: u16, kind: u16, count: u32, value: u32| {
            [
                &tag.to_le_bytes()[..],
                &kind.to_le_bytes(),
                &count.to_le_bytes(),
                &value.to_le_bytes(),
            ]
            .concat()
        };
        // IFD0: 2 entries; EXIF IFD: 2 entries; then "Acme\0" and the 35/1 rational.
        let exif_ifd = ifd0 + 2 + 2 * 12 + 4;
        let make = exif_ifd + 2 + 2 * 12 + 4;
        let focal = make + 5;
        let mut tail = Vec::new();
        tail.extend(2_u16.to_le_bytes());
        tail.extend(entry(0x010f, 2, 5, make));
        tail.extend(entry(0x8769, 4, 1, exif_ifd));
        tail.extend(0_u32.to_le_bytes());
        tail.extend(2_u16.to_le_bytes());
        tail.extend(entry(0x920a, 5, 1, focal));
        tail.extend(entry(0xa405, 3, 1, 50));
        tail.extend(0_u32.to_le_bytes());
        tail.extend(b"Acme\0");
        tail.extend(35_u32.to_le_bytes());
        tail.extend(1_u32.to_le_bytes());
        let mut header = b"II*\0".to_vec();
        header.extend(ifd0.to_le_bytes());
        (header, tail)
    }

    /// Reads `inner`, counting the bytes read and failing past `limit`.
    struct Bounded<R> {
        inner: R,
        read: u64,
        limit: u64,
    }

    impl<R: std::io::Read> std::io::Read for Bounded<R> {
        fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
            let count = self.inner.read(buffer)?;
            self.read += count as u64;
            if self.read > self.limit {
                return Err(std::io::Error::other("read past the limit"));
            }
            Ok(count)
        }
    }

    impl<R: Seek> Seek for Bounded<R> {
        fn seek(&mut self, position: std::io::SeekFrom) -> std::io::Result<u64> {
            self.inner.seek(position)
        }
    }

    /// The EXIF of a 1 GiB TIFF, stored sparse, is read without reading its pixels.
    #[test]
    fn tiff_exif_is_read_without_reading_the_whole_file() {
        use std::io::Write;
        const PIXEL_BYTES: u64 = 1 << 30;
        let root = TempDir::new().unwrap();
        let path = root.path().join("large.tif");
        let (header, tail) = tiff_with_exif_after(PIXEL_BYTES);
        let mut file = File::create(&path).unwrap();
        file.write_all(&header).unwrap();
        file.set_len(8 + PIXEL_BYTES).unwrap();
        file.seek(std::io::SeekFrom::End(0)).unwrap();
        file.write_all(&tail).unwrap();
        drop(file);

        let mut reader = BufReader::new(Bounded {
            inner: File::open(&path).unwrap(),
            read: 0,
            limit: 1 << 20,
        });
        let exif = read_exif(&mut reader).unwrap();

        // The same fields as `kamadak-exif` reads from the whole file, here a small one.
        let (header, tail) = tiff_with_exif_after(16);
        let whole = exif::Reader::new()
            .read_raw([header, vec![0; 16], tail].concat())
            .unwrap();
        for exif in [exif, whole] {
            assert_eq!(exif_ascii(&exif, exif::Tag::Make).as_deref(), Some("Acme"));
            let fields = FocalFields::read(&exif, &ExifCameraIdentity::default());
            assert_eq!(fields.focal_mm, Some(35.0));
            assert_eq!(fields.focal_35mm, Some(50.0));
        }
    }

    /// A sparse file of `gap` zero bytes between `head` and `tail`, read through a [`Bounded`]
    /// reader that fails past 1 MiB.
    fn bounded_sparse(root: &Path, head: &[u8], gap: u64, tail: &[u8]) -> BufReader<Bounded<File>> {
        use std::io::Write;
        let path = root.join("sparse");
        let mut file = File::create(&path).unwrap();
        file.write_all(head).unwrap();
        file.set_len(head.len() as u64 + gap).unwrap();
        file.seek(std::io::SeekFrom::End(0)).unwrap();
        file.write_all(tail).unwrap();
        BufReader::new(Bounded {
            inner: File::open(&path).unwrap(),
            read: 0,
            limit: 1 << 20,
        })
    }

    /// The TIFF payload of [`tiff_with_exif_after`], with no image data.
    fn exif_payload() -> Vec<u8> {
        let (header, tail) = tiff_with_exif_after(0);
        [header, tail].concat()
    }

    fn assert_acme(exif: &exif::Exif) {
        assert_eq!(exif_ascii(exif, exif::Tag::Make).as_deref(), Some("Acme"));
        let fields = FocalFields::read(exif, &ExifCameraIdentity::default());
        assert_eq!(fields.focal_mm, Some(35.0));
    }

    /// A JPEG is read segment by segment up to its scan: its APP1 `Exif` segment is found, and a
    /// file whose bytes after SOI are no segment, here 1 GiB of zeros, has no EXIF and is not read
    /// on.
    #[test]
    fn jpeg_exif_is_read_from_its_segments_only() {
        let root = TempDir::new().unwrap();
        let payload = exif_payload();
        let mut jpeg = vec![0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x04, 0x00, 0x00];
        jpeg.extend([0xFF, 0xE1]);
        jpeg.extend(u16::try_from(2 + 6 + payload.len()).unwrap().to_be_bytes());
        jpeg.extend(b"Exif\0\0");
        jpeg.extend(&payload);
        jpeg.extend([0xFF, 0xDA, 0x00, 0x02]);
        let mut reader = bounded_sparse(root.path(), &jpeg, 1 << 30, &[0xFF, 0xD9]);
        assert_acme(&read_exif(&mut reader).unwrap());

        let mut reader = bounded_sparse(root.path(), &[0xFF, 0xD8], 1 << 30, &[0xFF, 0xD9]);
        let result = read_exif(&mut reader).err();
        assert!(
            matches!(result, Some(exif::Error::NotFound(_))),
            "{result:?}"
        );
    }

    /// A PNG is read chunk by chunk up to its image data: its `eXIf` chunk is found, and one longer
    /// than an EXIF block, here 1 GiB, counts as no EXIF and is not read.
    #[test]
    fn png_exif_is_read_from_a_bounded_chunk_only() {
        const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        let root = TempDir::new().unwrap();
        let chunk = |kind: &[u8], data: &[u8]| {
            let mut chunk = u32::try_from(data.len()).unwrap().to_be_bytes().to_vec();
            chunk.extend(kind);
            chunk.extend(data);
            chunk.extend([0; 4]);
            chunk
        };
        let png = [
            SIGNATURE.to_vec(),
            chunk(b"tEXt", b"Comment\0large file"),
            chunk(b"eXIf", &exif_payload()),
            chunk(b"IDAT", &[]),
        ]
        .concat();
        let mut reader = bounded_sparse(root.path(), &png, 1 << 30, &chunk(b"IEND", &[]));
        assert_acme(&read_exif(&mut reader).unwrap());

        let mut huge = SIGNATURE.to_vec();
        huge.extend((1_u32 << 30).to_be_bytes());
        huge.extend(b"eXIf");
        let mut reader = bounded_sparse(root.path(), &huge, 1 << 30, &[0; 4]);
        let result = read_exif(&mut reader).err();
        assert!(
            matches!(result, Some(exif::Error::NotFound(_))),
            "{result:?}"
        );
    }

    #[test]
    fn zero_dimensions_are_rejected() {
        assert!(matches!(
            exif_focal_estimate(Path::new("unused.jpg"), 0, 10),
            Err(ExifFocalError::InvalidDimensions { .. })
        ));
    }

    fn close(actual: f64, expected: f64, relative: f64) -> bool {
        relative_difference(actual, expected) <= relative
    }

    #[test]
    fn equivalent_35mm_follows_the_diagonal_of_the_native_format() {
        // A full 3:2 frame spans the 36 mm side, exactly as before.
        assert_eq!(
            focal_from_35mm(50.0, Some(50.0), 6000, 4000),
            50.0 / 36.0 * 6000.0
        );
        // A full 4:3 frame (crop factor 6, a small sensor) spans 0.8 x 43.27 mm.
        let four_by_three = focal_from_35mm(35.0, Some(5.85), 2304, 1728);
        assert!(close(four_by_three, 35.0 / 34.613_292 * 2304.0, 1e-6));
        // A 16:9 image of a 4:3 sensor keeps its full width.
        assert!(close(
            focal_from_35mm(24.0, Some(4.49), 4000, 2250),
            24.0 / 34.613_292 * 4000.0,
            1e-6
        ));
        // Cropping changes no focal length in pixels: a 1:1 crop of the 4:3 frame, and a 4:3
        // crop of a 3:2 frame, give the focal of the full frame.
        assert!(close(
            focal_from_35mm(35.0, Some(5.85), 1728, 1728),
            four_by_three,
            1e-9
        ));
        assert!(close(
            focal_from_35mm(50.0, Some(50.0), 5333, 4000),
            50.0 / 36.0 * 6000.0,
            1e-3
        ));
        // Without the physical focal length, a 4:3 image is its sensor's format.
        assert!(close(
            focal_from_35mm(28.0, None, 4000, 3000),
            28.0 / 34.613_292 * 4000.0,
            1e-6
        ));
    }

    #[test]
    fn equivalent_35mm_of_a_real_compact_matches_its_sensor_width() {
        // KODAK Z612: 5.85 mm on a 5.744 mm wide 1/2.5" sensor, written as a 35 mm equivalent.
        let sensor_width = focal_from_sensor_width(5.85, 5.744, 2304);
        let equivalent = focal_from_35mm(35.0, Some(5.85), 2304, 1728);
        assert!(close(equivalent, sensor_width, 0.01));
        // The width-based reading of the same tag is 4.5% short.
        assert!(!close(35.0 / 36.0 * 2304.0, sensor_width, 0.04));
    }

    /// A Canon EOS 70D image: 22.5 mm wide sensor, 5472 x 3648 pixels, density in pixels/inch.
    fn canon_like(focal_mm: f64) -> FocalFields {
        let pixels_per_inch = 5472.0 / 22.5 * 25.4;
        FocalFields {
            focal_mm: Some(focal_mm),
            plane_resolution: (Some(pixels_per_inch), Some(pixels_per_inch)),
            plane_unit_mm: Some(25.4),
            pixel_dimensions: (Some(5472), Some(3648)),
            ..FocalFields::default()
        }
    }

    #[test]
    fn a_consistent_focal_plane_resolution_is_used() {
        let (focal, warning) = estimate_focal(&canon_like(24.0), 5472, 3648);
        let focal = focal.unwrap();
        assert_eq!(focal.source, ExifFocalSource::FocalPlaneResolution);
        assert!(close(focal.focal_px, 24.0 / 22.5 * 5472.0, 1e-9));
        assert_eq!(warning, None);
    }

    #[test]
    fn rotated_pixels_with_the_capture_size_keep_the_focal_plane_resolution() {
        // Stored as a portrait while EXIF still says 5472 x 3648: each axis would otherwise be
        // rescaled by 2/3 and 3/2 and the two would disagree.
        let (focal, _) = estimate_focal(&canon_like(24.0), 3648, 5472);
        let focal = focal.unwrap();
        assert_eq!(focal.source, ExifFocalSource::FocalPlaneResolution);
        assert!(close(focal.focal_px, 24.0 / 22.5 * 5472.0, 1e-9));
    }

    #[test]
    fn a_focal_plane_resolution_far_from_the_35mm_equivalent_gives_way() {
        // The density says 22.5 mm wide; the 35 mm equivalent says APS-C at 1.6, 36/1.6 = 22.5 mm
        // too, so it agrees. Halving the density (a resize the tags did not follow) disagrees.
        let mut fields = canon_like(24.0);
        fields.focal_35mm = Some(38.0);
        let (focal, warning) = estimate_focal(&fields, 5472, 3648);
        assert_eq!(focal.unwrap().source, ExifFocalSource::FocalPlaneResolution);
        assert_eq!(warning, None);

        fields.plane_resolution = (
            fields.plane_resolution.0.map(|value| value * 2.0),
            fields.plane_resolution.1.map(|value| value * 2.0),
        );
        let (focal, warning) = estimate_focal(&fields, 5472, 3648);
        let focal = focal.unwrap();
        assert_eq!(focal.source, ExifFocalSource::Equivalent35mm);
        assert!(close(focal.focal_px, 38.0 / 36.0 * 5472.0, 1e-9));
        assert!(warning.unwrap().contains("focal-plane resolution"));
    }

    #[test]
    fn a_focal_plane_resolution_implying_no_real_sensor_is_ignored() {
        // A density 20x too high implies a 1.1 mm sensor, though its 768 mm equivalent alone
        // would pass; the known sensor width takes over.
        let mut fields = canon_like(24.0);
        fields.plane_resolution = (
            fields.plane_resolution.0.map(|value| value * 20.0),
            fields.plane_resolution.1.map(|value| value * 20.0),
        );
        fields.sensor_width_mm = Some(22.5);
        let (focal, warning) = estimate_focal(&fields, 5472, 3648);
        assert_eq!(focal.unwrap().source, ExifFocalSource::KnownSensorWidth);
        assert!(warning.unwrap().contains("mm sensor"));
    }

    #[test]
    fn a_sensor_width_for_another_crop_mode_gives_way_to_the_35mm_equivalent() {
        // A full-frame width on an image shot in a 1.5x crop mode, which its 35 mm equivalent
        // records.
        let fields = FocalFields {
            focal_mm: Some(50.0),
            focal_35mm: Some(75.0),
            sensor_width_mm: Some(36.0),
            ..FocalFields::default()
        };
        let (focal, warning) = estimate_focal(&fields, 6000, 4000);
        let focal = focal.unwrap();
        assert_eq!(focal.source, ExifFocalSource::Equivalent35mm);
        assert!(close(focal.focal_px, 75.0 / 36.0 * 6000.0, 1e-9));
        assert!(warning.unwrap().contains("known sensor width"));
    }

    #[test]
    fn a_sensor_width_near_a_marketing_35mm_equivalent_is_kept() {
        // DJI FC7303 writes 24 mm for a 26 mm field of view; its sensor width is the better source.
        let fields = FocalFields {
            focal_mm: Some(4.49),
            focal_35mm: Some(24.0),
            sensor_width_mm: Some(6.16),
            ..FocalFields::default()
        };
        let (focal, warning) = estimate_focal(&fields, 4000, 2250);
        let focal = focal.unwrap();
        assert_eq!(focal.source, ExifFocalSource::KnownSensorWidth);
        assert!(close(focal.focal_px, 4.49 / 6.16 * 4000.0, 1e-9));
        assert_eq!(warning, None);
    }

    #[test]
    fn physical_focal_and_sensor_width_handle_cropped_aspect_ratios() {
        let focal_px = focal_from_sensor_width(4.49, 6.16, 4000);
        assert!((focal_px - 2_915.584_415_584_415_6).abs() < 1e-9);

        let camera = ExifCameraIdentity {
            make: Some("dji".to_owned()),
            model: Some("fc7303".to_owned()),
            body_serial_number: None,
            lens_model: None,
            lens_serial_number: None,
        };
        assert_eq!(sensor_width_for(&camera), Some(6.16));
    }

    #[test]
    fn observed_camera_profiles_are_exact() {
        let camera = |make: &str, model: &str| ExifCameraIdentity {
            make: Some(make.to_owned()),
            model: Some(model.to_owned()),
            ..ExifCameraIdentity::default()
        };
        assert_eq!(
            sensor_width_for(&camera("Canon", "Canon EOS 70D")),
            Some(22.5)
        );
        assert_eq!(
            sensor_width_for(&camera(
                "EASTMAN KODAK COMPANY",
                "KODAK Z612 ZOOM DIGITAL CAMERA"
            )),
            Some(5.744)
        );
    }

    #[test]
    fn sensor_profiles_require_exact_make_and_model() {
        let wrong_make = ExifCameraIdentity {
            make: Some("Not DJI".to_owned()),
            model: Some("FC7303".to_owned()),
            body_serial_number: None,
            lens_model: None,
            lens_serial_number: None,
        };
        let partial_model = ExifCameraIdentity {
            make: Some("DJI".to_owned()),
            model: Some("FC7303 copy".to_owned()),
            body_serial_number: None,
            lens_model: None,
            lens_serial_number: None,
        };
        assert_eq!(sensor_width_for(&wrong_make), None);
        assert_eq!(sensor_width_for(&partial_model), None);
    }

    #[test]
    fn focal_plane_axes_must_agree() {
        assert_eq!(
            select_consistent_focal_plane_axes(1000.0, 1005.0),
            Some(1002.5)
        );
        assert_eq!(select_consistent_focal_plane_axes(1000.0, 1050.0), None);
    }

    #[test]
    fn focal_plane_units_cover_standard_and_extended_encodings() {
        assert_eq!(resolution_unit_mm(&exif::Value::Short(vec![2])), Some(25.4));
        assert_eq!(resolution_unit_mm(&exif::Value::Short(vec![3])), Some(10.0));
        assert_eq!(resolution_unit_mm(&exif::Value::Short(vec![4])), Some(1.0));
        assert_eq!(
            resolution_unit_mm(&exif::Value::Short(vec![5])),
            Some(0.001)
        );
        assert_eq!(resolution_unit_mm(&exif::Value::Short(vec![1])), None);
    }

    #[test]
    fn legitimate_wide_and_telephoto_lenses_are_plausible() {
        assert!(plausible_focal(
            focal_from_35mm(8.0, None, 6000, 4000),
            6000,
            4000
        ));
        assert!(plausible_focal(
            focal_from_35mm(135.0, None, 6000, 4000),
            6000,
            4000
        ));
        assert!(!plausible_focal(
            focal_from_35mm(10_000.0, None, 6000, 4000),
            6000,
            4000
        ));
    }

    #[test]
    fn invalid_rationals_are_rejected() {
        let invalid = exif::Value::Rational(vec![exif::Rational { num: 1, denom: 0 }]);
        assert_eq!(rational_value(&invalid), None);
    }
}
