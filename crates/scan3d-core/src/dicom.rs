use dicom_dictionary_std::tags;
use dicom_object::{open_file, DefaultDicomObject, InMemDicomObject, OpenFileOptions, Tag};
use dicom_pixeldata::{ConvertOptions, ModalityLutOption, PixelDecoder, VoiLutOption};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

const TOL_HUECO: f64 = 1.5;
const TOL_TILT_DEG: f64 = 0.5;
const TOL_ISO: f64 = 0.001;
use crate::{MAX_EJE, MAX_VOL_BYTES as MAX_VOL};

// Secuencias Enhanced CT / Enhanced Multiframe CBCT (Planmeca, Carestream, NewTom, Morita, Vatech, i-CAT, Sirona)
const TAG_SHARED_FG: Tag = Tag(0x5200, 0x9229);
const TAG_PER_FRAME_FG: Tag = Tag(0x5200, 0x9230);
const TAG_PIXEL_MEASURES_SEQ: Tag = Tag(0x0028, 0x9110);
const TAG_PLANE_POS_SEQ: Tag = Tag(0x0020, 0x9113);
const TAG_PLANE_ORI_SEQ: Tag = Tag(0x0020, 0x9116);
const TAG_PIXEL_VAL_TRANS_SEQ: Tag = Tag(0x0028, 0x9145);
const TAG_GRID_FRAME_OFFSET_VEC: Tag = Tag(0x3004, 0x000C);
const TAG_NOMINAL_SCANNED_PS: Tag = Tag(0x0018, 0x2010);
const TAG_DETECTOR_ELEM_SPACING: Tag = Tag(0x0018, 0x7022);
const TAG_RECON_DIAMETER: Tag = Tag(0x0018, 0x1100);
const TAG_FOV_DIMENSIONS: Tag = Tag(0x0018, 0x1149);
const TAG_DIST_SRC_DET: Tag = Tag(0x0018, 0x1110);
const TAG_DIST_SRC_PAT: Tag = Tag(0x0018, 0x1111);
const TAG_EST_MAG_FACTOR: Tag = Tag(0x0018, 0x1114);
const TAG_PIXEL_ASPECT_RATIO: Tag = Tag(0x0028, 0x0034);
const TAG_SLICE_LOCATION: Tag = Tag(0x0020, 0x1041);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PatientMeta {
    pub nombre: String,
    pub id: String,
    pub nac: String,
    pub sexo: String,
    pub fecha: String,
    pub institucion: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemuestreoMeta {
    #[serde(rename = "stOriginal")]
    pub st_original: f64,
    #[serde(rename = "nzOriginal")]
    pub nz_original: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibracionMeta {
    pub formato: String,
    pub fabricante: String,
    pub modelo: String,
    pub software: String,
    #[serde(rename = "fuenteXY")]
    pub fuente_xy: String,
    #[serde(rename = "fuenteZ")]
    pub fuente_z: String,
    #[serde(rename = "pxOriginal")]
    pub px_original: [f64; 3],
    pub confianza: String,
    pub correcciones: Vec<String>,
    #[serde(rename = "tiltGrados", skip_serializing_if = "Option::is_none")]
    pub tilt_grados: Option<f64>,
    #[serde(rename = "magnificacion", skip_serializing_if = "Option::is_none")]
    pub magnificacion: Option<f64>,
    #[serde(rename = "spOriginal")]
    pub sp_original: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StudyMeta {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub sp: f64,
    pub st: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub remuestreo: Option<RemuestreoMeta>,
    #[serde(rename = "sinEscala", skip_serializing_if = "Option::is_none")]
    pub sin_escala: Option<bool>,
    pub nombre: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub paciente: Option<PatientMeta>,
    #[serde(rename = "otrasSeries")]
    pub otras_series: usize,
    pub saltados: usize,
    pub avisos: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calibracion: Option<CalibracionMeta>,
}

#[derive(Debug, Clone)]
pub struct LoadedStudy {
    pub meta: StudyMeta,
    pub vol: Vec<u8>,
}

fn skip_non_dicom_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if lower.starts_with('.') {
        return true;
    }
    const SKIP_EXTS: &[&str] = &[
        ".exe", ".dll", ".msi", ".dmg", ".pkg", ".app", ".so", ".dylib", ".jnilib", ".sys",
        ".ocx", ".cab", ".bat", ".cmd", ".sh", ".ps1", ".vbs", ".js", ".ts", ".css", ".html",
        ".htm", ".xml", ".json", ".yaml", ".yml", ".ini", ".cfg", ".conf", ".log", ".txt", ".md",
        ".rtf", ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".png", ".jpg",
        ".jpeg", ".gif", ".bmp", ".ico", ".svg", ".webp", ".tif", ".tiff", ".mp4", ".mov",
        ".avi", ".mkv", ".wmv", ".mp3", ".wav", ".ttf", ".otf", ".woff", ".woff2", ".zip",
        ".rar", ".7z", ".tar", ".gz", ".o3d", ".oim", ".vdc", ".stl", ".ply", ".obj", ".db",
        ".sqlite", ".lnk", ".url", ".inf", ".chm", ".hlp", ".cur", ".ani", ".lic", ".key",
        ".pem", ".crt", ".jar", ".class", ".py", ".pyc", ".pak", ".properties", ".plist", ".x32",
        ".rsrc", ".dcr", ".bfc", ".pf", ".template", ".policy", ".security", ".framework",
        ".xtra", ".manifest", ".cat", ".mui", ".src", ".nii", ".nrrd", ".nhdr", ".mhd", ".mha",
        ".raw", ".zraw",
    ];
    SKIP_EXTS.iter().any(|ext| lower.ends_with(ext))
}

fn is_likely_dicom(path: &Path) -> bool {
    let Ok(mut f) = fs::File::open(path) else {
        return false;
    };
    let Ok(md) = f.metadata() else { return false };
    if md.len() < 132 {
        return false;
    }
    use std::io::Read;
    let mut buf = [0u8; 132];
    if f.read_exact(&mut buf).is_err() {
        return false;
    }
    if &buf[128..132] == b"DICM" {
        return true;
    }
    // DICOM antiguo sin preámbulo de 128 bytes: suele empezar con grupo 0x0002 o 0x0008 (little-endian)
    let g = u16::from_le_bytes([buf[0], buf[1]]);
    matches!(g, 0x0002 | 0x0008)
}

fn walk_files(dir: &Path, out: &mut Vec<PathBuf>) {
    if dir.is_file() {
        out.push(dir.to_path_buf());
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else { return };
    for entry in rd.flatten() {
        let p = entry.path();
        let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if name.starts_with('.') || name == "__MACOSX" {
            continue;
        }
        if p.is_dir() {
            let lower = name.to_ascii_lowercase();
            if lower.ends_with(".app")
                || lower.ends_with(".framework")
                || lower.ends_with(".xtra")
                || lower.ends_with(".bundle")
            {
                continue;
            }
            walk_files(&p, out);
        } else if !skip_non_dicom_name(name) {
            out.push(p);
        }
    }
}

fn tag_str_in(obj: &InMemDicomObject, tag: Tag) -> String {
    obj.element(tag)
        .ok()
        .and_then(|e| e.to_str().ok())
        .map(|s| s.trim_matches('\0').trim().to_string())
        .unwrap_or_default()
}

fn tag_str(obj: &DefaultDicomObject, tag: Tag) -> String {
    tag_str_in(obj, tag)
}

fn tag_nums_in(obj: &InMemDicomObject, tag: Tag) -> Vec<f64> {
    let Ok(el) = obj.element(tag) else {
        return Vec::new();
    };
    if let Ok(v) = el.to_multi_float64() {
        if !v.is_empty() && v.iter().all(|x| x.is_finite()) {
            return v;
        }
    }
    el.to_str()
        .ok()
        .map(|s| parse_nums(s.trim_matches('\0').trim()))
        .unwrap_or_default()
}

fn seq_item(obj: &InMemDicomObject, seq_tag: Tag, idx: usize) -> Option<&InMemDicomObject> {
    obj.element(seq_tag).ok()?.items()?.get(idx)
}

fn nested_tag_str(
    fg: Option<&InMemDicomObject>,
    sub_seq: Tag,
    leaf_tag: Tag,
) -> Option<String> {
    let sub = seq_item(fg?, sub_seq, 0)?;
    let s = tag_str_in(sub, leaf_tag);
    if s.is_empty() {
        None
    } else {
        Some(s)
    }
}

fn nested_tag_nums(
    fg: Option<&InMemDicomObject>,
    sub_seq: Tag,
    leaf_tag: Tag,
) -> Vec<f64> {
    let Some(sub) = fg.and_then(|f| seq_item(f, sub_seq, 0)) else {
        return Vec::new();
    };
    tag_nums_in(sub, leaf_tag)
}

fn first_non_empty<I, S>(it: I) -> String
where
    I: IntoIterator<Item = Option<S>>,
    S: Into<String>,
{
    for item in it.into_iter().flatten() {
        let s: String = item.into();
        if !s.is_empty() {
            return s;
        }
    }
    String::new()
}

fn tag_u16(obj: &DefaultDicomObject, tag: Tag) -> Option<u16> {
    obj.element(tag).ok().and_then(|e| e.to_int::<u16>().ok())
}

fn tag_i32(obj: &DefaultDicomObject, tag: Tag) -> Option<i32> {
    obj.element(tag).ok().and_then(|e| e.to_int::<i32>().ok())
}

/// Parsea listas numéricas DICOM (`\`), tolerando coma decimal regional (`0,20\0,20`) usada por algunos equipos Windows.
fn parse_nums(s: &str) -> Vec<f64> {
    s.split('\\')
        .filter_map(|p| {
            let t = p.trim();
            if t.is_empty() {
                return None;
            }
            if let Ok(v) = t.parse::<f64>() {
                return Some(v);
            }
            if t.contains(',') && !t.contains('.') {
                return t.replace(',', ".").parse::<f64>().ok();
            }
            None
        })
        .collect()
}

fn valido(v: f64) -> bool {
    v.is_finite() && v > 0.0
}

fn escala_nums(n: &[f64]) -> Option<(f64, f64)> {
    if !n.is_empty() && valido(n[0]) {
        let c = if n.len() > 1 && valido(n[1]) {
            n[1]
        } else {
            n[0]
        };
        // Descarta valores absurdos (< 0.005 mm o > 20 mm en CBCT/CT)
        if (0.005..=20.0).contains(&n[0]) && (0.005..=20.0).contains(&c) {
            return Some((n[0], c));
        }
    }
    None
}

fn extract_magnification(
    ds: &DefaultDicomObject,
    shared_fg: Option<&InMemDicomObject>,
    pf_fg: Option<&InMemDicomObject>,
) -> Option<f64> {
    let direct = [
        nested_tag_nums(pf_fg, TAG_PIXEL_MEASURES_SEQ, TAG_EST_MAG_FACTOR),
        tag_nums_in(ds, TAG_EST_MAG_FACTOR),
        nested_tag_nums(shared_fg, TAG_PIXEL_MEASURES_SEQ, TAG_EST_MAG_FACTOR),
    ]
    .into_iter()
    .find_map(|v| v.first().copied().filter(|&m| m.is_finite() && (1.01..=3.5).contains(&m)));
    if direct.is_some() {
        return direct;
    }
    let sid = tag_nums_in(ds, TAG_DIST_SRC_DET)
        .first()
        .copied()
        .filter(|&v| valido(v));
    let sod = tag_nums_in(ds, TAG_DIST_SRC_PAT)
        .first()
        .copied()
        .filter(|&v| valido(v));
    if let (Some(d_det), Some(d_pat)) = (sid, sod) {
        let mag = d_det / d_pat;
        if mag.is_finite() && (1.01..=3.5).contains(&mag) {
            return Some(mag);
        }
    }
    None
}

struct XySpacingResult {
    pf: f64,
    pc: f64,
    aprox: bool,
    fuente: &'static str,
    magnificacion: Option<f64>,
}

fn extract_xy_spacing(
    ds: &DefaultDicomObject,
    shared_fg: Option<&InMemDicomObject>,
    pf_fg: Option<&InMemDicomObject>,
    rows: usize,
    cols: usize,
) -> Option<XySpacingResult> {
    let aspect = tag_nums_in(ds, TAG_PIXEL_ASPECT_RATIO);
    let apply_aspect = |pf: f64, pc: f64| -> (f64, f64) {
        if (pf - pc).abs() < 1e-9 && aspect.len() >= 2 && valido(aspect[0]) && valido(aspect[1]) {
            let ratio = aspect[0] / aspect[1];
            if (0.25..=4.0).contains(&ratio) && (ratio - 1.0).abs() > 1e-3 {
                return (pc * ratio, pc);
            }
        }
        (pf, pc)
    };

    if let Some((pf, pc)) = escala_nums(&nested_tag_nums(pf_fg, TAG_PIXEL_MEASURES_SEQ, tags::PIXEL_SPACING)) {
        let (pf, pc) = apply_aspect(pf, pc);
        return Some(XySpacingResult { pf, pc, aprox: false, fuente: "PixelMeasuresSequence (por corte)", magnificacion: None });
    }
    if let Some((pf, pc)) = escala_nums(&tag_nums_in(ds, tags::PIXEL_SPACING)) {
        let (pf, pc) = apply_aspect(pf, pc);
        return Some(XySpacingResult { pf, pc, aprox: false, fuente: "PixelSpacing", magnificacion: None });
    }
    if let Some((pf, pc)) = escala_nums(&nested_tag_nums(shared_fg, TAG_PIXEL_MEASURES_SEQ, tags::PIXEL_SPACING)) {
        let (pf, pc) = apply_aspect(pf, pc);
        return Some(XySpacingResult { pf, pc, aprox: false, fuente: "PixelMeasuresSequence", magnificacion: None });
    }
    if let Some((pf, pc)) = escala_nums(&tag_nums_in(ds, TAG_NOMINAL_SCANNED_PS)) {
        let (pf, pc) = apply_aspect(pf, pc);
        return Some(XySpacingResult { pf, pc, aprox: false, fuente: "NominalScannedPixelSpacing", magnificacion: None });
    }

    let mag = extract_magnification(ds, shared_fg, pf_fg);
    let imager_ps = [
        nested_tag_nums(pf_fg, TAG_PIXEL_MEASURES_SEQ, tags::IMAGER_PIXEL_SPACING),
        tag_nums_in(ds, tags::IMAGER_PIXEL_SPACING),
        nested_tag_nums(shared_fg, TAG_PIXEL_MEASURES_SEQ, tags::IMAGER_PIXEL_SPACING),
    ]
    .into_iter()
    .find_map(|v| escala_nums(&v));

    if let Some((pf0, pc0)) = imager_ps {
        let (pf, pc) = apply_aspect(pf0, pc0);
        if let Some(m) = mag {
            return Some(XySpacingResult {
                pf: pf / m,
                pc: pc / m,
                aprox: false,
                fuente: "ImagerPixelSpacing + magnificación (SID/SOD)",
                magnificacion: Some(m),
            });
        }
        return Some(XySpacingResult {
            pf,
            pc,
            aprox: true,
            fuente: "ImagerPixelSpacing (plano detector)",
            magnificacion: None,
        });
    }

    if let Some((pf0, pc0)) = escala_nums(&tag_nums_in(ds, TAG_DETECTOR_ELEM_SPACING)) {
        let (pf, pc) = apply_aspect(pf0, pc0);
        if let Some(m) = mag {
            return Some(XySpacingResult {
                pf: pf / m,
                pc: pc / m,
                aprox: false,
                fuente: "DetectorElementSpacing + magnificación",
                magnificacion: Some(m),
            });
        }
        return Some(XySpacingResult {
            pf,
            pc,
            aprox: true,
            fuente: "DetectorElementSpacing (aprox.)",
            magnificacion: None,
        });
    }

    // Respaldo CT/CBCT: ReconstructionDiameter (mm) / Columns
    if cols > 0 {
        if let Some(&diam) = tag_nums_in(ds, TAG_RECON_DIAMETER).first() {
            let p = diam / (cols as f64);
            if (0.02..=5.0).contains(&p) {
                return Some(XySpacingResult {
                    pf: p,
                    pc: p,
                    aprox: false,
                    fuente: "ReconstructionDiameter",
                    magnificacion: None,
                });
            }
        }
    }
    if rows > 0 && cols > 0 {
        let fov = tag_nums_in(ds, TAG_FOV_DIMENSIONS);
        if !fov.is_empty() && valido(fov[0]) {
            let fw = fov[0];
            let fh = if fov.len() > 1 && valido(fov[1]) { fov[1] } else { fw };
            let pc = fw / (cols as f64);
            let pf = fh / (rows as f64);
            if (0.02..=5.0).contains(&pc) && (0.02..=5.0).contains(&pf) {
                return Some(XySpacingResult {
                    pf,
                    pc,
                    aprox: true,
                    fuente: "FieldOfViewDimensions",
                    magnificacion: None,
                });
            }
        }
    }
    None
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn compute_normal(o: &[f64]) -> Option<[f64; 3]> {
    if o.len() != 6 || !o.iter().all(|v| v.is_finite()) {
        return None;
    }
    let n = [
        o[1] * o[5] - o[2] * o[4],
        o[2] * o[3] - o[0] * o[5],
        o[0] * o[4] - o[1] * o[3],
    ];
    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if l > 0.5 {
        Some([n[0] / l, n[1] / l, n[2] / l])
    } else {
        None
    }
}

/// Normaliza el vector de apilado para que crezca en sentido LPS positivo en su eje dominante.
fn canonical_sort_normal(nor: [f64; 3]) -> [f64; 3] {
    let ax = nor[0].abs();
    let ay = nor[1].abs();
    let az = nor[2].abs();
    let neg = if az >= ax && az >= ay {
        nor[2] < 0.0
    } else if ay >= ax {
        nor[1] < 0.0
    } else {
        nor[0] < 0.0
    };
    if neg {
        [-nor[0], -nor[1], -nor[2]]
    } else {
        nor
    }
}

fn transpose_slice(slice: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let mut out = vec![0u8; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = slice[r * cols + c];
        }
    }
    out
}

fn apply_inplane_flips(slice: &mut [u8], rows: usize, cols: usize, flip_x: bool, flip_y: bool) {
    if (!flip_x && !flip_y) || rows == 0 || cols == 0 || slice.len() < rows * cols {
        return;
    }
    if flip_x {
        for r in 0..rows {
            let row = &mut slice[r * cols..(r + 1) * cols];
            row.reverse();
        }
    }
    if flip_y {
        for r in 0..(rows / 2) {
            let top = r * cols;
            let bot = (rows - 1 - r) * cols;
            for c in 0..cols {
                slice.swap(top + c, bot + c);
            }
        }
    }
}

/// Reorienta un volumen cúbico 3D (Coronal o Sagital) hacia el espacio canónico Axial LPS (X: R→L, Y: A→P, Z: I→S).
fn reorient_to_axial_lps(
    vol: &[u8],
    nx: usize,
    ny: usize,
    nz: usize,
    row_dir: [f64; 3],
    col_dir: [f64; 3],
    slice_dir: [f64; 3],
) -> Option<(Vec<u8>, usize, usize, usize, &'static str)> {
    let dirs = [row_dir, col_dir, slice_dir];
    let dims = [nx, ny, nz];
    // Elegir para cada eje LPS (0=X, 1=Y, 2=Z) el eje de origen más alineado sin repetir
    let mut used = [false; 3];
    let mut src_axis = [0usize; 3];
    let mut flip = [false; 3];
    // Empezar por el eje más fuerte (orden greedy garantiza permutación válida en bases ortonormales)
    let mut order = [0usize, 1, 2];
    order.sort_by(|&a, &b| {
        let ma = dirs.iter().map(|d| d[a].abs()).fold(0.0f64, f64::max);
        let mb = dirs.iter().map(|d| d[b].abs()).fold(0.0f64, f64::max);
        mb.total_cmp(&ma)
    });
    for lps_ax in order {
        let mut best_u = None;
        let mut best_abs = 0.0;
        for u in 0..3 {
            if used[u] {
                continue;
            }
            let a = dirs[u][lps_ax].abs();
            if a > best_abs {
                best_abs = a;
                best_u = Some(u);
            }
        }
        let u = best_u?;
        if best_abs < 0.5 {
            return None;
        }
        used[u] = true;
        src_axis[lps_ax] = u;
        flip[lps_ax] = dirs[u][lps_ax] < 0.0;
    }

    // Si ya es Axial (slice_dir -> Z), no hace falta permutación 3D
    if src_axis == [0, 1, 2] && !flip[0] && !flip[1] && !flip[2] {
        return None;
    }
    let etiqueta = if slice_dir[1].abs() >= 0.5 {
        "Reorientado de Coronal a Axial LPS"
    } else if slice_dir[0].abs() >= 0.5 {
        "Reorientado de Sagital a Axial LPS"
    } else {
        "Orientación normalizada a Axial LPS"
    };

    let onx = dims[src_axis[0]];
    let ony = dims[src_axis[1]];
    let onz = dims[src_axis[2]];
    let mut out = vec![0u8; onx * ony * onz];
    let area_in = nx * ny;
    let area_out = onx * ony;

    out.par_chunks_mut(area_out)
        .enumerate()
        .for_each(|(oz, slice_out)| {
            let z_coord = if flip[2] { onz - 1 - oz } else { oz };
            for oy in 0..ony {
                let y_coord = if flip[1] { ony - 1 - oy } else { oy };
                let row_off = oy * onx;
                for ox in 0..onx {
                    let x_coord = if flip[0] { onx - 1 - ox } else { ox };
                    let mut src = [0usize; 3];
                    src[src_axis[0]] = x_coord;
                    src[src_axis[1]] = y_coord;
                    src[src_axis[2]] = z_coord;
                    slice_out[row_off + ox] = vol[src[2] * area_in + src[1] * nx + src[0]];
                }
            }
        });

    Some((out, onx, ony, onz, etiqueta))
}

fn extract_rescale(
    ds: &DefaultDicomObject,
    shared_fg: Option<&InMemDicomObject>,
    pf_fg: Option<&InMemDicomObject>,
) -> (f64, f64, bool) {
    let slope_s = first_non_empty([
        nested_tag_str(pf_fg, TAG_PIXEL_VAL_TRANS_SEQ, tags::RESCALE_SLOPE),
        Some(tag_str(ds, tags::RESCALE_SLOPE)),
        nested_tag_str(shared_fg, TAG_PIXEL_VAL_TRANS_SEQ, tags::RESCALE_SLOPE),
    ]);
    let inter_s = first_non_empty([
        nested_tag_str(pf_fg, TAG_PIXEL_VAL_TRANS_SEQ, tags::RESCALE_INTERCEPT),
        Some(tag_str(ds, tags::RESCALE_INTERCEPT)),
        nested_tag_str(shared_fg, TAG_PIXEL_VAL_TRANS_SEQ, tags::RESCALE_INTERCEPT),
    ]);
    let mut slope = if slope_s.is_empty() {
        1.0
    } else {
        slope_s.replace(',', ".").parse::<f64>().unwrap_or(0.0)
    };
    let mut pend_inv = false;
    if !slope.is_finite() || slope == 0.0 {
        slope = 1.0;
        pend_inv = true;
    }
    let inter = inter_s
        .replace(',', ".")
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .unwrap_or(0.0);
    (slope, inter, pend_inv)
}

fn dr(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.max(1e-12)
}

struct SliceEntry {
    path: PathBuf,
    z: f64,
    ipp: Option<[f64; 3]>,
    slice_loc: Option<f64>,
    gfov_off: Option<f64>,
    inst: i64,
    frame: u32,
}

struct SeriesGroup {
    rows: usize,
    cols: usize,
    pf: f64,
    pc: f64,
    sin_escala: bool,
    aprox: bool,
    fuente_xy: &'static str,
    magnificacion: Option<f64>,
    esc_var: bool,
    iop: String,
    row_dir: Option<[f64; 3]>,
    col_dir: Option<[f64; 3]>,
    nor: Option<[f64; 3]>,
    transpose_inplane: bool,
    flip_x: bool,
    flip_y: bool,
    sbs_neg: bool,
    esp_sbs: Option<f64>,
    esp_st: Option<f64>,
    modality: String,
    is_localizer: bool,
    sop_class: String,
    fabricante: String,
    modelo: String,
    software: String,
    sl: Vec<SliceEntry>,
    vistos_sop: HashSet<String>,
}

fn build_quant_lut(
    slope: f64,
    inter: f64,
    mono1: bool,
    bits_stored: u16,
    signed: bool,
    pad: Option<i32>,
) -> Vec<u8> {
    let mut lut = vec![0u8; 65536];
    let bs = if bits_stored > 0 && bits_stored <= 16 {
        bits_stored
    } else {
        16
    };
    let mask = ((1i32 << bs) - 1) as i32;
    let scale = slope * (255.0 / 3500.0);
    let offset = (inter + 500.0) * (255.0 / 3500.0);
    for idx in 0..65536usize {
        let raw = if signed {
            (idx as u16 as i16) as i32
        } else {
            idx as i32
        };
        if let Some(p) = pad {
            if raw == p {
                lut[idx] = 0;
                continue;
            }
        }
        let v = if mono1 {
            if signed { -1 - raw } else { mask - raw }
        } else {
            raw
        };
        let q = v as f64 * scale + offset;
        lut[idx] = q.clamp(0.0, 255.0) as u8;
    }
    lut
}

fn quantize_u16_slice(vals: &[u16], n: usize, lut: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; n];
    for (dst, &raw) in out.iter_mut().zip(vals.iter().take(n)) {
        *dst = lut[raw as usize];
    }
    out
}

fn quantize_i16_slice(vals: &[i16], n: usize, lut: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; n];
    for (dst, &raw) in out.iter_mut().zip(vals.iter().take(n)) {
        *dst = lut[raw as u16 as usize];
    }
    out
}

fn quantize_u8_slice(vals: &[u8], n: usize, mono1: bool, slope: f64, inter: f64) -> Vec<u8> {
    let mut out = vec![0u8; n];
    let es_hu = inter <= -200.0 || slope > 2.0;
    for (dst, &raw) in out.iter_mut().zip(vals.iter().take(n)) {
        let v = if mono1 { 255 - raw } else { raw };
        *dst = if es_hu {
            let hu = (v as f64) * slope + inter;
            ((hu + 500.0) * (255.0 / 3500.0)).clamp(0.0, 255.0) as u8
        } else {
            v
        };
    }
    out
}

/// Remuestrea un volumen 3D contiguo `(nx, ny, nz)` con espaciado `(dx, dy, dz)` a vóxel cúbico `sp`.
pub fn remuestrear_volumen_anisotropo(
    vol: &[u8],
    nx_in: usize,
    ny_in: usize,
    nz_in: usize,
    dx: f64,
    dy: f64,
    dz: f64,
    sp: f64,
) -> Result<(Vec<u8>, usize, usize, usize), String> {
    let area = nx_in * ny_in;
    if nz_in < 2 || nx_in < 2 || ny_in < 2 || vol.len() != area * nz_in {
        return Ok((vol.to_vec(), nx_in, ny_in, nz_in));
    }
    let nx = (((nx_in - 1) as f64 * dx / sp).round() as usize) + 1;
    let ny = (((ny_in - 1) as f64 * dy / sp).round() as usize) + 1;
    let nz = (((nz_in - 1) as f64 * dz / sp).round() as usize) + 1;
    if nx > MAX_EJE || ny > MAX_EJE || nz > MAX_EJE || nx.saturating_mul(ny).saturating_mul(nz) > MAX_VOL {
        return Err("El volumen remuestreado supera el tamaño máximo permitido (1,5 GB).".to_string());
    }
    let slices: Vec<Vec<u8>> = (0..nz_in)
        .map(|k| vol[k * area..(k + 1) * area].to_vec())
        .collect();
    let zs: Vec<f64> = (0..nz_in).map(|k| k as f64 * dz).collect();
    let (v, onx, ony, onz) = remuestrear(&slices, &zs, ny_in, nx_in, dy, dx, sp, None, None);
    Ok((v, onx, ony, onz))
}

#[allow(clippy::too_many_arguments)]
fn remuestrear(
    slices: &[Vec<u8>],
    zs: &[f64],
    rows: usize,
    cols: usize,
    pf: f64,
    pc: f64,
    sp: f64,
    ox_mm: Option<&[f64]>,
    oy_mm: Option<&[f64]>,
) -> (Vec<u8>, usize, usize, usize) {
    let (min_ox, max_ox) = ox_mm
        .map(|v| {
            let mn = v.iter().copied().fold(f64::INFINITY, f64::min);
            let mx = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            (mn, mx)
        })
        .unwrap_or((0.0, 0.0));
    let (min_oy, max_oy) = oy_mm
        .map(|v| {
            let mn = v.iter().copied().fold(f64::INFINITY, f64::min);
            let mx = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            (mn, mx)
        })
        .unwrap_or((0.0, 0.0));

    let span_x = ((cols - 1) as f64 * pc) + (max_ox - min_ox);
    let span_y = ((rows - 1) as f64 * pf) + (max_oy - min_oy);
    let nx = ((span_x / sp).round() as usize) + 1;
    let ny = ((span_y / sp).round() as usize) + 1;
    let nz = (((zs[zs.len() - 1] - zs[0]) / sp).round() as usize) + 1;

    let has_deskew = ox_mm.is_some() || oy_mm.is_some();

    if !has_deskew {
        let build_axis = |m: usize, paso: f64, lim: usize| -> (Vec<usize>, Vec<f32>) {
            let mut i0 = Vec::with_capacity(m);
            let mut f = Vec::with_capacity(m);
            for i in 0..m {
                let x = ((i as f64) * sp / paso).min((lim - 1) as f64);
                let a = (x.floor() as usize).min(lim.saturating_sub(2));
                i0.push(a);
                f.push((x - a as f64) as f32);
            }
            (i0, f)
        };

        let (xi0, xf) = build_axis(nx, pc, cols);
        let (yi0, yf) = build_axis(ny, pf, rows);
        let mut vol = vec![0u8; nx * ny * nz];
        let slice_area = nx * ny;

        vol.par_chunks_mut(slice_area)
            .enumerate()
            .for_each(|(k, out_slice)| {
                let z = (zs[0] + k as f64 * sp).min(zs[zs.len() - 1]);
                let mut a = 0usize;
                while a < zs.len() - 2 && zs[a + 1] <= z {
                    a += 1;
                }
                let denom = (zs[a + 1] - zs[a]).max(1e-12);
                let t = ((z - zs[a]) / denom).clamp(0.0, 1.0) as f32;
                let sa = &slices[a];
                let sb = &slices[a + 1];
                let mut cap = vec![0f32; rows * cols];
                for i in 0..cap.len() {
                    cap[i] = sa[i] as f32 + (sb[i] as f32 - sa[i] as f32) * t;
                }
                for j in 0..ny {
                    let y0 = yi0[j];
                    let fy = yf[j];
                    let r0 = y0 * cols;
                    let r1 = (y0 + 1).min(rows - 1) * cols;
                    let o = j * nx;
                    for i in 0..nx {
                        let x0 = xi0[i];
                        let x1 = (x0 + 1).min(cols - 1);
                        let fx = xf[i];
                        let v0 = cap[r0 + x0] + (cap[r0 + x1] - cap[r0 + x0]) * fx;
                        let v1 = cap[r1 + x0] + (cap[r1 + x1] - cap[r1 + x0]) * fx;
                        out_slice[o + i] = (v0 + (v1 - v0) * fy).round().clamp(0.0, 255.0) as u8;
                    }
                }
            });

        return (vol, nx, ny, nz);
    }

    // Remuestreo trilineal con corrección geométrica de pórtico inclinado (gantry tilt deskew)
    let mut vol = vec![0u8; nx * ny * nz];
    let slice_area = nx * ny;
    let sample_bilin = |sl: &[u8], x_px: f64, y_px: f64| -> f32 {
        if x_px < 0.0 || y_px < 0.0 || x_px > (cols - 1) as f64 || y_px > (rows - 1) as f64 {
            return 0.0;
        }
        let x0 = (x_px.floor() as usize).min(cols.saturating_sub(2));
        let y0 = (y_px.floor() as usize).min(rows.saturating_sub(2));
        let x1 = (x0 + 1).min(cols - 1);
        let y1 = (y0 + 1).min(rows - 1);
        let fx = (x_px - x0 as f64) as f32;
        let fy = (y_px - y0 as f64) as f32;
        let r0 = y0 * cols;
        let r1 = y1 * cols;
        let v0 = sl[r0 + x0] as f32 + (sl[r0 + x1] as f32 - sl[r0 + x0] as f32) * fx;
        let v1 = sl[r1 + x0] as f32 + (sl[r1 + x1] as f32 - sl[r1 + x0] as f32) * fx;
        v0 + (v1 - v0) * fy
    };

    vol.par_chunks_mut(slice_area)
        .enumerate()
        .for_each(|(k, out_slice)| {
            let z = (zs[0] + k as f64 * sp).min(zs[zs.len() - 1]);
            let mut a = 0usize;
            while a < zs.len() - 2 && zs[a + 1] <= z {
                a += 1;
            }
            let b = a + 1;
            let denom = (zs[b] - zs[a]).max(1e-12);
            let t = ((z - zs[a]) / denom).clamp(0.0, 1.0) as f32;
            let ox_a = ox_mm.map(|v| v[a]).unwrap_or(0.0);
            let ox_b = ox_mm.map(|v| v[b]).unwrap_or(0.0);
            let oy_a = oy_mm.map(|v| v[a]).unwrap_or(0.0);
            let oy_b = oy_mm.map(|v| v[b]).unwrap_or(0.0);
            let sa = &slices[a];
            let sb = &slices[b];
            let inv_pc = 1.0 / pc;
            let inv_pf = 1.0 / pf;
            for j in 0..ny {
                let y_phys = min_oy + j as f64 * sp;
                let y_pa = (y_phys - oy_a) * inv_pf;
                let y_pb = (y_phys - oy_b) * inv_pf;
                let o = j * nx;
                for i in 0..nx {
                    let x_phys = min_ox + i as f64 * sp;
                    let va = sample_bilin(sa, (x_phys - ox_a) * inv_pc, y_pa);
                    let vb = sample_bilin(sb, (x_phys - ox_b) * inv_pc, y_pb);
                    out_slice[o + i] = (va + (vb - va) * t).round().clamp(0.0, 255.0) as u8;
                }
            }
        });

    (vol, nx, ny, nz)
}

pub fn load_dicom_dir(dir: &Path) -> Result<LoadedStudy, String> {
    load_dicom_dir_with_progress(dir, |_, _| {})
}

pub fn load_dicom_dir_with_progress<F>(dir: &Path, on_progress: F) -> Result<LoadedStudy, String>
where
    F: Fn(u8, &str) + Sync,
{
    on_progress(4, "Buscando archivos DICOM…");
    let mut files = Vec::new();
    walk_files(dir, &mut files);
    let total_files = files.len().max(1);

    // Pasada 1: filtrar rápido por cabecera mágica y leer solo cabeceras DICOM en paralelo hasta PixelData
    on_progress(8, "Leyendo cabeceras DICOM…");
    let hdr_done = AtomicUsize::new(0);
    let hdr_last = AtomicU8::new(8);
    let headers: Vec<(PathBuf, Option<DefaultDicomObject>)> = files
        .into_par_iter()
        .filter_map(|p| {
            let done = hdr_done.fetch_add(1, Ordering::Relaxed) + 1;
            let pct = 8u8 + (((done * 16) / total_files) as u8).min(16);
            if pct > hdr_last.load(Ordering::Relaxed) && hdr_last.swap(pct, Ordering::Relaxed) < pct
            {
                on_progress(pct, "Leyendo cabeceras DICOM…");
            }
            if !is_likely_dicom(&p) {
                return None;
            }
            let obj = OpenFileOptions::new()
                .read_until(tags::PIXEL_DATA)
                .open_file(&p)
                .ok();
            Some((p, obj))
        })
        .collect();

    let mut series: HashMap<String, SeriesGroup> = HashMap::new();
    let mut saltados = 0usize;

    for (path, opt_ds) in headers {
        let Some(ds) = opt_ds else {
            saltados += 1;
            continue;
        };
        let rows = tag_u16(&ds, tags::ROWS).unwrap_or(0) as usize;
        let cols = tag_u16(&ds, tags::COLUMNS).unwrap_or(0) as usize;
        let bits_alloc = tag_u16(&ds, tags::BITS_ALLOCATED).unwrap_or(0);
        let samples = tag_u16(&ds, tags::SAMPLES_PER_PIXEL).unwrap_or(1);
        if rows == 0 || cols == 0 || !matches!(bits_alloc, 8 | 16) || samples != 1 {
            saltados += 1;
            continue;
        }

        let nf = tag_str(&ds, tags::NUMBER_OF_FRAMES)
            .parse::<u32>()
            .unwrap_or(1)
            .max(1);
        let inst_f = tag_str(&ds, tags::INSTANCE_NUMBER)
            .parse::<i64>()
            .unwrap_or(0);

        let shared_fg = seq_item(&ds, TAG_SHARED_FG, 0);
        let pf0_fg = seq_item(&ds, TAG_PER_FRAME_FG, 0);

        let top_ipp = tag_nums_in(&ds, tags::IMAGE_POSITION_PATIENT);
        let shared_ipp = nested_tag_nums(shared_fg, TAG_PLANE_POS_SEQ, tags::IMAGE_POSITION_PATIENT);
        let gfov = tag_nums_in(&ds, TAG_GRID_FRAME_OFFSET_VEC);
        let top_sloc = tag_nums_in(&ds, TAG_SLICE_LOCATION)
            .first()
            .copied()
            .filter(|v| v.is_finite());

        let base_iop = {
            let a = tag_nums_in(&ds, tags::IMAGE_ORIENTATION_PATIENT);
            if a.len() == 6 {
                a
            } else {
                let b = nested_tag_nums(shared_fg, TAG_PLANE_ORI_SEQ, tags::IMAGE_ORIENTATION_PATIENT);
                if b.len() == 6 {
                    b
                } else {
                    nested_tag_nums(pf0_fg, TAG_PLANE_ORI_SEQ, tags::IMAGE_ORIENTATION_PATIENT)
                }
            }
        };

        let base_sbs = [
            tag_nums_in(&ds, tags::SPACING_BETWEEN_SLICES),
            nested_tag_nums(shared_fg, TAG_PIXEL_MEASURES_SEQ, tags::SPACING_BETWEEN_SLICES),
            nested_tag_nums(pf0_fg, TAG_PIXEL_MEASURES_SEQ, tags::SPACING_BETWEEN_SLICES),
        ]
        .into_iter()
        .find_map(|v| v.first().copied().filter(|&x| x.is_finite() && x != 0.0));

        let base_st = [
            tag_nums_in(&ds, tags::SLICE_THICKNESS),
            nested_tag_nums(shared_fg, TAG_PIXEL_MEASURES_SEQ, tags::SLICE_THICKNESS),
            nested_tag_nums(pf0_fg, TAG_PIXEL_MEASURES_SEQ, tags::SLICE_THICKNESS),
        ]
        .into_iter()
        .find_map(|v| v.first().copied().filter(|&x| valido(x)));

        let series_uid = tag_str(&ds, tags::SERIES_INSTANCE_UID);
        let sop = tag_str(&ds, tags::SOP_INSTANCE_UID);
        let modality = tag_str(&ds, tags::MODALITY).to_ascii_uppercase();
        let img_type = tag_str(&ds, tags::IMAGE_TYPE).to_ascii_uppercase();
        let is_localizer = img_type.contains("LOCALIZER")
            || img_type.contains("SCOUT")
            || img_type.contains("PROJECTION");
        let sop_class = tag_str(&ds, tags::SOP_CLASS_UID);
        let fabricante = tag_str(&ds, tags::MANUFACTURER);
        let modelo = tag_str(&ds, tags::MANUFACTURER_MODEL_NAME);
        let software = tag_str(&ds, tags::SOFTWARE_VERSIONS);

        for fr in 0..nf {
            let inst = if nf > 1 {
                inst_f * (nf as i64) + (fr as i64)
            } else {
                inst_f
            };
            let pf_fg = if nf > 1 || shared_fg.is_some() || pf0_fg.is_some() {
                seq_item(&ds, TAG_PER_FRAME_FG, fr as usize)
            } else {
                None
            };

            let pf_iop = nested_tag_nums(pf_fg, TAG_PLANE_ORI_SEQ, tags::IMAGE_ORIENTATION_PATIENT);
            let iop_nums = if pf_iop.len() == 6 { &pf_iop } else { &base_iop };
            let raw_nor = compute_normal(iop_nums);
            let sort_nor = raw_nor.map(canonical_sort_normal);
            let row_dir = if iop_nums.len() == 6 {
                Some([iop_nums[0], iop_nums[1], iop_nums[2]])
            } else {
                None
            };
            let col_dir = if iop_nums.len() == 6 {
                Some([iop_nums[3], iop_nums[4], iop_nums[5]])
            } else {
                None
            };

            let is_axial = raw_nor.map(|n| n[2].abs() >= 0.5).unwrap_or(true);
            // Si una serie axial viene rotada 90° en el plano (ej. [0,1,0, -1,0,0]), transponer en plano
            let transpose_inplane = is_axial
                && iop_nums.len() == 6
                && iop_nums[0].abs() < 0.5
                && iop_nums[1].abs() >= 0.5
                && iop_nums[3].abs() >= 0.5;
            let (eff_r0, eff_c1) = if transpose_inplane {
                (iop_nums[3], iop_nums[1])
            } else if iop_nums.len() == 6 {
                (iop_nums[0], iop_nums[4])
            } else {
                (1.0, 1.0)
            };
            let flip_x = is_axial && iop_nums.len() == 6 && eff_r0 < -0.5;
            let flip_y = is_axial && iop_nums.len() == 6 && eff_c1 < -0.5;

            // Posición espacial por frame
            let pf_ipp = nested_tag_nums(pf_fg, TAG_PLANE_POS_SEQ, tags::IMAGE_POSITION_PATIENT);
            let gfov_off = if nf > 1 && gfov.len() == nf as usize && gfov[fr as usize].is_finite() {
                Some(gfov[fr as usize])
            } else {
                None
            };
            let ipp_vec = if pf_ipp.len() == 3 {
                pf_ipp
            } else if nf == 1 {
                if top_ipp.len() == 3 {
                    top_ipp.clone()
                } else {
                    shared_ipp.clone()
                }
            } else if let Some(off) = gfov_off {
                let base = if top_ipp.len() == 3 {
                    &top_ipp
                } else {
                    &shared_ipp
                };
                if base.len() == 3 {
                    let n = raw_nor.unwrap_or([0.0, 0.0, 1.0]);
                    vec![base[0] + n[0] * off, base[1] + n[1] * off, base[2] + n[2] * off]
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };

            let ipp_opt = if ipp_vec.len() == 3 && ipp_vec.iter().all(|v| v.is_finite()) {
                Some([ipp_vec[0], ipp_vec[1], ipp_vec[2]])
            } else {
                None
            };
            let slice_loc = nested_tag_nums(pf_fg, TAG_PLANE_POS_SEQ, TAG_SLICE_LOCATION)
                .first()
                .copied()
                .filter(|v| v.is_finite())
                .or(if nf == 1 { top_sloc } else { None });

            let z_prelim = if let Some(ipp) = ipp_opt {
                if let Some(n) = sort_nor {
                    dot3(ipp, n)
                } else {
                    ipp[2]
                }
            } else if let Some(off) = gfov_off {
                off
            } else if let Some(sloc) = slice_loc {
                sloc
            } else {
                inst as f64
            };

            let xy = extract_xy_spacing(&ds, shared_fg, pf_fg, rows, cols);

            let iop = if iop_nums.is_empty() {
                String::new()
            } else {
                iop_nums
                    .iter()
                    .map(|v| format!("{:.2}", if v.abs() < 0.005 { 0.0 } else { *v }))
                    .collect::<Vec<_>>()
                    .join(",")
            };
            let uid = format!(
                "{}|{}x{}|{}",
                if series_uid.is_empty() { "?" } else { &series_uid },
                rows,
                cols,
                iop
            );

            let sbs_val = nested_tag_nums(pf_fg, TAG_PIXEL_MEASURES_SEQ, tags::SPACING_BETWEEN_SLICES)
                .first()
                .copied()
                .filter(|&v| v.is_finite() && v != 0.0)
                .or(base_sbs);
            let sbs_neg = sbs_val.map(|v| v < 0.0).unwrap_or(false);
            let st_val = nested_tag_nums(pf_fg, TAG_PIXEL_MEASURES_SEQ, tags::SLICE_THICKNESS)
                .first()
                .copied()
                .filter(|&v| valido(v))
                .or(base_st);

            let g = series.entry(uid).or_insert_with(|| SeriesGroup {
                rows,
                cols,
                pf: xy.as_ref().map(|x| x.pf).unwrap_or(1.0),
                pc: xy.as_ref().map(|x| x.pc).unwrap_or(1.0),
                sin_escala: xy.is_none(),
                aprox: xy.as_ref().map(|x| x.aprox).unwrap_or(false),
                fuente_xy: xy.as_ref().map(|x| x.fuente).unwrap_or("Desconocida"),
                magnificacion: xy.as_ref().and_then(|x| x.magnificacion),
                esc_var: false,
                iop,
                row_dir,
                col_dir,
                nor: sort_nor,
                transpose_inplane,
                flip_x,
                flip_y,
                sbs_neg,
                esp_sbs: sbs_val.map(|v| v.abs()).filter(|&v| valido(v)),
                esp_st: st_val,
                modality: modality.clone(),
                is_localizer,
                sop_class: sop_class.clone(),
                fabricante: fabricante.clone(),
                modelo: modelo.clone(),
                software: software.clone(),
                sl: Vec::new(),
                vistos_sop: HashSet::new(),
            });

            if let Some(ref x) = xy {
                if !g.sin_escala && (dr(x.pf, g.pf) > TOL_ISO || dr(x.pc, g.pc) > TOL_ISO) {
                    g.esc_var = true;
                }
            }
            // Deduplicación segura por SOPInstanceUID#frame (nunca descarta cortes válidos con IPP=0\0\0 repetido)
            if !sop.is_empty() {
                let clave = if nf > 1 {
                    format!("{sop}#{fr}")
                } else {
                    sop.clone()
                };
                if g.vistos_sop.contains(&clave) {
                    saltados += 1;
                    continue;
                }
                g.vistos_sop.insert(clave);
            }
            g.sl.push(SliceEntry {
                path: path.clone(),
                z: z_prelim,
                ipp: ipp_opt,
                slice_loc,
                gfov_off,
                inst,
                frame: fr,
            });
        }
    }

    let mut grupos: Vec<SeriesGroup> = series.into_values().collect();
    // Selección inteligente de serie: prioriza series 3D reales (>=20 cortes), no-localizer, modalidad CT/CBCT, con escala válida y mayor cantidad de cortes
    grupos.sort_by(|a, b| {
        let key = |g: &SeriesGroup| {
            let ok20 = g.sl.len() >= 20;
            let not_loc = !g.is_localizer;
            let is_ct = matches!(g.modality.as_str(), "CT" | "CBCT" | "DX" | "");
            let has_scale = !g.sin_escala;
            (ok20, not_loc, is_ct, has_scale, g.sl.len())
        };
        key(b).cmp(&key(a))
    });
    let otras_series = grupos
        .iter()
        .skip(1)
        .filter(|x| x.sl.len() >= 20)
        .count();

    let mut s = grupos
        .into_iter()
        .next()
        .ok_or_else(|| "No encontré una serie DICOM 3D (CBCT) en esa carpeta.".to_string())?;
    if s.sl.len() < 20 {
        return Err("No encontré una serie DICOM 3D (CBCT) en esa carpeta.".to_string());
    }

    // Si los cortes axiales vienen transpuestos en plano (90°), intercambiamos filas/cols y pf/pc para las operaciones posteriores
    let (eff_rows, eff_cols, eff_pf, eff_pc) = if s.transpose_inplane {
        (s.cols, s.rows, s.pc, s.pf)
    } else {
        (s.rows, s.cols, s.pf, s.pc)
    };

    let mut avisos: Vec<String> = Vec::new();
    let mut correcciones: Vec<String> = Vec::new();
    if let Some(m) = s.magnificacion {
        correcciones.push(format!("Magnificación radiográfica {m:.2}× compensada"));
    }
    if s.transpose_inplane {
        correcciones.push("Corte rotado 90° en plano corregido a LPS".to_string());
    }

    let sp = eff_pf.min(eff_pc);

    // Determinar estrategia de posición Z en orden estricto de precisión:
    // 1) ImagePositionPatient real (verificando que no esté repetido/degenerado como 0\0\0 en todos los cortes)
    // 2) GridFrameOffsetVector (multiframe)
    // 3) SliceLocation (0020,1041)
    // 4) SpacingBetweenSlices / SliceThickness / isótropo
    let all_have_ipp = s.sl.iter().all(|q| q.ipp.is_some());
    let ipp_span = if all_have_ipp {
        let zs_ipp: Vec<f64> = s
            .sl
            .iter()
            .map(|q| {
                let ipp = q.ipp.unwrap();
                s.nor.map(|n| dot3(ipp, n)).unwrap_or(ipp[2])
            })
            .collect();
        let mn = zs_ipp.iter().copied().fold(f64::INFINITY, f64::min);
        let mx = zs_ipp.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        mx - mn
    } else {
        0.0
    };
    let use_ipp = all_have_ipp && ipp_span > 0.05 * sp;

    let all_have_gfov = s.sl.iter().all(|q| q.gfov_off.is_some());
    let gfov_span = if all_have_gfov {
        let mn = s.sl.iter().map(|q| q.gfov_off.unwrap()).fold(f64::INFINITY, f64::min);
        let mx = s.sl.iter().map(|q| q.gfov_off.unwrap()).fold(f64::NEG_INFINITY, f64::max);
        mx - mn
    } else {
        0.0
    };
    let use_gfov = !use_ipp && all_have_gfov && gfov_span > 0.05 * sp;

    let all_have_sloc = s.sl.iter().all(|q| q.slice_loc.is_some());
    let sloc_span = if all_have_sloc {
        let mn = s.sl.iter().map(|q| q.slice_loc.unwrap()).fold(f64::INFINITY, f64::min);
        let mx = s.sl.iter().map(|q| q.slice_loc.unwrap()).fold(f64::NEG_INFINITY, f64::max);
        mx - mn
    } else {
        0.0
    };
    let use_sloc = !use_ipp && !use_gfov && all_have_sloc && sloc_span > 0.05 * sp;

    let con_pos = use_ipp || use_gfov || use_sloc;
    let fuente_z: &'static str;
    let mut dif: Vec<f64> = Vec::new();

    if use_ipp {
        fuente_z = "ImagePositionPatient";
        for q in &mut s.sl {
            let ipp = q.ipp.unwrap();
            q.z = s.nor.map(|n| dot3(ipp, n)).unwrap_or(ipp[2]);
        }
        s.sl.sort_by(|a, b| a.z.total_cmp(&b.z));
        let mut uniq: Vec<SliceEntry> = Vec::with_capacity(s.sl.len());
        for q in s.sl {
            if let Some(last) = uniq.last() {
                if q.z - last.z < 0.01 * sp {
                    saltados += 1;
                    continue;
                }
            }
            uniq.push(q);
        }
        s.sl = uniq;
    } else if use_gfov {
        fuente_z = "GridFrameOffsetVector";
        for q in &mut s.sl {
            q.z = q.gfov_off.unwrap();
        }
        s.sl.sort_by(|a, b| a.z.total_cmp(&b.z));
    } else if use_sloc {
        fuente_z = "SliceLocation";
        for q in &mut s.sl {
            q.z = q.slice_loc.unwrap();
        }
        s.sl.sort_by(|a, b| a.z.total_cmp(&b.z));
        let mut uniq: Vec<SliceEntry> = Vec::with_capacity(s.sl.len());
        for q in s.sl {
            if let Some(last) = uniq.last() {
                if q.z - last.z < 0.01 * sp {
                    saltados += 1;
                    continue;
                }
            }
            uniq.push(q);
        }
        s.sl = uniq;
    } else {
        s.sl.sort_by_key(|a| a.inst);
        if s.sbs_neg {
            s.sl.reverse();
        }
        fuente_z = if s.esp_sbs.is_some() {
            "SpacingBetweenSlices"
        } else if s.esp_st.is_some() {
            "SliceThickness"
        } else {
            "Asumido isótropo (píxel XY)"
        };
    }

    if s.sl.len() < 20 {
        return Err("No encontré una serie DICOM 3D (CBCT) en esa carpeta.".to_string());
    }

    if con_pos {
        for i in 1..s.sl.len() {
            dif.push(s.sl[i].z - s.sl[i - 1].z);
        }
    }

    let med = if !dif.is_empty() {
        let mut sorted = dif.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        sorted[(sorted.len() - 1) >> 1]
    } else {
        s.esp_sbs.or(s.esp_st).unwrap_or(eff_pf)
    };
    let st = if con_pos {
        med
    } else {
        s.esp_sbs.or(s.esp_st).unwrap_or(eff_pf)
    };
    if !con_pos && s.esp_sbs.is_none() {
        avisos.push(format!(
            "Los cortes no traen posición 3D exacta: se ordenaron por número y se usó una separación de {:.3} mm ({}).",
            st, fuente_z
        ));
    }

    let zs: Vec<f64> = if con_pos {
        s.sl.iter().map(|q| q.z).collect()
    } else {
        (0..s.sl.len()).map(|i| i as f64 * st).collect()
    };

    let mut faltan = 0usize;
    if con_pos {
        for &d in &dif {
            if d > TOL_HUECO * med {
                faltan += ((d / med).round() as usize).saturating_sub(1);
            }
        }
    }

    // Cálculo de pórtico inclinado (Gantry Tilt) y desplazamientos por corte para deskew automático
    let mut tilt_grados: Option<f64> = None;
    let mut deskew_ox: Option<Vec<f64>> = None;
    let mut deskew_oy: Option<Vec<f64>> = None;
    if use_ipp {
        if let (Some(r0), Some(c0), Some(nor)) = (s.row_dir, s.col_dir, s.nor) {
            // Direcciones efectivas tras transposición/volteo en plano
            let (r_t, c_t) = if s.transpose_inplane { (c0, r0) } else { (r0, c0) };
            let eff_r = if s.flip_x { [-r_t[0], -r_t[1], -r_t[2]] } else { r_t };
            let eff_c = if s.flip_y { [-c_t[0], -c_t[1], -c_t[2]] } else { c_t };
            let a = s.sl[0].ipp.unwrap();
            let b = s.sl[s.sl.len() - 1].ipp.unwrap();
            let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let dz_tot = dot3(d, nor).abs();
            let dx_tot = dot3(d, eff_r);
            let dy_tot = dot3(d, eff_c);
            let lat = dx_tot.hypot(dy_tot);
            if dz_tot > 1e-6 {
                let deg = lat.atan2(dz_tot).to_degrees();
                if deg > TOL_TILT_DEG && deg < 60.0 {
                    tilt_grados = Some((deg * 10.0).round() / 10.0);
                    let ox: Vec<f64> = s
                        .sl
                        .iter()
                        .map(|q| {
                            let p = q.ipp.unwrap();
                            dot3([p[0] - a[0], p[1] - a[1], p[2] - a[2]], eff_r)
                        })
                        .collect();
                    let oy: Vec<f64> = s
                        .sl
                        .iter()
                        .map(|q| {
                            let p = q.ipp.unwrap();
                            dot3([p[0] - a[0], p[1] - a[1], p[2] - a[2]], eff_c)
                        })
                        .collect();
                    deskew_ox = Some(ox);
                    deskew_oy = Some(oy);
                } else if deg >= 60.0 {
                    avisos.push("Los cortes tienen una inclinación extrema (> 60°): verifique las medidas verticales.".to_string());
                }
            }
        }
    }

    let remu = !s.sin_escala
        && (dr(st, sp) > TOL_ISO
            || dr(eff_pf, eff_pc) > TOL_ISO
            || faltan > 0
            || tilt_grados.is_some()
            || dif.iter().any(|&d| dr(d, med) > TOL_ISO));
    if faltan > 0 {
        avisos.push(format!(
            "Faltan {} {} en la serie{}",
            faltan,
            if faltan > 1 { "cortes" } else { "corte" },
            if remu {
                ": se rellenaron por interpolación; revise esa zona antes de medir."
            } else {
                ": las medidas que crucen esa zona no son válidas."
            }
        ));
    }

    let est_dims = if remu {
        let extra_x = deskew_ox
            .as_ref()
            .map(|v| {
                v.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                    - v.iter().copied().fold(f64::INFINITY, f64::min)
            })
            .unwrap_or(0.0);
        let extra_y = deskew_oy
            .as_ref()
            .map(|v| {
                v.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                    - v.iter().copied().fold(f64::INFINITY, f64::min)
            })
            .unwrap_or(0.0);
        (
            ((((eff_cols - 1) as f64 * eff_pc + extra_x) / sp).round() as usize) + 1,
            ((((eff_rows - 1) as f64 * eff_pf + extra_y) / sp).round() as usize) + 1,
            (((zs[zs.len() - 1] - zs[0]) / sp).round() as usize) + 1,
        )
    } else {
        (eff_cols, eff_rows, s.sl.len())
    };
    if est_dims.0 > MAX_EJE || est_dims.1 > MAX_EJE || est_dims.2 > MAX_EJE {
        return Err("El estudio tiene dimensiones fuera de rango y no se puede abrir.".to_string());
    }
    if est_dims.0.saturating_mul(est_dims.1).saturating_mul(est_dims.2) > MAX_VOL {
        return Err("El estudio es demasiado grande para abrirlo (máximo 1,5 GB).".to_string());
    }

    // Pasada 2: decodificar todos los cortes EN PARALELO con rayon
    let first_meta = open_file(&s.sl[0].path).ok().map(|ds| {
        let g = |t: Tag| tag_str(&ds, t).replace('^', " ").trim().to_string();
        PatientMeta {
            nombre: g(tags::PATIENT_NAME),
            id: g(tags::PATIENT_ID),
            nac: g(tags::PATIENT_BIRTH_DATE),
            sexo: g(tags::PATIENT_SEX),
            fecha: g(tags::STUDY_DATE),
            institucion: g(tags::INSTITUTION_NAME),
        }
    });

    let total_slices = s.sl.len().max(1);
    on_progress(26, &format!("Decodificando {total_slices} cortes…"));
    let dec_done = AtomicUsize::new(0);
    let dec_last = AtomicU8::new(26);

    let mut by_path: HashMap<&Path, Vec<(usize, u32)>> = HashMap::new();
    for (idx, q) in s.sl.iter().enumerate() {
        by_path.entry(q.path.as_path()).or_default().push((idx, q.frame));
    }
    let groups: Vec<(&Path, Vec<(usize, u32)>)> = by_path.into_iter().collect();

    let flip_x = s.flip_x;
    let flip_y = s.flip_y;
    let transpose_inplane = s.transpose_inplane;
    let per_file_results: Result<Vec<Vec<(usize, Vec<u8>, bool)>>, String> = groups
        .into_par_iter()
        .map(|(path, items)| {
            let ds = open_file(path).map_err(|_| {
                format!(
                    "No se pudo leer el archivo {} de la serie.",
                    path.file_name().and_then(|x| x.to_str()).unwrap_or("DICOM")
                )
            })?;
            let rows = tag_u16(&ds, tags::ROWS).unwrap_or(s.rows as u16) as usize;
            let cols = tag_u16(&ds, tags::COLUMNS).unwrap_or(s.cols as u16) as usize;
            let bits_alloc = tag_u16(&ds, tags::BITS_ALLOCATED).unwrap_or(16);
            let shared_fg = seq_item(&ds, TAG_SHARED_FG, 0);
            let pf0_fg = seq_item(&ds, TAG_PER_FRAME_FG, 0);
            let (base_slope, base_inter, base_pend_inv) = extract_rescale(&ds, shared_fg, pf0_fg);
            let signed = tag_u16(&ds, tags::PIXEL_REPRESENTATION).unwrap_or(0) == 1;
            let bits_stored = tag_u16(&ds, tags::BITS_STORED).unwrap_or(bits_alloc);
            let mono1 = tag_str(&ds, tags::PHOTOMETRIC_INTERPRETATION) == "MONOCHROME1";
            let pad = tag_i32(&ds, tags::PIXEL_PADDING_VALUE);
            let base_lut = if bits_alloc == 16 {
                build_quant_lut(base_slope, base_inter, mono1, bits_stored, signed, pad)
            } else {
                Vec::new()
            };
            let has_per_frame_fg = ds.element(TAG_PER_FRAME_FG).is_ok();
            let n = rows * cols;
            let opts = ConvertOptions::new()
                .with_modality_lut(ModalityLutOption::None)
                .with_voi_lut(VoiLutOption::Identity);
            let fname = path.file_name().and_then(|x| x.to_str()).unwrap_or("DICOM");

            items
                .into_par_iter()
                .map(|(idx, frame)| {
                    let (sl, it, pend_inv) = if has_per_frame_fg {
                        let pf = seq_item(&ds, TAG_PER_FRAME_FG, frame as usize);
                        let (sl, it, pi) = extract_rescale(&ds, shared_fg, pf);
                        (sl, it, pi || base_pend_inv)
                    } else {
                        (base_slope, base_inter, base_pend_inv)
                    };
                    let decoded = ds
                        .decode_pixel_data_frame(frame)
                        .map_err(|e| format!("No se pudo decodificar {fname}: {e}"))?;
                    let mut u = if bits_alloc == 8 {
                        let vals = decoded
                            .to_vec_with_options::<u8>(&opts)
                            .map_err(|e| e.to_string())?;
                        quantize_u8_slice(&vals, n, mono1, sl, it)
                    } else {
                        let custom_lut = if (sl - base_slope).abs() > 1e-9 || (it - base_inter).abs() > 1e-6 {
                            Some(build_quant_lut(sl, it, mono1, bits_stored, signed, pad))
                        } else {
                            None
                        };
                        let lut_ref = custom_lut.as_ref().unwrap_or(&base_lut);
                        if signed {
                            let vals = decoded
                                .to_vec_with_options::<i16>(&opts)
                                .map_err(|e| e.to_string())?;
                            quantize_i16_slice(&vals, n, lut_ref)
                        } else {
                            let vals = decoded
                                .to_vec_with_options::<u16>(&opts)
                                .map_err(|e| e.to_string())?;
                            quantize_u16_slice(&vals, n, lut_ref)
                        }
                    };
                    let (mut cur_r, mut cur_c) = (rows, cols);
                    if transpose_inplane {
                        u = transpose_slice(&u, rows, cols);
                        std::mem::swap(&mut cur_r, &mut cur_c);
                    }
                    apply_inplane_flips(&mut u, cur_r, cur_c, flip_x, flip_y);
                    let done = dec_done.fetch_add(1, Ordering::Relaxed) + 1;
                    let pct = 26u8 + (((done * 52) / total_slices) as u8).min(52);
                    if pct > dec_last.load(Ordering::Relaxed)
                        && dec_last.swap(pct, Ordering::Relaxed) < pct
                    {
                        on_progress(pct, &format!("Decodificando cortes ({done}/{total_slices})…"));
                    }
                    Ok((idx, u, pend_inv))
                })
                .collect()
        })
        .collect();

    let mut ordered: Vec<Option<Vec<u8>>> = vec![None; s.sl.len()];
    let mut pend_inv = false;
    for chunk in per_file_results? {
        for (idx, u, p_inv) in chunk {
            if p_inv {
                pend_inv = true;
            }
            ordered[idx] = Some(u);
        }
    }
    let slices: Vec<Vec<u8>> = ordered
        .into_iter()
        .map(|o| o.unwrap_or_else(|| vec![0u8; eff_rows * eff_cols]))
        .collect();

    let n = slices.len();
    let (mut vol, mut nx, mut ny, mut nz, remuestreo) = if remu {
        on_progress(80, "Ajustando a vóxel cúbico…");
        let (v, nx, ny, nz) = remuestrear(
            &slices,
            &zs,
            eff_rows,
            eff_cols,
            eff_pf,
            eff_pc,
            sp,
            deskew_ox.as_deref(),
            deskew_oy.as_deref(),
        );
        if let Some(deg) = tilt_grados {
            correcciones.push(format!("Pórtico inclinado corregido ({deg:.1}°)"));
            avisos.push(format!(
                "El estudio venía con pórtico inclinado ({deg:.1}°): se enderezó automáticamente a vóxel cúbico de {sp:.3} mm para medidas precisas."
            ));
        } else {
            correcciones.push(format!(
                "Remuestreado a vóxel cúbico {sp:.3} mm (original {eff_pc:.3} × {eff_pf:.3} × {st:.3} mm)"
            ));
            avisos.push(format!(
                "Los cortes venían cada {st:.3} mm con píxel de {eff_pf:.3} × {eff_pc:.3} mm: se ajustó a vóxel cúbico de {sp:.3} mm para que las medidas sean correctas."
            ));
        }
        (
            v,
            nx,
            ny,
            nz,
            Some(RemuestreoMeta {
                st_original: st,
                nz_original: n,
            }),
        )
    } else {
        on_progress(80, "Ensamblando volumen 3D…");
        let mut v = Vec::with_capacity(n * eff_rows * eff_cols);
        for sl in slices {
            v.extend_from_slice(&sl);
        }
        (v, eff_cols, eff_rows, n, None)
    };

    // Reorientación automática si la serie DICOM venía adquirida en Coronal o Sagital
    if let (Some(r0), Some(c0), Some(nor)) = (s.row_dir, s.col_dir, s.nor) {
        if nor[2].abs() < 0.5 {
            let (r_t, c_t) = if s.transpose_inplane { (c0, r0) } else { (r0, c0) };
            let eff_r = if s.flip_x { [-r_t[0], -r_t[1], -r_t[2]] } else { r_t };
            let eff_c = if s.flip_y { [-c_t[0], -c_t[1], -c_t[2]] } else { c_t };
            if let Some((v2, nx2, ny2, nz2, etq)) = reorient_to_axial_lps(&vol, nx, ny, nz, eff_r, eff_c, nor) {
                vol = v2;
                nx = nx2;
                ny = ny2;
                nz = nz2;
                correcciones.push(etq.to_string());
            }
        }
    }

    on_progress(84, "Verificando volumen…");

    let sat: usize = vol.par_iter().filter(|&&b| b == 255).count();
    if s.aprox {
        avisos.push("La escala de píxel es aproximada (viene del detector, sin factor de magnificación): verifique o calibre con una referencia.".to_string());
    }
    if s.esc_var {
        avisos.push("Los cortes traen distinta escala de píxel; se usó la del primero: verifique las medidas.".to_string());
    }
    if pend_inv {
        avisos.push("Algunos cortes traen un factor de escala de intensidad inválido; se usó 1.".to_string());
    }
    if s.sin_escala {
        avisos.push("La imagen no trae escala de píxel: calibre con una referencia conocida antes de medir.".to_string());
    }
    if (sat as f64) > (vol.len() as f64) * 0.02 {
        avisos.push("Más del 2 % de la imagen está saturada: puede haber metal o un ajuste de brillo errado.".to_string());
    }
    if s.iop.is_empty() {
        avisos.push("La imagen no trae su orientación: verifique el lado derecho e izquierdo antes de medir.".to_string());
    }
    if otras_series > 0 {
        avisos.push(format!(
            "Había {} en la carpeta. Se abrió la serie 3D principal.",
            if otras_series > 1 {
                format!("{otras_series} series más")
            } else {
                "otra serie".to_string()
            }
        ));
    }
    if saltados > 0 {
        avisos.push(format!(
            "{saltados} {} por no ser parte de la serie.",
            if saltados > 1 {
                "archivos se omitieron"
            } else {
                "archivo se omitió"
            }
        ));
    }

    let nombre = first_meta
        .as_ref()
        .filter(|p| !p.nombre.is_empty())
        .map(|p| p.nombre.clone())
        .unwrap_or_else(|| {
            dir.file_name()
                .and_then(|x| x.to_str())
                .unwrap_or("Estudio")
                .to_string()
        });

    let formato = match s.sop_class.as_str() {
        "1.2.840.10008.5.1.4.1.1.2.1" => "DICOM Enhanced CT",
        "1.2.840.10008.5.1.4.1.1.13.1.2" => "DICOM X-Ray 3D Craniofacial",
        "1.2.840.10008.5.1.4.1.1.13.1.1" => "DICOM X-Ray 3D Angiographic",
        "1.2.840.10008.5.1.4.1.1.2" => "DICOM CT / CBCT",
        _ => "DICOM 3D",
    }
    .to_string();

    let confianza = if s.sin_escala {
        "baja"
    } else if s.aprox || s.esc_var || (!con_pos && s.esp_sbs.is_none()) {
        "media"
    } else {
        "alta"
    }
    .to_string();

    Ok(LoadedStudy {
        meta: StudyMeta {
            nx,
            ny,
            nz,
            sp,
            st: if remu { sp } else { st },
            remuestreo,
            sin_escala: if s.sin_escala { Some(true) } else { None },
            nombre,
            paciente: first_meta,
            otras_series,
            saltados,
            avisos,
            calibracion: Some(CalibracionMeta {
                formato,
                fabricante: s.fabricante,
                modelo: s.modelo,
                software: s.software,
                fuente_xy: s.fuente_xy.to_string(),
                fuente_z: fuente_z.to_string(),
                px_original: [eff_pc, eff_pf, st],
                confianza,
                correcciones,
                tilt_grados,
                magnificacion: s.magnificacion,
                sp_original: sp,
            }),
        },
        vol,
    })
}

/// Voltea un volumen 3D (`nx * ny * nz`) sobre el eje `"z"` (arriba/abajo) o `"x"` (espejo der./izq.).
pub fn flip_volume(vol: &mut [u8], nx: usize, ny: usize, nz: usize, axis: &str) -> Result<(), String> {
    let area = nx.saturating_mul(ny);
    if area == 0 || nz == 0 || vol.len() != area.saturating_mul(nz) {
        return Err("Dimensiones de volumen inválidas.".to_string());
    }
    match axis {
        "z" => {
            let mut tmp = vec![0u8; area];
            for k in 0..(nz / 2) {
                let a = k * area;
                let b = (nz - 1 - k) * area;
                tmp.copy_from_slice(&vol[a..a + area]);
                vol.copy_within(b..b + area, a);
                vol[b..b + area].copy_from_slice(&tmp);
            }
            Ok(())
        }
        "x" => {
            vol.par_chunks_mut(nx).for_each(|row| {
                row.reverse();
            });
            Ok(())
        }
        _ => Err("Eje de volteo no soportado.".to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dicom_core::value::{DataSetSequence, PixelFragmentSequence, PrimitiveValue, Value as DVal};
    use dicom_core::{DataElement, VR};

    fn write_simple_ct_slice(
        dir: &Path,
        name: &str,
        sop_uid: &str,
        series_uid: &str,
        rows: u16,
        cols: u16,
        inst: i32,
        ipp: Option<&str>,
        iop: Option<&str>,
        ps: Option<&str>,
        imager_ps: Option<&str>,
        mag: Option<(f64, f64)>,
        slice_loc: Option<f64>,
        px_words: &[u16],
    ) {
        let mut obj = InMemDicomObject::new_empty();
        obj.put(DataElement::new(tags::SOP_CLASS_UID, VR::UI, PrimitiveValue::from("1.2.840.10008.5.1.4.1.1.2")));
        obj.put(DataElement::new(tags::SOP_INSTANCE_UID, VR::UI, PrimitiveValue::from(sop_uid)));
        obj.put(DataElement::new(tags::SERIES_INSTANCE_UID, VR::UI, PrimitiveValue::from(series_uid)));
        obj.put(DataElement::new(tags::MODALITY, VR::CS, PrimitiveValue::from("CT")));
        obj.put(DataElement::new(tags::MANUFACTURER, VR::LO, PrimitiveValue::from("TestBrand")));
        obj.put(DataElement::new(tags::MANUFACTURER_MODEL_NAME, VR::LO, PrimitiveValue::from("CBCT-Pro")));
        obj.put(DataElement::new(tags::INSTANCE_NUMBER, VR::IS, PrimitiveValue::from(inst.to_string())));
        obj.put(DataElement::new(tags::SAMPLES_PER_PIXEL, VR::US, PrimitiveValue::from(1u16)));
        obj.put(DataElement::new(tags::PHOTOMETRIC_INTERPRETATION, VR::CS, PrimitiveValue::from("MONOCHROME2")));
        obj.put(DataElement::new(tags::ROWS, VR::US, PrimitiveValue::from(rows)));
        obj.put(DataElement::new(tags::COLUMNS, VR::US, PrimitiveValue::from(cols)));
        obj.put(DataElement::new(tags::BITS_ALLOCATED, VR::US, PrimitiveValue::from(16u16)));
        obj.put(DataElement::new(tags::BITS_STORED, VR::US, PrimitiveValue::from(12u16)));
        obj.put(DataElement::new(tags::HIGH_BIT, VR::US, PrimitiveValue::from(11u16)));
        obj.put(DataElement::new(tags::PIXEL_REPRESENTATION, VR::US, PrimitiveValue::from(0u16)));
        obj.put(DataElement::new(tags::RESCALE_INTERCEPT, VR::DS, PrimitiveValue::from("-1000")));
        obj.put(DataElement::new(tags::RESCALE_SLOPE, VR::DS, PrimitiveValue::from("1")));
        if let Some(s) = ipp {
            obj.put(DataElement::new(tags::IMAGE_POSITION_PATIENT, VR::DS, PrimitiveValue::from(s)));
        }
        if let Some(s) = iop {
            obj.put(DataElement::new(tags::IMAGE_ORIENTATION_PATIENT, VR::DS, PrimitiveValue::from(s)));
        }
        if let Some(s) = ps {
            obj.put(DataElement::new(tags::PIXEL_SPACING, VR::DS, PrimitiveValue::from(s)));
        }
        if let Some(s) = imager_ps {
            obj.put(DataElement::new(tags::IMAGER_PIXEL_SPACING, VR::DS, PrimitiveValue::from(s)));
        }
        if let Some((sid, sod)) = mag {
            obj.put(DataElement::new(TAG_DIST_SRC_DET, VR::DS, PrimitiveValue::from(format!("{sid:.2}"))));
            obj.put(DataElement::new(TAG_DIST_SRC_PAT, VR::DS, PrimitiveValue::from(format!("{sod:.2}"))));
        }
        if let Some(sl) = slice_loc {
            obj.put(DataElement::new(TAG_SLICE_LOCATION, VR::DS, PrimitiveValue::from(format!("{sl:.4}"))));
        }
        let mut px_bytes = Vec::with_capacity(px_words.len() * 2);
        for w in px_words {
            px_bytes.extend_from_slice(&w.to_le_bytes());
        }
        obj.put(DataElement::new(tags::PIXEL_DATA, VR::OW, PrimitiveValue::U8(px_bytes.into())));
        let file_obj = obj
            .with_meta(
                dicom_object::FileMetaTableBuilder::new()
                    .transfer_syntax("1.2.840.10008.1.2.1")
                    .media_storage_sop_class_uid("1.2.840.10008.5.1.4.1.1.2")
                    .media_storage_sop_instance_uid(sop_uid),
            )
            .unwrap();
        file_obj.write_to_file(dir.join(name)).unwrap();
    }

    #[test]
    fn enhanced_ct_multiframe_functional_groups_and_lps_z_order() {
        let tmp = tempfile::tempdir().unwrap();
        let dcm_path = tmp.path().join("planmeca_enhanced.dcm");

        let rows = 8u16;
        let cols = 8u16;
        let nf = 24usize;

        let mut pm = InMemDicomObject::new_empty();
        pm.put(DataElement::new(tags::PIXEL_SPACING, VR::DS, PrimitiveValue::from("0.1500\\0.1500")));
        pm.put(DataElement::new(tags::SLICE_THICKNESS, VR::DS, PrimitiveValue::from("0.1500")));

        let mut po = InMemDicomObject::new_empty();
        po.put(DataElement::new(
            tags::IMAGE_ORIENTATION_PATIENT,
            VR::DS,
            PrimitiveValue::from("1.0\\0.0\\0.0\\0.0\\1.0\\0.0"),
        ));

        let mut pvt = InMemDicomObject::new_empty();
        pvt.put(DataElement::new(tags::RESCALE_INTERCEPT, VR::DS, PrimitiveValue::from("-1000")));
        pvt.put(DataElement::new(tags::RESCALE_SLOPE, VR::DS, PrimitiveValue::from("1")));

        let mut shared_item = InMemDicomObject::new_empty();
        shared_item.put(DataElement::new(TAG_PIXEL_MEASURES_SEQ, VR::SQ, DVal::Sequence(DataSetSequence::from(vec![pm]))));
        shared_item.put(DataElement::new(TAG_PLANE_ORI_SEQ, VR::SQ, DVal::Sequence(DataSetSequence::from(vec![po]))));
        shared_item.put(DataElement::new(TAG_PIXEL_VAL_TRANS_SEQ, VR::SQ, DVal::Sequence(DataSetSequence::from(vec![pvt]))));

        let mut pf_items = Vec::with_capacity(nf);
        let mut px_words: Vec<u16> = Vec::with_capacity(nf * (rows as usize) * (cols as usize));
        for fr in 0..nf {
            let z_mm = (nf - fr) as f64 * 0.15;
            let mut pp = InMemDicomObject::new_empty();
            pp.put(DataElement::new(tags::IMAGE_POSITION_PATIENT, VR::DS, PrimitiveValue::from(format!("0\\0\\{z_mm:.4}"))));
            let mut pf = InMemDicomObject::new_empty();
            pf.put(DataElement::new(TAG_PLANE_POS_SEQ, VR::SQ, DVal::Sequence(DataSetSequence::from(vec![pp]))));
            pf_items.push(pf);

            let raw_val = if fr == 0 { 2500u16 } else if fr == nf - 1 { 800u16 } else { 1500u16 };
            for _ in 0..(rows as usize * cols as usize) {
                px_words.push(raw_val);
            }
        }

        let mut obj = InMemDicomObject::new_empty();
        obj.put(DataElement::new(tags::SOP_CLASS_UID, VR::UI, PrimitiveValue::from("1.2.840.10008.5.1.4.1.1.2.1")));
        obj.put(DataElement::new(tags::SOP_INSTANCE_UID, VR::UI, PrimitiveValue::from("1.2.826.0.1.3680043.2.100.1")));
        obj.put(DataElement::new(tags::SERIES_INSTANCE_UID, VR::UI, PrimitiveValue::from("1.2.826.0.1.3680043.2.100.2")));
        obj.put(DataElement::new(tags::MODALITY, VR::CS, PrimitiveValue::from("CT")));
        obj.put(DataElement::new(tags::SAMPLES_PER_PIXEL, VR::US, PrimitiveValue::from(1u16)));
        obj.put(DataElement::new(tags::PHOTOMETRIC_INTERPRETATION, VR::CS, PrimitiveValue::from("MONOCHROME2")));
        obj.put(DataElement::new(tags::NUMBER_OF_FRAMES, VR::IS, PrimitiveValue::from(nf.to_string())));
        obj.put(DataElement::new(tags::ROWS, VR::US, PrimitiveValue::from(rows)));
        obj.put(DataElement::new(tags::COLUMNS, VR::US, PrimitiveValue::from(cols)));
        obj.put(DataElement::new(tags::BITS_ALLOCATED, VR::US, PrimitiveValue::from(16u16)));
        obj.put(DataElement::new(tags::BITS_STORED, VR::US, PrimitiveValue::from(12u16)));
        obj.put(DataElement::new(tags::HIGH_BIT, VR::US, PrimitiveValue::from(11u16)));
        obj.put(DataElement::new(tags::PIXEL_REPRESENTATION, VR::US, PrimitiveValue::from(0u16)));
        obj.put(DataElement::new(TAG_SHARED_FG, VR::SQ, DVal::Sequence(DataSetSequence::from(vec![shared_item]))));
        obj.put(DataElement::new(TAG_PER_FRAME_FG, VR::SQ, DVal::Sequence(DataSetSequence::from(vec![pf_items.remove(0)].into_iter().chain(pf_items).collect::<Vec<_>>()))));
        let mut px_bytes = Vec::with_capacity(px_words.len() * 2);
        for w in px_words {
            px_bytes.extend_from_slice(&w.to_le_bytes());
        }
        let _ = PixelFragmentSequence::new_fragments(Vec::<Vec<u8>>::new());
        obj.put(DataElement::new(tags::PIXEL_DATA, VR::OW, PrimitiveValue::U8(px_bytes.into())));

        let file_obj = obj
            .with_meta(
                dicom_object::FileMetaTableBuilder::new()
                    .transfer_syntax("1.2.840.10008.1.2.1")
                    .media_storage_sop_class_uid("1.2.840.10008.5.1.4.1.1.2.1")
                    .media_storage_sop_instance_uid("1.2.826.0.1.3680043.2.100.1"),
            )
            .unwrap();
        file_obj.write_to_file(&dcm_path).unwrap();

        let study = load_dicom_dir(tmp.path()).unwrap();
        assert_eq!(study.meta.nx, 8);
        assert_eq!(study.meta.ny, 8);
        assert_eq!(study.meta.nz, 24);
        assert!((study.meta.sp - 0.15).abs() < 1e-6);
        assert!((study.meta.st - 0.15).abs() < 1e-6);
        assert_eq!(study.meta.sin_escala, None);
        let cal = study.meta.calibracion.unwrap();
        assert_eq!(cal.confianza, "alta");
        assert_eq!(cal.fuente_xy, "PixelMeasuresSequence");
        assert_eq!(cal.fuente_z, "ImagePositionPatient");
        let z0 = study.vol[0];
        let z_top = study.vol[(nf - 1) * 64];
        assert!(z_top > z0 + 80);
    }

    #[test]
    fn imager_pixel_spacing_compensated_by_sid_sod_and_slice_location_fallback() {
        let tmp = tempfile::tempdir().unwrap();
        let px = vec![1500u16; 8 * 8];
        for k in 0..22 {
            // IPP constante 0\0\0 (bug frecuente en escáneres económicos) + SliceLocation exacto cada 0.25 mm
            // ImagerPixelSpacing = 0.30 mm con SID=600, SOD=400 -> magnificación 1.5x -> escala real = 0.20 mm
            write_simple_ct_slice(
                tmp.path(),
                &format!("sl_{k:03}.dcm"),
                &format!("1.2.826.0.1.3680043.2.200.{}", k + 1),
                "1.2.826.0.1.3680043.2.200.0",
                8,
                8,
                k + 1,
                Some("0\\0\\0"),
                Some("1\\0\\0\\0\\1\\0"),
                None,
                Some("0,30\\0,30"), // coma decimal regional
                Some((600.0, 400.0)),
                Some(k as f64 * 0.25),
                &px,
            );
        }
        let study = load_dicom_dir(tmp.path()).unwrap();
        assert!((study.meta.sp - 0.20).abs() < 1e-5, "sp={}", study.meta.sp);
        assert!((study.meta.st - 0.20).abs() < 1e-5);
        // 21 * 0.25 = 5.25 mm -> 5.25 / 0.20 = 26.25 -> 27 cortes cúbicos
        assert_eq!(study.meta.nz, 27);
        let cal = study.meta.calibracion.unwrap();
        assert_eq!(cal.fuente_z, "SliceLocation");
        assert_eq!(cal.confianza, "alta");
        assert!((cal.magnificacion.unwrap() - 1.5).abs() < 1e-4);
    }

    #[test]
    fn gantry_tilt_deskew_straightens_vertical_rod() {
        let tmp = tempfile::tempdir().unwrap();
        let (rows, cols, nz) = (24u16, 16u16, 24usize);
        let sp = 0.5f64; // mm
        // Pórtico inclinado ~14° en Y: cada corte (dz=0.5 mm) desplaza IPP.y en +0.125 mm
        // Varilla vertical real en Y_phys = 6.0 mm (X_phys = 4.0 mm -> col 8)
        for k in 0..nz {
            let oy = k as f64 * 0.125;
            let z = k as f64 * sp;
            let mut px = vec![500u16; (rows as usize) * (cols as usize)];
            let y_slice_px = ((6.0 - oy) / sp).round() as isize;
            if y_slice_px >= 0 && y_slice_px < rows as isize {
                px[(y_slice_px as usize) * (cols as usize) + 8] = 3500;
            }
            write_simple_ct_slice(
                tmp.path(),
                &format!("t_{k:03}.dcm"),
                &format!("1.2.826.0.1.3680043.2.300.{}", k + 1),
                "1.2.826.0.1.3680043.2.300.0",
                rows,
                cols,
                (k + 1) as i32,
                Some(&format!("0\\{oy:.4}\\{z:.4}")),
                Some("1\\0\\0\\0\\1\\0"),
                Some("0.5\\0.5"),
                None,
                None,
                None,
                &px,
            );
        }
        let study = load_dicom_dir(tmp.path()).unwrap();
        let cal = study.meta.calibracion.unwrap();
        assert!(cal.tilt_grados.unwrap() > 13.0 && cal.tilt_grados.unwrap() < 15.0);
        // Buscar fila del máximo en col 8 para z=0 y z=nz-1: tras deskew deben coincidir en la misma fila Y
        let find_y = |z_idx: usize| -> usize {
            let mut best_y = 0;
            let mut best_v = 0u8;
            for y in 0..study.meta.ny {
                let v = study.vol[(z_idx * study.meta.ny + y) * study.meta.nx + 8];
                if v > best_v {
                    best_v = v;
                    best_y = y;
                }
            }
            best_y
        };
        let y_bot = find_y(0);
        let y_top = find_y(study.meta.nz - 1);
        assert!(
            (y_bot as isize - y_top as isize).abs() <= 1,
            "La varilla vertical debe quedar enderezada (y_bot={y_bot}, y_top={y_top})"
        );
    }

    #[test]
    fn flip_volume_z_and_x() {
        let mut v = vec![
            1, 2, 3, 4, // z=0
            5, 6, 7, 8, // z=1
        ];
        flip_volume(&mut v, 2, 2, 2, "z").unwrap();
        assert_eq!(v, vec![5, 6, 7, 8, 1, 2, 3, 4]);
        flip_volume(&mut v, 2, 2, 2, "x").unwrap();
        assert_eq!(v, vec![6, 5, 8, 7, 2, 1, 4, 3]);
    }
}
