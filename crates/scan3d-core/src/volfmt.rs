//! Lectores de volúmenes 3D médicos/dentales en Rust puro:
//! - NIfTI-1 (`.nii`, `.nii.gz`)
//! - NRRD (`.nrrd`, `.nhdr`)
//! - MetaImage (`.mhd`, `.mha`)
//!
//! Todos preservan el espaciado físico en mm (`pixdim` / `space directions` / `ElementSpacing`),
//! convierten unidades (m, cm, mm, µm) a milímetros y remuestrean a vóxel cúbico exacto.

use crate::dicom::{
    remuestrear_volumen_anisotropo, CalibracionMeta, LoadedStudy, RemuestreoMeta, StudyMeta,
};
use crate::{MAX_EJE, MAX_VOL_BYTES};
use flate2::read::{GzDecoder, ZlibDecoder};
use rayon::prelude::*;
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

const TOL_ISO: f64 = 0.001;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VolFormat {
    Nifti,
    Nrrd,
    MetaImage,
}

pub fn detect_vol_format(path: &Path) -> Option<VolFormat> {
    if !path.is_file() {
        return None;
    }
    let lower = path.to_string_lossy().to_ascii_lowercase();
    if lower.ends_with(".nii.gz") || lower.ends_with(".nii") {
        return Some(VolFormat::Nifti);
    }
    if lower.ends_with(".nrrd") || lower.ends_with(".nhdr") {
        return Some(VolFormat::Nrrd);
    }
    if lower.ends_with(".mhd") || lower.ends_with(".mha") {
        return Some(VolFormat::MetaImage);
    }
    // Detección por cabecera mágica (por si viene sin extensión)
    let mut buf = [0u8; 16];
    let n = File::open(path).and_then(|mut f| f.read(&mut buf)).unwrap_or(0);
    if n >= 7 && &buf[0..7] == b"NRRD000" {
        return Some(VolFormat::Nrrd);
    }
    None
}

/// Busca un volumen NIfTI/NRRD/MetaImage dentro de una carpeta (p. ej. tras extraer un ZIP/RAR).
pub fn find_vol_file_in_dir(dir: &Path) -> Option<(PathBuf, VolFormat)> {
    if dir.is_file() {
        return detect_vol_format(dir).map(|f| (dir.to_path_buf(), f));
    }
    let mut stack = vec![dir.to_path_buf()];
    let mut best: Option<(u64, PathBuf, VolFormat)> = None;
    while let Some(cur) = stack.pop() {
        let Ok(rd) = fs::read_dir(&cur) else { continue };
        for entry in rd.flatten() {
            let p = entry.path();
            let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if name.starts_with('.') || name == "__MACOSX" {
                continue;
            }
            if p.is_dir() {
                stack.push(p);
            } else if let Some(fmt) = detect_vol_format(&p) {
                let sz = entry.metadata().map(|m| m.len()).unwrap_or(0);
                if best.as_ref().map(|b| sz > b.0).unwrap_or(true) {
                    best = Some((sz, p, fmt));
                }
            }
        }
    }
    best.map(|(_, p, f)| (p, f))
}

#[derive(Debug, Clone, Copy)]
enum ScalarType {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    F32,
    F64,
}

impl ScalarType {
    fn byte_size(self) -> usize {
        match self {
            ScalarType::U8 | ScalarType::I8 => 1,
            ScalarType::U16 | ScalarType::I16 => 2,
            ScalarType::U32 | ScalarType::I32 | ScalarType::F32 => 4,
            ScalarType::F64 => 8,
        }
    }
}

fn read_scalar_f64(bytes: &[u8], idx: usize, ty: ScalarType, big_endian: bool) -> f64 {
    let b = ty.byte_size();
    let off = idx * b;
    match ty {
        ScalarType::U8 => bytes[off] as f64,
        ScalarType::I8 => (bytes[off] as i8) as f64,
        ScalarType::U16 => {
            let arr = [bytes[off], bytes[off + 1]];
            (if big_endian { u16::from_be_bytes(arr) } else { u16::from_le_bytes(arr) }) as f64
        }
        ScalarType::I16 => {
            let arr = [bytes[off], bytes[off + 1]];
            (if big_endian { i16::from_be_bytes(arr) } else { i16::from_le_bytes(arr) }) as f64
        }
        ScalarType::U32 => {
            let arr = [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]];
            (if big_endian { u32::from_be_bytes(arr) } else { u32::from_le_bytes(arr) }) as f64
        }
        ScalarType::I32 => {
            let arr = [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]];
            (if big_endian { i32::from_be_bytes(arr) } else { i32::from_le_bytes(arr) }) as f64
        }
        ScalarType::F32 => {
            let arr = [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]];
            (if big_endian { f32::from_be_bytes(arr) } else { f32::from_le_bytes(arr) }) as f64
        }
        ScalarType::F64 => {
            let arr = [
                bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3],
                bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7],
            ];
            if big_endian { f64::from_be_bytes(arr) } else { f64::from_le_bytes(arr) }
        }
    }
}

/// Cuantiza valores de intensidad del volumen a `u8` compatible con el visor HU `[-500, 3000]`.
/// Si los datos ya están en rango HU (típico CBCT/CT), usa la escala estándar HU exacta;
/// si no (p. ej. 8-bit 0..255 o intensidades normalizadas 0..1), mapea linealmente.
fn quantize_raw_volume(
    raw: &[u8],
    total: usize,
    ty: ScalarType,
    big_endian: bool,
    slope: f64,
    inter: f64,
) -> Result<Vec<u8>, String> {
    let needed = total
        .checked_mul(ty.byte_size())
        .ok_or_else(|| "Tamaño de volumen fuera de rango.".to_string())?;
    if raw.len() < needed {
        return Err(format!(
            "El archivo de volumen está incompleto (esperados {needed} bytes, leídos {}).",
            raw.len()
        ));
    }

    // Muestrear ~16k vóxeles para decidir si ya está en unidades HU o requiere reescalado lineal
    let step = (total / 16_384).max(1);
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    let mut i = 0;
    while i < total {
        let v = read_scalar_f64(raw, i, ty, big_endian) * slope + inter;
        if v.is_finite() {
            if v < vmin { vmin = v; }
            if v > vmax { vmax = v; }
        }
        i += step;
    }
    if !vmin.is_finite() || !vmax.is_finite() {
        return Ok(vec![0u8; total]);
    }

    let es_hu = vmin < -100.0 && vmax > 300.0 && vmax <= 32_000.0;
    let (scale_q, off_q) = if es_hu {
        (255.0 / 3500.0, 500.0 * (255.0 / 3500.0))
    } else if matches!(ty, ScalarType::U8) && (slope - 1.0).abs() < 1e-9 && inter.abs() < 1e-9 {
        return Ok(raw[..total].to_vec());
    } else {
        let span = (vmax - vmin).max(1e-6);
        (255.0 / span, -vmin * (255.0 / span))
    };

    let mut out = vec![0u8; total];
    out.par_iter_mut().enumerate().for_each(|(idx, dst)| {
        let v = read_scalar_f64(raw, idx, ty, big_endian) * slope + inter;
        let q = if v.is_finite() { v * scale_q + off_q } else { 0.0 };
        *dst = q.clamp(0.0, 255.0) as u8;
    });
    Ok(out)
}

fn flip_axes_in_place(vol: &mut [u8], nx: usize, ny: usize, nz: usize, flip_x: bool, flip_y: bool, flip_z: bool) {
    let area = nx * ny;
    if flip_x {
        vol.par_chunks_mut(nx).for_each(|row| row.reverse());
    }
    if flip_y {
        vol.par_chunks_mut(area).for_each(|sl| {
            for r in 0..(ny / 2) {
                let top = r * nx;
                let bot = (ny - 1 - r) * nx;
                for c in 0..nx {
                    sl.swap(top + c, bot + c);
                }
            }
        });
    }
    if flip_z {
        let mut tmp = vec![0u8; area];
        for k in 0..(nz / 2) {
            let a = k * area;
            let b = (nz - 1 - k) * area;
            tmp.copy_from_slice(&vol[a..a + area]);
            vol.copy_within(b..b + area, a);
            vol[b..b + area].copy_from_slice(&tmp);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn finalize_volume(
    path: &Path,
    mut vol: Vec<u8>,
    nx: usize,
    ny: usize,
    nz: usize,
    dx: f64,
    dy: f64,
    dz: f64,
    flip_x: bool,
    flip_y: bool,
    flip_z: bool,
    formato: &str,
    fuente_xy: &str,
    fuente_z: &str,
    mut correcciones: Vec<String>,
    mut avisos: Vec<String>,
) -> Result<LoadedStudy, String> {
    if nx == 0 || ny == 0 || nz == 0 || nx > MAX_EJE || ny > MAX_EJE || nz > MAX_EJE {
        return Err("Las dimensiones del volumen 3D están fuera de rango.".to_string());
    }
    let sin_escala = !(dx.is_finite() && dx > 0.0 && dy.is_finite() && dy > 0.0 && dz.is_finite() && dz > 0.0);
    let (dx, dy, dz) = if sin_escala { (1.0, 1.0, 1.0) } else { (dx, dy, dz) };

    if flip_x || flip_y || flip_z {
        flip_axes_in_place(&mut vol, nx, ny, nz, flip_x, flip_y, flip_z);
        correcciones.push("Orientación normalizada a LPS dental".to_string());
    }

    let sp = dx.min(dy).min(dz);
    let dr = |a: f64, b: f64| (a - b).abs() / b.max(1e-12);
    let remu = !sin_escala && (dr(dx, sp) > TOL_ISO || dr(dy, sp) > TOL_ISO || dr(dz, sp) > TOL_ISO);

    let (vol_out, onx, ony, onz, remuestreo) = if remu {
        let (v, rnx, rny, rnz) = remuestrear_volumen_anisotropo(&vol, nx, ny, nz, dx, dy, dz, sp)?;
        correcciones.push(format!(
            "Remuestreado a vóxel cúbico de {sp:.3} mm (original {dx:.3} × {dy:.3} × {dz:.3} mm)"
        ));
        avisos.push(format!(
            "El volumen venía con vóxel de {dx:.3} × {dy:.3} × {dz:.3} mm: se ajustó a vóxel cúbico de {sp:.3} mm para medir con precisión."
        ));
        (
            v,
            rnx,
            rny,
            rnz,
            Some(RemuestreoMeta {
                st_original: dz,
                nz_original: nz,
            }),
        )
    } else {
        (vol, nx, ny, nz, None)
    };

    if sin_escala {
        avisos.push("El archivo no trae escala física en mm: calibra con una referencia conocida antes de medir.".to_string());
    }

    let nombre = path
        .file_name()
        .and_then(|s| s.to_str())
        .map(|s| {
            s.trim_end_matches(".gz")
                .trim_end_matches(".nii")
                .trim_end_matches(".NII")
                .trim_end_matches(".nrrd")
                .trim_end_matches(".nhdr")
                .trim_end_matches(".mhd")
                .trim_end_matches(".mha")
                .to_string()
        })
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Estudio 3D".to_string());

    let confianza = if sin_escala { "baja" } else { "alta" }.to_string();

    Ok(LoadedStudy {
        meta: StudyMeta {
            nx: onx,
            ny: ony,
            nz: onz,
            sp,
            st: if remu { sp } else { dz },
            remuestreo,
            sin_escala: if sin_escala { Some(true) } else { None },
            nombre,
            paciente: None,
            otras_series: 0,
            saltados: 0,
            avisos,
            calibracion: Some(CalibracionMeta {
                formato: formato.to_string(),
                fabricante: String::new(),
                modelo: String::new(),
                software: String::new(),
                fuente_xy: if sin_escala { "Desconocida".to_string() } else { fuente_xy.to_string() },
                fuente_z: if sin_escala { "Desconocida".to_string() } else { fuente_z.to_string() },
                px_original: [dx, dy, dz],
                confianza,
                correcciones,
                tilt_grados: None,
                magnificacion: None,
                sp_original: sp,
            }),
        },
        vol: vol_out,
    })
}

// El archivo de datos que nombra una cabecera solo puede estar en su misma carpeta (o más adentro).
fn ruta_datos(cabecera: &Path, nombre: &str) -> Result<PathBuf, String> {
    let fuera = || "El archivo de datos indicado en la cabecera está fuera de la carpeta del estudio.".to_string();
    let rel = Path::new(nombre.trim());
    if !rel.components().all(|c| matches!(c, std::path::Component::Normal(_) | std::path::Component::CurDir)) {
        return Err(fuera());
    }
    let base = cabecera.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    let destino = base.join(rel);
    // un enlace simbólico tampoco puede sacar la lectura de la carpeta
    let real = destino.canonicalize().map_err(|e| format!("No se encontró el archivo de datos ({nombre}): {e}"))?;
    if !real.starts_with(base.canonicalize().map_err(|e| e.to_string())?) {
        return Err(fuera());
    }
    Ok(real)
}

const AVISO_SIN_ORIENTACION: &str = "La imagen no trae una orientación fiable: verifique el lado derecho e izquierdo antes de medir.";

fn read_all_maybe_gz(path: &Path) -> Result<Vec<u8>, String> {
    let f = File::open(path).map_err(|e| format!("No se pudo abrir el archivo: {e}"))?;
    let mut rd = BufReader::new(f);
    let mut magic = [0u8; 2];
    let n = rd.read(&mut magic).map_err(|e| e.to_string())?;
    let is_gz = n == 2 && magic == [0x1f, 0x8b];
    let f2 = File::open(path).map_err(|e| format!("No se pudo abrir el archivo: {e}"))?;
    let mut out = Vec::new();
    if is_gz {
        let gz = GzDecoder::new(BufReader::new(f2));
        gz.take((MAX_VOL_BYTES as u64) * 4 + 1024 * 1024)
            .read_to_end(&mut out)
            .map_err(|e| format!("No se pudo descomprimir archivo GZIP: {e}"))?;
    } else {
        let br = BufReader::new(f2);
        br.take((MAX_VOL_BYTES as u64) * 4 + 1024 * 1024)
            .read_to_end(&mut out)
            .map_err(|e| format!("No se pudo leer el archivo: {e}"))?;
    }
    Ok(out)
}

/// Carga un archivo NIfTI-1 (`.nii` o `.nii.gz`).
pub fn load_nifti<F>(path: &Path, on_progress: F) -> Result<LoadedStudy, String>
where
    F: Fn(u8, &str),
{
    on_progress(12, "Leyendo archivo NIfTI…");
    let data = read_all_maybe_gz(path)?;
    if data.len() < 348 {
        return Err("El archivo NIfTI es demasiado pequeño o está dañado.".to_string());
    }
    let sizeof_le = i32::from_le_bytes([data[0], data[1], data[2], data[3]]);
    let sizeof_be = i32::from_be_bytes([data[0], data[1], data[2], data[3]]);
    let be = if sizeof_le == 348 {
        false
    } else if sizeof_be == 348 {
        true
    } else {
        return Err("Cabecera NIfTI-1 no válida (se esperaba sizeof_hdr = 348).".to_string());
    };

    let r_i16 = |off: usize| -> i16 {
        let a = [data[off], data[off + 1]];
        if be { i16::from_be_bytes(a) } else { i16::from_le_bytes(a) }
    };
    let r_f32 = |off: usize| -> f32 {
        let a = [data[off], data[off + 1], data[off + 2], data[off + 3]];
        if be { f32::from_be_bytes(a) } else { f32::from_le_bytes(a) }
    };

    let ndim = r_i16(40);
    if ndim < 3 {
        return Err("El archivo NIfTI no contiene un volumen 3D.".to_string());
    }
    let nx = r_i16(42).max(0) as usize;
    let ny = r_i16(44).max(0) as usize;
    let nz = r_i16(46).max(0) as usize;
    let total = nx
        .checked_mul(ny)
        .and_then(|v| v.checked_mul(nz))
        .ok_or_else(|| "Dimensiones NIfTI fuera de rango.".to_string())?;
    if total == 0 || nx > MAX_EJE || ny > MAX_EJE || nz > MAX_EJE || total > MAX_VOL_BYTES {
        return Err("El volumen NIfTI supera el tamaño permitido (1,5 GB).".to_string());
    }

    let datatype = r_i16(70);
    let ty = match datatype {
        2 => ScalarType::U8,
        4 => ScalarType::I16,
        8 => ScalarType::I32,
        16 => ScalarType::F32,
        64 => ScalarType::F64,
        256 => ScalarType::I8,
        512 => ScalarType::U16,
        768 => ScalarType::U32,
        other => return Err(format!("Tipo de dato NIfTI no soportado (código {other}).")),
    };

    let mut dx = (r_f32(80) as f64).abs();
    let mut dy = (r_f32(84) as f64).abs();
    let mut dz = (r_f32(88) as f64).abs();

    // xyzt_units (byte 123, bits 0..2): 1 = metros, 2 = mm, 3 = micrómetros
    let xyzt_units = data[123] & 0x07;
    let unit_mult = match xyzt_units {
        1 => 1000.0,
        3 => 0.001,
        _ => 1.0,
    };
    dx *= unit_mult;
    dy *= unit_mult;
    dz *= unit_mult;

    let mut slope = r_f32(112) as f64;
    let mut inter = r_f32(116) as f64;
    if !slope.is_finite() || slope == 0.0 {
        slope = 1.0;
        inter = 0.0;
    } else if !inter.is_finite() {
        inter = 0.0;
    }

    let vox_off = (r_f32(108).max(348.0).round() as usize).min(data.len());
    // sform (código en byte 254..256): en NIfTI la convención es RAS; si srow_x[0]>0 y srow_y[1]>0 convertimos RAS->LPS (flip X/Y)
    let sform_code = r_i16(254);
    let qform_code = r_i16(252);
    let (flip_x, flip_y, flip_z) = if sform_code > 0 && data.len() >= 328 {
        let sx = r_f32(280) as f64;
        let sy = r_f32(300) as f64;
        let sz = r_f32(320) as f64;
        // En LPS: X crece hacia Izquierda (-R), Y hacia Posterior (-A), Z hacia Superior (+S)
        (sx > 0.0, sy > 0.0, sz < 0.0)
    } else if qform_code > 0 {
        (true, true, false)
    } else {
        (false, false, false)
    };

    on_progress(50, "Decodificando volumen NIfTI…");
    let vol = quantize_raw_volume(&data[vox_off..], total, ty, be, slope, inter)?;
    on_progress(78, "Calibrando vóxel cúbico…");
    finalize_volume(
        path,
        vol,
        nx,
        ny,
        nz,
        dx,
        dy,
        dz,
        flip_x,
        flip_y,
        flip_z,
        "NIfTI (.nii)",
        "NIfTI pixdim",
        "NIfTI pixdim",
        Vec::new(),
        if sform_code > 0 && data.len() >= 328 { Vec::new() } else { vec![AVISO_SIN_ORIENTACION.to_string()] },
    )
}

fn unit_to_mm(u: &str) -> f64 {
    match u.trim().trim_matches('"').to_ascii_lowercase().as_str() {
        "m" | "meter" | "meters" | "metro" | "metros" => 1000.0,
        "cm" | "centimeter" | "centimeters" => 10.0,
        "um" | "µm" | "micrometer" | "micrometers" => 0.001,
        _ => 1.0,
    }
}

fn parse_nrrd_vec3(tok: &str) -> Option<[f64; 3]> {
    let inner = tok.trim().trim_start_matches('(').trim_end_matches(')');
    let nums: Vec<f64> = inner
        .split(',')
        .filter_map(|p| p.trim().replace(',', ".").parse::<f64>().ok())
        .collect();
    if nums.len() == 3 && nums.iter().all(|v| v.is_finite()) {
        Some([nums[0], nums[1], nums[2]])
    } else {
        None
    }
}

/// Carga un archivo NRRD (`.nrrd` o `.nhdr` con archivo de datos externo).
pub fn load_nrrd<F>(path: &Path, on_progress: F) -> Result<LoadedStudy, String>
where
    F: Fn(u8, &str),
{
    on_progress(12, "Leyendo cabecera NRRD…");
    let raw_all = fs::read(path).map_err(|e| format!("No se pudo abrir archivo NRRD: {e}"))?;
    if raw_all.len() < 12 || !raw_all.starts_with(b"NRRD000") {
        return Err("Este archivo no tiene una cabecera NRRD válida.".to_string());
    }

    // Buscar separador de cabecera (línea en blanco: \n\n o \r\n\r\n)
    let mut hdr_end = raw_all.len();
    let mut data_off = raw_all.len();
    for i in 0..raw_all.len().saturating_sub(1) {
        if raw_all[i] == b'\n' && raw_all[i + 1] == b'\n' {
            hdr_end = i;
            data_off = i + 2;
            break;
        }
        if i + 3 < raw_all.len()
            && raw_all[i] == b'\r'
            && raw_all[i + 1] == b'\n'
            && raw_all[i + 2] == b'\r'
            && raw_all[i + 3] == b'\n'
        {
            hdr_end = i;
            data_off = i + 4;
            break;
        }
    }

    let hdr_str = String::from_utf8_lossy(&raw_all[..hdr_end]);
    let mut ty_str = String::new();
    let mut encoding = "raw".to_string();
    let mut endian = "little".to_string();
    let mut sizes: Vec<usize> = Vec::new();
    let mut spacings: Vec<f64> = Vec::new();
    let mut dirs: Vec<[f64; 3]> = Vec::new();
    let mut space = String::new();
    let mut units: Vec<f64> = vec![1.0, 1.0, 1.0];
    let mut data_file: Option<String> = None;

    for line in hdr_str.lines().skip(1) {
        let ln = line.trim();
        if ln.is_empty() || ln.starts_with('#') {
            continue;
        }
        let Some((k, v)) = ln.split_once(':') else { continue };
        let key = k.trim().to_ascii_lowercase();
        let val = v.trim();
        match key.as_str() {
            "type" => ty_str = val.to_ascii_lowercase(),
            "encoding" => encoding = val.to_ascii_lowercase(),
            "endian" => endian = val.to_ascii_lowercase(),
            "space" => space = val.to_ascii_lowercase(),
            "sizes" => {
                sizes = val
                    .split_whitespace()
                    .filter_map(|s| s.parse::<usize>().ok())
                    .collect();
            }
            "spacings" => {
                spacings = val
                    .split_whitespace()
                    .filter_map(|s| s.parse::<f64>().ok())
                    .collect();
            }
            "space directions" => {
                for tok in val.split_whitespace() {
                    if let Some(v3) = parse_nrrd_vec3(tok) {
                        dirs.push(v3);
                    }
                }
            }
            "space units" => {
                let u: Vec<f64> = val.split_whitespace().map(unit_to_mm).collect();
                if u.len() >= 3 {
                    units = u;
                }
            }
            "data file" | "datafile" => {
                data_file = Some(val.to_string());
            }
            _ => {}
        }
    }

    if sizes.len() < 3 {
        return Err("El archivo NRRD no define 3 dimensiones (sizes).".to_string());
    }
    let (nx, ny, nz) = (sizes[0], sizes[1], sizes[2]);
    let total = nx
        .checked_mul(ny)
        .and_then(|v| v.checked_mul(nz))
        .ok_or_else(|| "Dimensiones NRRD fuera de rango.".to_string())?;
    if total == 0 || nx > MAX_EJE || ny > MAX_EJE || nz > MAX_EJE || total > MAX_VOL_BYTES {
        return Err("El volumen NRRD supera el tamaño permitido (1,5 GB).".to_string());
    }

    let ty = match ty_str.as_str() {
        "uchar" | "unsigned char" | "uint8" | "uint8_t" => ScalarType::U8,
        "signed char" | "int8" | "int8_t" => ScalarType::I8,
        "ushort" | "unsigned short" | "unsigned short int" | "uint16" | "uint16_t" => ScalarType::U16,
        "short" | "short int" | "signed short" | "signed short int" | "int16" | "int16_t" => ScalarType::I16,
        "uint" | "unsigned int" | "uint32" | "uint32_t" => ScalarType::U32,
        "int" | "signed int" | "int32" | "int32_t" => ScalarType::I32,
        "float" => ScalarType::F32,
        "double" => ScalarType::F64,
        other => return Err(format!("Tipo de dato NRRD no soportado: {other}")),
    };
    let be = endian == "big";

    let (dx, dy, dz, fuente, flip_x, flip_y, flip_z) = if dirs.len() >= 3 {
        let norm = |v: [f64; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let dx = norm(dirs[0]) * units[0];
        let dy = norm(dirs[1]) * units[1];
        let dz = norm(dirs[2]) * units[2];
        let is_ras = space.contains("right-anterior-superior") || space == "ras";
        let fx = if is_ras { dirs[0][0] > 0.0 } else { dirs[0][0] < 0.0 };
        let fy = if is_ras { dirs[1][1] > 0.0 } else { dirs[1][1] < 0.0 };
        let fz = dirs[2][2] < 0.0;
        (dx, dy, dz, "NRRD space directions", fx, fy, fz)
    } else if spacings.len() >= 3 {
        (
            spacings[0].abs() * units[0],
            spacings[1].abs() * units[1],
            spacings[2].abs() * units[2],
            "NRRD spacings",
            false,
            false,
            false,
        )
    } else {
        (0.0, 0.0, 0.0, "Desconocida", false, false, false)
    };

    on_progress(40, "Decodificando volumen NRRD…");
    let raw_payload: Vec<u8> = if let Some(df) = data_file {
        let p = ruta_datos(path, &df)?;
        fs::read(&p).map_err(|e| format!("No se pudo leer el archivo de datos NRRD ({df}): {e}"))?
    } else {
        raw_all[data_off..].to_vec()
    };

    let decoded = match encoding.as_str() {
        "raw" => raw_payload,
        "gzip" | "gz" => {
            let mut out = Vec::new();
            let gz = GzDecoder::new(&raw_payload[..]);
            gz.take((MAX_VOL_BYTES as u64) * 4)
                .read_to_end(&mut out)
                .map_err(|e| format!("No se pudo descomprimir datos NRRD (gzip): {e}"))?;
            out
        }
        other => return Err(format!("Codificación NRRD no soportada: {other}")),
    };

    let vol = quantize_raw_volume(&decoded, total, ty, be, 1.0, 0.0)?;
    on_progress(78, "Calibrando vóxel cúbico…");
    finalize_volume(
        path,
        vol,
        nx,
        ny,
        nz,
        dx,
        dy,
        dz,
        flip_x,
        flip_y,
        flip_z,
        "NRRD (.nrrd)",
        fuente,
        fuente,
        Vec::new(),
        Vec::new(),
    )
}

/// Carga un archivo MetaImage (`.mhd` + `.raw`/`.zraw` o `.mha` autocontenido).
pub fn load_metaimage<F>(path: &Path, on_progress: F) -> Result<LoadedStudy, String>
where
    F: Fn(u8, &str),
{
    on_progress(12, "Leyendo cabecera MetaImage…");
    let raw_all = fs::read(path).map_err(|e| format!("No se pudo abrir archivo MetaImage: {e}"))?;

    let mut dims: Vec<usize> = Vec::new();
    let mut spacing: Vec<f64> = Vec::new();
    let mut el_type = String::new();
    let mut msb = false;
    let mut matriz: Vec<f64> = Vec::new();
    let mut compressed = false;
    let mut data_file = String::new();
    let mut pos = 0usize;
    let mut data_off = raw_all.len();

    while pos < raw_all.len() {
        let line_end = raw_all[pos..]
            .iter()
            .position(|&b| b == b'\n')
            .map(|rel| pos + rel)
            .unwrap_or(raw_all.len());
        let line = String::from_utf8_lossy(&raw_all[pos..line_end])
            .trim()
            .to_string();
        pos = (line_end + 1).min(raw_all.len());
        if let Some((k, v)) = line.split_once('=') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            match key.as_str() {
                "dimsize" => {
                    dims = val
                        .split_whitespace()
                        .filter_map(|s| s.parse::<usize>().ok())
                        .collect();
                }
                "elementspacing" | "elementsize" => {
                    spacing = val
                        .split_whitespace()
                        .filter_map(|s| s.replace(',', ".").parse::<f64>().ok())
                        .collect();
                }
                "transformmatrix" | "orientation" | "rotation" => {
                    matriz = val.split_whitespace().filter_map(|s| s.parse::<f64>().ok()).collect();
                }
                "elementtype" => el_type = val.to_ascii_uppercase(),
                "elementbyteordermsb" | "binarydatabyteordermsb" => {
                    msb = val.eq_ignore_ascii_case("true") || val == "1";
                }
                "compresseddata" => {
                    compressed = val.eq_ignore_ascii_case("true") || val == "1";
                }
                "elementdatafile" => {
                    data_file = val.to_string();
                    if val.eq_ignore_ascii_case("LOCAL") {
                        data_off = pos;
                        break;
                    }
                }
                _ => {}
            }
        }
    }

    if dims.len() < 3 {
        return Err("El archivo MetaImage no define DimSize de 3 ejes.".to_string());
    }
    let (nx, ny, nz) = (dims[0], dims[1], dims[2]);
    let total = nx
        .checked_mul(ny)
        .and_then(|v| v.checked_mul(nz))
        .ok_or_else(|| "Dimensiones MetaImage fuera de rango.".to_string())?;
    if total == 0 || nx > MAX_EJE || ny > MAX_EJE || nz > MAX_EJE || total > MAX_VOL_BYTES {
        return Err("El volumen MetaImage supera el tamaño permitido (1,5 GB).".to_string());
    }

    let ty = match el_type.as_str() {
        "MET_UCHAR" => ScalarType::U8,
        "MET_CHAR" => ScalarType::I8,
        "MET_USHORT" => ScalarType::U16,
        "MET_SHORT" => ScalarType::I16,
        "MET_UINT" => ScalarType::U32,
        "MET_INT" => ScalarType::I32,
        "MET_FLOAT" => ScalarType::F32,
        "MET_DOUBLE" => ScalarType::F64,
        other => return Err(format!("Tipo MetaImage no soportado: {other}")),
    };

    let (dx, dy, dz) = if spacing.len() >= 3 {
        (spacing[0].abs(), spacing[1].abs(), spacing[2].abs())
    } else {
        (0.0, 0.0, 0.0)
    };

    on_progress(40, "Decodificando volumen MetaImage…");
    let raw_payload: Vec<u8> = if data_file.eq_ignore_ascii_case("LOCAL") {
        raw_all[data_off..].to_vec()
    } else if !data_file.is_empty() {
        let p = ruta_datos(path, &data_file)?;
        fs::read(&p)
            .map_err(|e| format!("No se pudo leer el archivo de datos MetaImage ({data_file}): {e}"))?
    } else {
        return Err("Falta ElementDataFile en la cabecera MetaImage.".to_string());
    };

    let decoded = if compressed {
        let mut out = Vec::new();
        let tope = (MAX_VOL_BYTES as u64) * 4;
        let dec = ZlibDecoder::new(&raw_payload[..]);
        if dec.take(tope).read_to_end(&mut out).is_err() {
            out.clear();
            let gz = GzDecoder::new(&raw_payload[..]);
            gz.take(tope).read_to_end(&mut out)
                .map_err(|e| format!("No se pudo descomprimir MetaImage: {e}"))?;
        }
        out
    } else {
        raw_payload
    };

    let vol = quantize_raw_volume(&decoded, total, ty, msb, 1.0, 0.0)?;
    // MetaImage es LPS: un -1 en la diagonal es un eje invertido; cualquier giro no se corrige, se avisa
    let (flip_x, flip_y, flip_z, fiable) = if matriz.len() == 9 {
        let recta = (0..9).all(|i| i % 4 == 0 || matriz[i].abs() < 0.01);
        (recta && matriz[0] < 0.0, recta && matriz[4] < 0.0, recta && matriz[8] < 0.0, recta)
    } else {
        (false, false, false, false)
    };
    let avisos = if fiable { Vec::new() } else { vec![AVISO_SIN_ORIENTACION.to_string()] };
    on_progress(78, "Calibrando vóxel cúbico…");
    finalize_volume(
        path,
        vol,
        nx,
        ny,
        nz,
        dx,
        dy,
        dz,
        flip_x,
        flip_y,
        flip_z,
        "MetaImage (.mhd/.mha)",
        "MetaImage ElementSpacing",
        "MetaImage ElementSpacing",
        Vec::new(),
        avisos,
    )
}

pub fn load_vol_file<F>(path: &Path, fmt: VolFormat, on_progress: F) -> Result<LoadedStudy, String>
where
    F: Fn(u8, &str),
{
    match fmt {
        VolFormat::Nifti => load_nifti(path, on_progress),
        VolFormat::Nrrd => load_nrrd(path, on_progress),
        VolFormat::MetaImage => load_metaimage(path, on_progress),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::io::Write;

    #[test]
    fn nifti_gz_anisotropic_resamples_to_exact_mm() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cbct_test.nii.gz");
        let (nx, ny, nz) = (10usize, 10usize, 5usize);
        let mut hdr = vec![0u8; 352];
        hdr[0..4].copy_from_slice(&348i32.to_le_bytes());
        hdr[40..42].copy_from_slice(&3i16.to_le_bytes()); // ndim
        hdr[42..44].copy_from_slice(&(nx as i16).to_le_bytes());
        hdr[44..46].copy_from_slice(&(ny as i16).to_le_bytes());
        hdr[46..48].copy_from_slice(&(nz as i16).to_le_bytes());
        hdr[70..72].copy_from_slice(&4i16.to_le_bytes()); // i16
        hdr[80..84].copy_from_slice(&0.2f32.to_le_bytes()); // dx = 0.2 mm
        hdr[84..88].copy_from_slice(&0.2f32.to_le_bytes()); // dy = 0.2 mm
        hdr[88..92].copy_from_slice(&0.4f32.to_le_bytes()); // dz = 0.4 mm (anisotrópico 2x)
        hdr[108..112].copy_from_slice(&352.0f32.to_le_bytes()); // vox_offset
        hdr[112..116].copy_from_slice(&1.0f32.to_le_bytes()); // slope
        hdr[123] = 2; // mm
        hdr[344..348].copy_from_slice(b"n+1\0");

        let mut payload = Vec::with_capacity(nx * ny * nz * 2);
        for z in 0..nz {
            let hu: i16 = if z == nz - 1 { 1500 } else { -400 };
            for _ in 0..(nx * ny) {
                payload.extend_from_slice(&hu.to_le_bytes());
            }
        }
        let mut gz = GzEncoder::new(Vec::new(), Compression::fast());
        gz.write_all(&hdr).unwrap();
        gz.write_all(&payload).unwrap();
        fs::write(&path, gz.finish().unwrap()).unwrap();

        let study = load_nifti(&path, |_, _| {}).unwrap();
        // span Z = (5 - 1) * 0.4 = 1.6 mm; con sp = 0.2 mm -> nz = 1.6/0.2 + 1 = 9
        assert_eq!(study.meta.nx, 10);
        assert_eq!(study.meta.ny, 10);
        assert_eq!(study.meta.nz, 9);
        assert!((study.meta.sp - 0.2).abs() < 1e-6);
        assert!((study.meta.st - 0.2).abs() < 1e-6);
        let cal = study.meta.calibracion.unwrap();
        assert_eq!(cal.confianza, "alta");
        assert!((cal.px_original[2] - 0.4).abs() < 1e-6);
    }

    #[test]
    fn nrrd_space_directions_and_mha_load_cleanly() {
        let dir = tempfile::tempdir().unwrap();
        let nrrd_path = dir.path().join("scan.nrrd");
        let (nx, ny, nz) = (8usize, 8usize, 6usize);
        let mut buf = Vec::new();
        buf.extend_from_slice(
            b"NRRD0004\ntype: short\ndimension: 3\nspace: left-posterior-superior\nsizes: 8 8 6\nspace directions: (0.25,0,0) (0,0.25,0) (0,0,0.5)\nendian: little\nencoding: raw\n\n",
        );
        for z in 0..nz {
            let v: i16 = (z as i16) * 400 - 400;
            for _ in 0..(nx * ny) {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        fs::write(&nrrd_path, &buf).unwrap();
        let s = load_nrrd(&nrrd_path, |_, _| {}).unwrap();
        assert_eq!(s.meta.nx, 8);
        assert_eq!(s.meta.ny, 8);
        // (6 - 1) * 0.5 / 0.25 + 1 = 11
        assert_eq!(s.meta.nz, 11);
        assert!((s.meta.sp - 0.25).abs() < 1e-6);

        let mha_path = dir.path().join("scan.mha");
        let mut mbuf = Vec::new();
        mbuf.extend_from_slice(
            b"ObjectType = Image\nNDims = 3\nDimSize = 8 8 6\nElementSpacing = 0.2 0.2 0.2\nElementType = MET_SHORT\nElementByteOrderMSB = False\nElementDataFile = LOCAL\n",
        );
        for _ in 0..(nx * ny * nz) {
            mbuf.extend_from_slice(&500i16.to_le_bytes());
        }
        fs::write(&mha_path, &mbuf).unwrap();
        let m = load_metaimage(&mha_path, |_, _| {}).unwrap();
        assert_eq!((m.meta.nx, m.meta.ny, m.meta.nz), (8, 8, 6));
        assert!((m.meta.sp - 0.2).abs() < 1e-6);
    }

    #[test]
    fn cabecera_no_lee_fuera_de_su_carpeta() {
        let dir = tempfile::tempdir().unwrap();
        let sub = dir.path().join("estudio");
        fs::create_dir(&sub).unwrap();
        let secreto = dir.path().join("secreto.raw");
        fs::write(&secreto, [0u8; 8]).unwrap();
        for df in [secreto.to_str().unwrap(), "../secreto.raw"] {
            let p = sub.join("x.mhd");
            fs::write(&p, format!("DimSize = 2 2 2\nElementSpacing = 1 1 1\nElementType = MET_UCHAR\nElementDataFile = {df}\n")).unwrap();
            assert!(load_metaimage(&p, |_, _| {}).err().unwrap().contains("fuera de la carpeta"));
            let p = sub.join("x.nhdr");
            fs::write(&p, format!("NRRD0004\ntype: uchar\nsizes: 2 2 2\nencoding: raw\ndata file: {df}\n\n")).unwrap();
            assert!(load_nrrd(&p, |_, _| {}).err().unwrap().contains("fuera de la carpeta"));
        }
    }

    #[test]
    fn metaimage_en_espejo_se_corrige_y_sin_matriz_avisa() {
        let dir = tempfile::tempdir().unwrap();
        let carga = |matriz: &str| {
            let p = dir.path().join("m.mha");
            let mut b = format!("DimSize = 2 1 1\nElementSpacing = 1 1 1\n{matriz}ElementType = MET_UCHAR\nElementDataFile = LOCAL\n").into_bytes();
            b.extend_from_slice(&[0, 200]);
            fs::write(&p, b).unwrap();
            load_metaimage(&p, |_, _| {}).unwrap()
        };
        let recta = carga("TransformMatrix = 1 0 0 0 1 0 0 0 1\n");
        let espejo = carga("TransformMatrix = -1 0 0 0 1 0 0 0 1\n");
        assert_eq!(espejo.vol, recta.vol.iter().rev().copied().collect::<Vec<u8>>());
        assert!(!recta.meta.avisos.iter().any(|a| a.contains("orientación")));
        assert!(carga("").meta.avisos.iter().any(|a| a.contains("orientación")));
    }
}
