use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use flate2::read::MultiGzDecoder;
use memchr::memmem;
use numpy::PyArray1;
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use rayon::prelude::*;

use crate::mzml_spectrum::{parse_spectrum_chunk, ParseConfig, ParsedMs2Event, ParsedSpectrum};
use crate::mzml_xml::{parse_referenceable_param_groups, CvParamOwned, ParseError};
use crate::run_in_pool;

// ---------------------------------------------------------------------------
// Streaming batch reader + Rayon parallel decode
// ---------------------------------------------------------------------------

struct RawAccum {
    offsets: Vec<i64>,
    mz: Vec<f64>,
    intensity_f64: Vec<f64>,
    intensity_f32: Vec<f32>,
    source_scan_index: Vec<i32>,
    scan_number: Vec<i64>,
    rt_sec: Vec<f64>,
    faims_cv: Vec<f64>,
}

struct DetAccum {
    offsets: Vec<i64>,
    mz: Vec<f64>,
    intensity: Vec<f64>,
    im: Vec<f64>,
    any_im: bool,
    has_im: Vec<bool>,
    scan_index: Vec<i32>,
    scan_number: Vec<i64>,
    rt_sec: Vec<f64>,
    faims_cv: Vec<f64>,
    all_det_equals_raw: bool,
}

struct Ms1RowAccum {
    scan_index: Vec<i32>,
    scan_number: Vec<i64>,
    rt_sec: Vec<f64>,
    total_intensity: Vec<f64>,
    faims_cv: Vec<f64>,
}

struct IngestOutput {
    raw: Option<RawAccum>,
    det: DetAccum,
    ms1_rows: Ms1RowAccum,
    ms2_events: Vec<(ParsedMs2Event, Option<usize>)>, // (event, preceding_ms1)
    ms1_by_native_id: HashMap<String, usize>,
    source_count: usize,
    skipped: usize,
    scan_id_mismatch: Option<(i64, i64)>,
}

fn is_gzip_file(path: &Path) -> Result<bool, std::io::Error> {
    if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
        if name.to_ascii_lowercase().ends_with(".gz") {
            return Ok(true);
        }
    }
    let mut f = File::open(path)?;
    let mut magic = [0u8; 2];
    let n = f.read(&mut magic)?;
    Ok(n == 2 && magic == [0x1f, 0x8b])
}

fn stream_and_parse_mzml(
    path: &Path,
    collect_ms1: bool,
    collect_ms2: bool,
    collect_raw_ms1: bool,
    min_intensity: f64,
    min_mz: f64,
    max_mz: f64,
    rt_min_sec: Option<f64>,
    rt_max_sec: Option<f64>,
    input_rt_unit: &str,
    raw_ms1_intensity_float32: bool,
    workers: usize,
) -> Result<IngestOutput, ParseError> {
    let gzipped = is_gzip_file(path)
        .map_err(|e| ParseError::Invalid(format!("Failed to open {}: {e}", path.display())))?;
    let file = File::open(path)
        .map_err(|e| ParseError::Invalid(format!("Failed to open {}: {e}", path.display())))?;
    let mut reader: Box<dyn Read + Send> = if gzipped {
        Box::new(MultiGzDecoder::new(BufReader::with_capacity(
            256 * 1024,
            file,
        )))
    } else {
        Box::new(BufReader::with_capacity(256 * 1024, file))
    };

    let cfg = ParseConfig {
        collect_ms2,
        collect_raw_ms1,
        min_intensity,
        min_mz,
        max_mz,
        rt_bounded: rt_min_sec.is_some() || rt_max_sec.is_some(),
        rt_min: rt_min_sec.unwrap_or(f64::NEG_INFINITY),
        rt_max: rt_max_sec.unwrap_or(f64::INFINITY),
        input_rt_unit,
    };

    run_in_pool(workers, || -> Result<IngestOutput, ParseError> {
        let spec_open_finder = memmem::Finder::new(b"<spectrum");
        let spec_close_finder = memmem::Finder::new(b"</spectrum>");
        let mut raw_acc = if collect_raw_ms1 {
            Some(RawAccum {
                offsets: vec![0i64],
                mz: Vec::new(),
                intensity_f64: Vec::new(),
                intensity_f32: Vec::new(),
                source_scan_index: Vec::new(),
                scan_number: Vec::new(),
                rt_sec: Vec::new(),
                faims_cv: Vec::new(),
            })
        } else {
            None
        };
        let mut det_acc = DetAccum {
            offsets: vec![0i64],
            mz: Vec::new(),
            intensity: Vec::new(),
            im: Vec::new(),
            any_im: false,
            has_im: Vec::new(),
            scan_index: Vec::new(),
            scan_number: Vec::new(),
            rt_sec: Vec::new(),
            faims_cv: Vec::new(),
            all_det_equals_raw: collect_raw_ms1 && !raw_ms1_intensity_float32,
        };
        let mut ms1_rows = Ms1RowAccum {
            scan_index: Vec::new(),
            scan_number: Vec::new(),
            rt_sec: Vec::new(),
            total_intensity: Vec::new(),
            faims_cv: Vec::new(),
        };
        let mut ms2_events: Vec<(ParsedMs2Event, Option<usize>)> = Vec::new();
        let mut ms1_by_native_id: HashMap<String, usize> = HashMap::new();
        let mut ms1_scan_ids: HashSet<i64> = HashSet::new();
        let mut source_count = 0usize;
        let mut skipped = 0usize;
        let mut preceding_ms1: Option<usize> = None;
        let mut scan_id_mismatch: Option<(i64, i64)> = None;

        let mut param_groups: HashMap<String, Vec<CvParamOwned>> = HashMap::new();
        let mut header_parsed = false;

        let mut read_buf = vec![0u8; 512 * 1024];
        let mut pending: Vec<u8> = Vec::with_capacity(4 * 1024 * 1024);
        let mut batch_bytes: Vec<u8> = Vec::with_capacity(16 * 1024 * 1024);
        let mut batch_ranges: Vec<(usize, usize, usize)> = Vec::with_capacity(512);
        let mut next_spectrum_index = 0usize;
        let batch_max_spectra = (workers.max(1) * 24).clamp(128, 1024);
        let batch_max_bytes = 16 * 1024 * 1024usize;

        let mut flush_batch = |batch_bytes: &mut Vec<u8>,
                               batch_ranges: &mut Vec<(usize, usize, usize)>,
                               pg: &HashMap<String, Vec<CvParamOwned>>|
         -> Result<(), ParseError> {
            if batch_ranges.is_empty() {
                return Ok(());
            }
            let parsed_results: Result<Vec<ParsedSpectrum>, ParseError> = batch_ranges
                .par_iter()
                .map(|&(s, e, spec_idx)| {
                    parse_spectrum_chunk(&batch_bytes[s..e], spec_idx, pg, cfg)
                })
                .collect();
            let parsed = parsed_results?;

            for item in parsed {
                match item {
                    ParsedSpectrum::Other => {}
                    ParsedSpectrum::Ms2(events) => {
                        for ev in events {
                            ms2_events.push((ev, preceding_ms1));
                        }
                    }
                    ParsedSpectrum::Ms1(ms1) => {
                        let fallback_index = source_count;
                        source_count += 1;
                        preceding_ms1 = Some(fallback_index);
                        if let Some(ref nid) = ms1.native_id {
                            ms1_by_native_id.insert(nid.clone(), fallback_index);
                        }
                        let break_det_alias = |det_acc: &mut DetAccum, raw_acc: &Option<RawAccum>| {
                            if det_acc.all_det_equals_raw {
                                if let Some(ref raw) = raw_acc {
                                    let existing_pts = *det_acc.offsets.last().unwrap() as usize;
                                    det_acc.mz.extend_from_slice(&raw.mz[..existing_pts]);
                                    det_acc
                                        .intensity
                                        .extend_from_slice(&raw.intensity_f64[..existing_pts]);
                                }
                                det_acc.all_det_equals_raw = false;
                            }
                        };

                        if !ms1.in_rt_window && raw_acc.is_none() {
                            break_det_alias(&mut det_acc, &raw_acc);
                            continue;
                        }
                        let scan_from_index = ms1.index_attr.map(|v| v + 1);
                        let scan_number = if let Some(s_id) = ms1.native_scan_number {
                            if let Some(s_idx) = scan_from_index {
                                if s_id != s_idx && scan_id_mismatch.is_none() {
                                    scan_id_mismatch = Some((s_id, s_idx));
                                }
                            }
                            s_id
                        } else if let Some(s_idx) = scan_from_index {
                            s_idx
                        } else {
                            (fallback_index as i64) + 1
                        };

                        if let Some(ref mut raw) = raw_acc {
                            raw.mz.extend_from_slice(&ms1.raw_mz);
                            if raw_ms1_intensity_float32 {
                                raw.intensity_f32
                                    .extend(ms1.raw_intensity.iter().map(|&v| v as f32));
                            } else {
                                raw.intensity_f64.extend_from_slice(&ms1.raw_intensity);
                            }
                            raw.offsets.push(raw.mz.len() as i64);
                            raw.source_scan_index.push(fallback_index as i32);
                            raw.scan_number.push(scan_number);
                            raw.rt_sec.push(ms1.rt_sec);
                            raw.faims_cv.push(ms1.faims_cv.unwrap_or(f64::NAN));
                        }

                        if !ms1.in_rt_window {
                            break_det_alias(&mut det_acc, &raw_acc);
                            continue;
                        }

                        if collect_ms1 {
                            if !ms1_scan_ids.insert(scan_number) {
                                return Err(ParseError::Invalid(format!(
                                    "Duplicate canonical MS1 scan_id {scan_number}"
                                )));
                            }
                        }
                        if collect_ms1 || collect_ms2 {
                            ms1_rows.scan_index.push(fallback_index as i32);
                            ms1_rows.scan_number.push(scan_number);
                            ms1_rows.rt_sec.push(ms1.rt_sec);
                            ms1_rows.total_intensity.push(ms1.total_intensity);
                            ms1_rows.faims_cv.push(ms1.faims_cv.unwrap_or(f64::NAN));
                        }

                        let det_len = if ms1.det_equals_raw {
                            ms1.raw_mz.len()
                        } else {
                            ms1.det_mz.len()
                        };
                        if det_len == 0 {
                            skipped += 1;
                            break_det_alias(&mut det_acc, &raw_acc);
                            continue;
                        }

                        if !ms1.det_equals_raw {
                            break_det_alias(&mut det_acc, &raw_acc);
                            det_acc.mz.extend_from_slice(&ms1.det_mz);
                            det_acc.intensity.extend_from_slice(&ms1.det_intensity);
                        } else if !det_acc.all_det_equals_raw {
                            det_acc.mz.extend_from_slice(&ms1.raw_mz);
                            det_acc.intensity.extend_from_slice(&ms1.raw_intensity);
                        }

                        if let Some(ref im_vals) = ms1.det_im {
                            if !det_acc.any_im {
                                // Backfill zeros for any earlier scans that lacked IM
                                let prev_points = *det_acc.offsets.last().unwrap() as usize;
                                det_acc.im.resize(prev_points, 0.0);
                                det_acc.any_im = true;
                            }
                            det_acc.im.extend_from_slice(im_vals);
                            det_acc.has_im.push(true);
                        } else {
                            if det_acc.any_im {
                                det_acc.im.resize(det_acc.im.len() + det_len, 0.0);
                            }
                            det_acc.has_im.push(false);
                        }

                        let new_off = *det_acc.offsets.last().unwrap() + det_len as i64;
                        det_acc.offsets.push(new_off);
                        det_acc.scan_index.push(fallback_index as i32);
                        det_acc.scan_number.push(scan_number);
                        det_acc.rt_sec.push(ms1.rt_sec);
                        det_acc.faims_cv.push(ms1.faims_cv.unwrap_or(f64::NAN));
                    }
                }
            }

            batch_bytes.clear();
            batch_ranges.clear();
            Ok(())
        };

        let mut eof = false;
        while !eof {
            let n = reader
                .read(&mut read_buf)
                .map_err(|e| ParseError::Invalid(format!("I/O error reading mzML: {e}")))?;
            if n == 0 {
                eof = true;
            } else {
                pending.extend_from_slice(&read_buf[..n]);
            }

            let mut cursor = 0usize;
            loop {
                let Some(rel_open) = spec_open_finder.find(&pending[cursor..]) else {
                    break;
                };
                let open_pos = cursor + rel_open;
                let after_kw = open_pos + b"<spectrum".len();
                if after_kw >= pending.len() {
                    // Need more bytes to distinguish `<spectrum ` from `<spectrumList`
                    cursor = open_pos;
                    break;
                }
                let next_ch = pending[after_kw];
                if next_ch != b'>' && next_ch != b'/' && !next_ch.is_ascii_whitespace() {
                    // E.g. <spectrumList or <spectrumDescription
                    cursor = after_kw;
                    continue;
                }

                if !header_parsed {
                    param_groups = parse_referenceable_param_groups(&pending[..open_pos]);
                    header_parsed = true;
                }

                // Check if self-closing or closed by </spectrum>
                let Some(gt_rel) = memchr::memchr(b'>', &pending[after_kw..]) else {
                    cursor = open_pos;
                    break;
                };
                let open_end = after_kw + gt_rel;
                let spec_end = if pending[open_end - 1] == b'/' {
                    open_end + 1
                } else {
                    let Some(close_rel) = spec_close_finder.find(&pending[open_end + 1..]) else {
                        cursor = open_pos;
                        break;
                    };
                    open_end + 1 + close_rel + b"</spectrum>".len()
                };

                let dst_start = batch_bytes.len();
                batch_bytes.extend_from_slice(&pending[open_pos..spec_end]);
                batch_ranges.push((dst_start, batch_bytes.len(), next_spectrum_index));
                next_spectrum_index += 1;
                cursor = spec_end;

                if batch_ranges.len() >= batch_max_spectra || batch_bytes.len() >= batch_max_bytes {
                    flush_batch(&mut batch_bytes, &mut batch_ranges, &param_groups)?;
                }
            }

            if cursor > 0 {
                pending.drain(..cursor);
            } else if !header_parsed && pending.len() > 2 * 1024 * 1024 {
                // Keep scanning until first <spectrum> if header is huge, avoid unbounded retention
                // only after header is parsed.
            } else if header_parsed && pending.len() > 64 && spec_open_finder.find(&pending).is_none()
            {
                // Keep only last 16 bytes in case `<spectrum` straddles chunk boundary.
                let keep_from = pending.len() - 16;
                pending.drain(..keep_from);
            }
        }

        flush_batch(&mut batch_bytes, &mut batch_ranges, &param_groups)?;

        Ok(IngestOutput {
            raw: raw_acc,
            det: det_acc,
            ms1_rows,
            ms2_events,
            ms1_by_native_id,
            source_count,
            skipped,
            scan_id_mismatch,
        })
    })
    .map_err(|e| ParseError::Invalid(e.to_string()))?
}

// ---------------------------------------------------------------------------
// PyO3 entry points
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (
    path,
    run_id,
    collect_ms1,
    collect_ms2,
    collect_raw_ms1,
    min_intensity,
    min_mz,
    max_mz,
    rt_min_sec=None,
    rt_max_sec=None,
    input_rt_unit="seconds",
    raw_ms1_intensity_float32=false,
    workers=1
))]
#[allow(clippy::too_many_arguments)]
pub fn ingest_mzml_native<'py>(
    py: Python<'py>,
    path: &str,
    run_id: &str,
    collect_ms1: bool,
    collect_ms2: bool,
    collect_raw_ms1: bool,
    min_intensity: f64,
    min_mz: f64,
    max_mz: f64,
    rt_min_sec: Option<f64>,
    rt_max_sec: Option<f64>,
    input_rt_unit: &str,
    raw_ms1_intensity_float32: bool,
    workers: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let path_owned = Path::new(path).to_path_buf();
    let unit_owned = input_rt_unit.to_owned();

    let out = py
        .detach(move || {
            stream_and_parse_mzml(
                &path_owned,
                collect_ms1,
                collect_ms2,
                collect_raw_ms1,
                min_intensity,
                min_mz,
                max_mz,
                rt_min_sec,
                rt_max_sec,
                &unit_owned,
                raw_ms1_intensity_float32,
                workers,
            )
        })
        .map_err(|err| match err {
            ParseError::Unsupported(msg) => PyNotImplementedError::new_err(msg),
            ParseError::Invalid(msg) => PyValueError::new_err(msg),
        })?;

    let result = PyDict::new(py);
    result.set_item("source_count", out.source_count)?;
    result.set_item("skipped", out.skipped)?;
    if let Some((s_id, s_idx)) = out.scan_id_mismatch {
        result.set_item("scan_id_mismatch", (s_id, s_idx))?;
    } else {
        result.set_item("scan_id_mismatch", py.None())?;
    }

    // Raw MS1 store arrays
    let raw_mz_py: Option<Bound<'py, PyArray1<f64>>>;
    let raw_int_f64_py: Option<Bound<'py, PyArray1<f64>>>;
    if let Some(raw) = out.raw {
        let raw_dict = PyDict::new(py);
        raw_dict.set_item("offsets", PyArray1::from_vec(py, raw.offsets))?;
        let mz_arr = PyArray1::from_vec(py, raw.mz);
        raw_dict.set_item("mz", &mz_arr)?;
        raw_mz_py = Some(mz_arr);
        if raw_ms1_intensity_float32 {
            raw_dict.set_item("intensity", PyArray1::from_vec(py, raw.intensity_f32))?;
            raw_int_f64_py = None;
        } else {
            let int_arr = PyArray1::from_vec(py, raw.intensity_f64);
            raw_dict.set_item("intensity", &int_arr)?;
            raw_int_f64_py = Some(int_arr);
        }
        raw_dict.set_item(
            "source_scan_index",
            PyArray1::from_vec(py, raw.source_scan_index),
        )?;
        raw_dict.set_item("scan_number", PyArray1::from_vec(py, raw.scan_number))?;
        raw_dict.set_item("rt_sec", PyArray1::from_vec(py, raw.rt_sec))?;
        raw_dict.set_item("faims_cv", PyArray1::from_vec(py, raw.faims_cv))?;
        result.set_item("raw", raw_dict)?;
    } else {
        raw_mz_py = None;
        raw_int_f64_py = None;
        result.set_item("raw", py.None())?;
    }

    // Detector MS1 CSR arrays (reusing raw arrays zero-copy when identical!)
    let det_dict = PyDict::new(py);
    det_dict.set_item("offsets", PyArray1::from_vec(py, out.det.offsets))?;
    if out.det.all_det_equals_raw {
        if let (Some(rmz), Some(rint)) = (raw_mz_py, raw_int_f64_py) {
            det_dict.set_item("mz", rmz)?;
            det_dict.set_item("intensity", rint)?;
        } else {
            det_dict.set_item("mz", PyArray1::from_vec(py, out.det.mz))?;
            det_dict.set_item("intensity", PyArray1::from_vec(py, out.det.intensity))?;
        }
    } else {
        det_dict.set_item("mz", PyArray1::from_vec(py, out.det.mz))?;
        det_dict.set_item("intensity", PyArray1::from_vec(py, out.det.intensity))?;
    }
    if out.det.any_im {
        det_dict.set_item("im", PyArray1::from_vec(py, out.det.im))?;
    } else {
        det_dict.set_item("im", py.None())?;
    }
    det_dict.set_item("has_im", PyArray1::from_vec(py, out.det.has_im))?;
    det_dict.set_item("scan_index", PyArray1::from_vec(py, out.det.scan_index))?;
    det_dict.set_item("scan_number", PyArray1::from_vec(py, out.det.scan_number))?;
    det_dict.set_item("rt_sec", PyArray1::from_vec(py, out.det.rt_sec))?;
    det_dict.set_item("faims_cv", PyArray1::from_vec(py, out.det.faims_cv))?;
    result.set_item("det", det_dict)?;

    // MS1 metadata rows
    let ms1_dict = PyDict::new(py);
    ms1_dict.set_item("scan_index", PyArray1::from_vec(py, out.ms1_rows.scan_index))?;
    ms1_dict.set_item(
        "scan_number",
        PyArray1::from_vec(py, out.ms1_rows.scan_number),
    )?;
    ms1_dict.set_item("rt_sec", PyArray1::from_vec(py, out.ms1_rows.rt_sec))?;
    ms1_dict.set_item(
        "total_intensity",
        PyArray1::from_vec(py, out.ms1_rows.total_intensity),
    )?;
    ms1_dict.set_item("faims_cv", PyArray1::from_vec(py, out.ms1_rows.faims_cv))?;
    result.set_item("ms1", ms1_dict)?;

    // MS2 rows resolved against ms1_by_native_id + optional RT filter
    if collect_ms2 {
        const FLAG_UNRESOLVED_SPECTRUM_REF: u16 = 4;
        const FLAG_MISSING_PRECURSOR_MS1: u16 = 8;
        let rt_bounded = rt_min_sec.is_some() || rt_max_sec.is_some();
        let rt_min = rt_min_sec.unwrap_or(f64::NEG_INFINITY);
        let rt_max = rt_max_sec.unwrap_or(f64::INFINITY);

        let ms2_list = PyList::empty(py);
        let run_id_py = run_id.into_pyobject(py)?;
        let mut cur_spec_index: Option<usize> = None;
        let mut ms2_index: usize = 0;

        for (event_id, (ev, preceding_ms1)) in out.ms2_events.into_iter().enumerate() {
            match cur_spec_index {
                None => {
                    cur_spec_index = Some(ev.spectrum_index);
                    ms2_index = 0;
                }
                Some(prev) if prev != ev.spectrum_index => {
                    cur_spec_index = Some(ev.spectrum_index);
                    ms2_index += 1;
                }
                _ => {}
            }

            let mut flags = ev.metadata_flags;
            let (precursor_ms1_index, precursor_resolution): (Option<usize>, Option<&'static str>) =
                if let Some(ref sref) = ev.spectrum_ref {
                    if let Some(&exact_idx) = out.ms1_by_native_id.get(sref) {
                        (Some(exact_idx), Some("spectrum_ref"))
                    } else {
                        flags |= FLAG_UNRESOLVED_SPECTRUM_REF;
                        if let Some(prev_idx) = preceding_ms1 {
                            (Some(prev_idx), Some("preceding_ms1"))
                        } else {
                            flags |= FLAG_MISSING_PRECURSOR_MS1;
                            (None, None)
                        }
                    }
                } else if let Some(prev_idx) = preceding_ms1 {
                    (Some(prev_idx), Some("preceding_ms1"))
                } else {
                    flags |= FLAG_MISSING_PRECURSOR_MS1;
                    (None, None)
                };

            if rt_bounded {
                match ev.rt_sec {
                    Some(rt) if rt >= rt_min && rt <= rt_max => {}
                    _ => continue,
                }
            }

            let row = PyDict::new(py);
            row.set_item("run_id", &run_id_py)?;
            row.set_item("ms2_event_id", event_id)?;
            row.set_item("ms2_index", ms2_index)?;
            row.set_item("spectrum_index", ev.spectrum_index)?;
            row.set_item("native_id", ev.native_id)?;
            row.set_item("native_scan_number", ev.native_scan_number)?;
            row.set_item("rt_sec", ev.rt_sec)?;
            row.set_item("precursor_ms1_index", precursor_ms1_index)?;
            row.set_item("precursor_resolution", precursor_resolution)?;
            row.set_item("selected_ion_mz", ev.selected_ion_mz)?;
            row.set_item("isolation_target_mz", ev.isolation_target_mz)?;
            row.set_item("isolation_lower_offset", ev.isolation_lower_offset)?;
            row.set_item("isolation_upper_offset", ev.isolation_upper_offset)?;
            row.set_item("precursor_mz", ev.precursor_mz)?;
            row.set_item("precursor_mz_source", ev.precursor_mz_source)?;
            row.set_item("charge", ev.charge)?;
            row.set_item("selected_ion_intensity", ev.selected_ion_intensity)?;
            row.set_item("faims_cv", ev.faims_cv)?;
            row.set_item("ion_mobility", ev.ion_mobility)?;
            row.set_item("metadata_flags", flags)?;
            ms2_list.append(row)?;
        }
        result.set_item("ms2_rows", ms2_list)?;
    } else {
        result.set_item("ms2_rows", PyList::empty(py))?;
    }

    Ok(result)
}


#[pyfunction]
#[pyo3(signature = (offsets, mz, intensity, local_indices, target_mzs, ppm))]
pub fn extract_traces_values_native<'py>(
    py: Python<'py>,
    offsets: numpy::PyReadonlyArray1<'py, i64>,
    mz: numpy::PyReadonlyArray1<'py, f64>,
    intensity: &Bound<'py, PyAny>,
    local_indices: numpy::PyReadonlyArray1<'py, i64>,
    target_mzs: numpy::PyReadonlyArray1<'py, f64>,
    ppm: f64,
) -> PyResult<Bound<'py, PyTuple>> {
    let offsets_s = offsets.as_slice()?;
    let mz_s = mz.as_slice()?;
    let local_s = local_indices.as_slice()?;
    let targets_s = target_mzs.as_slice()?;
    let scan_count = local_s.len();
    let target_count = targets_s.len();

    let mut values = vec![0.0f64; target_count * scan_count];
    let mut observed = vec![f64::NAN; target_count * scan_count];

    if let Ok(int64) = intensity.extract::<numpy::PyReadonlyArray1<'py, f64>>() {
        let int_s = int64.as_slice()?;
        py.detach(|| {
            for (out_idx, &local_idx) in local_s.iter().enumerate() {
                let start = offsets_s[local_idx as usize] as usize;
                let scan_end = offsets_s[local_idx as usize + 1] as usize;
                let scan_mz = &mz_s[start..scan_end];
                let scan_int = &int_s[start..scan_end];
                for (t_idx, &target_mz) in targets_s.iter().enumerate() {
                    let tol = target_mz * ppm * 1e-6;
                    let lower = target_mz - tol;
                    let upper = target_mz + tol;
                    let lo = scan_mz.partition_point(|&x| x < lower);
                    let hi = lo + scan_mz[lo..].partition_point(|&x| x <= upper);
                    let mut total = 0.0f64;
                    let mut weighted = 0.0f64;
                    for p in lo..hi {
                        let v = scan_int[p];
                        if v > 0.0 {
                            total += v;
                            weighted += scan_mz[p] * v;
                        }
                    }
                    let flat = t_idx * scan_count + out_idx;
                    values[flat] = total;
                    observed[flat] = if total > 0.0 {
                        weighted / total
                    } else {
                        f64::NAN
                    };
                }
            }
        });
    } else if let Ok(int32) = intensity.extract::<numpy::PyReadonlyArray1<'py, f32>>() {
        let int_s = int32.as_slice()?;
        py.detach(|| {
            for (out_idx, &local_idx) in local_s.iter().enumerate() {
                let start = offsets_s[local_idx as usize] as usize;
                let scan_end = offsets_s[local_idx as usize + 1] as usize;
                let scan_mz = &mz_s[start..scan_end];
                let scan_int = &int_s[start..scan_end];
                for (t_idx, &target_mz) in targets_s.iter().enumerate() {
                    let tol = target_mz * ppm * 1e-6;
                    let lower = target_mz - tol;
                    let upper = target_mz + tol;
                    let lo = scan_mz.partition_point(|&x| x < lower);
                    let hi = lo + scan_mz[lo..].partition_point(|&x| x <= upper);
                    let mut total = 0.0f64;
                    let mut weighted = 0.0f64;
                    for p in lo..hi {
                        let v = scan_int[p] as f64;
                        if v > 0.0 {
                            total += v;
                            weighted += scan_mz[p] * v;
                        }
                    }
                    let flat = t_idx * scan_count + out_idx;
                    values[flat] = total;
                    observed[flat] = if total > 0.0 {
                        weighted / total
                    } else {
                        f64::NAN
                    };
                }
            }
        });
    } else {
        return Err(PyRuntimeError::new_err(
            "intensity array must be float64 or float32",
        ));
    }

    let val_arr = numpy::PyArray2::from_vec2(
        py,
        &(0..target_count)
            .map(|t| values[t * scan_count..(t + 1) * scan_count].to_vec())
            .collect::<Vec<_>>(),
    )?;
    let obs_arr = numpy::PyArray2::from_vec2(
        py,
        &(0..target_count)
            .map(|t| observed[t * scan_count..(t + 1) * scan_count].to_vec())
            .collect::<Vec<_>>(),
    )?;
    PyTuple::new(py, [val_arr.into_any(), obs_arr.into_any()])
}
