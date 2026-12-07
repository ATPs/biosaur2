use std::collections::HashMap;

use memchr::memmem;

use crate::mzml_xml::{
    classify_binary_cv, convert_rt_seconds, decode_binary_array, extract_scan_number_str,
    get_attr, parse_finite_f64_bytes, parse_nullable_i16_bytes, unescape_xml, ArrayKind,
    Compression, CvParamOwned, NumType, ParseError,
};

pub(crate) struct ParsedMs2Event {
    pub(crate) spectrum_index: usize,
    pub(crate) native_id: Option<String>,
    pub(crate) native_scan_number: Option<i64>,
    pub(crate) rt_sec: Option<f64>,
    pub(crate) selected_ion_mz: Option<f64>,
    pub(crate) isolation_target_mz: Option<f64>,
    pub(crate) isolation_lower_offset: Option<f64>,
    pub(crate) isolation_upper_offset: Option<f64>,
    pub(crate) precursor_mz: Option<f64>,
    pub(crate) precursor_mz_source: Option<&'static str>,
    pub(crate) charge: Option<i16>,
    pub(crate) selected_ion_intensity: Option<f64>,
    pub(crate) faims_cv: Option<f64>,
    pub(crate) ion_mobility: Option<f64>,
    pub(crate) metadata_flags: u16,
    pub(crate) spectrum_ref: Option<String>,
}

pub(crate) struct ParsedMs1 {
    pub(crate) native_id: Option<String>,
    pub(crate) native_scan_number: Option<i64>,
    pub(crate) index_attr: Option<i64>,
    pub(crate) rt_sec: f64,
    pub(crate) in_rt_window: bool,
    pub(crate) faims_cv: Option<f64>,
    pub(crate) total_intensity: f64,
    // Sorted raw finite arrays (populated if collect_raw_ms1)
    pub(crate) raw_mz: Vec<f64>,
    pub(crate) raw_intensity: Vec<f64>,
    // Filtered & sorted detector arrays (populated if in_rt_window)
    pub(crate) det_mz: Vec<f64>,
    pub(crate) det_intensity: Vec<f64>,
    pub(crate) det_im: Option<Vec<f64>>,
    pub(crate) det_equals_raw: bool,
}

pub(crate) enum ParsedSpectrum {
    Ms1(ParsedMs1),
    Ms2(Vec<ParsedMs2Event>),
    Other,
}

#[derive(Clone, Copy)]
pub(crate) struct ParseConfig<'a> {
    pub(crate) collect_ms2: bool,
    pub(crate) collect_raw_ms1: bool,
    pub(crate) min_intensity: f64,
    pub(crate) min_mz: f64,
    pub(crate) max_mz: f64,
    pub(crate) rt_bounded: bool,
    pub(crate) rt_min: f64,
    pub(crate) rt_max: f64,
    pub(crate) input_rt_unit: &'a str,
}

pub(crate) fn parse_spectrum_chunk(
    chunk: &[u8],
    spectrum_index: usize,
    param_groups: &HashMap<String, Vec<CvParamOwned>>,
    cfg: ParseConfig<'_>,
) -> Result<ParsedSpectrum, ParseError> {
    // 1. Parse opening <spectrum ...> tag
    let Some(first_gt) = memchr::memchr(b'>', chunk) else {
        return Err(ParseError::Invalid("Malformed <spectrum> tag".to_owned()));
    };
    let open_attrs = &chunk[b"<spectrum".len()..first_gt];
    let native_id = get_attr(open_attrs, b"id").map(unescape_xml);
    let index_attr = get_attr(open_attrs, b"index")
        .and_then(|b| std::str::from_utf8(b).ok())
        .and_then(|s| s.trim().parse::<i64>().ok());
    let native_scan_number = native_id.as_deref().and_then(extract_scan_number_str);

    // 2. Locate section boundaries inside <spectrum>
    let body = &chunk[first_gt + 1..];
    let scan_list_start = memmem::find(body, b"<scanList");
    let precursor_list_start = memmem::find(body, b"<precursorList");
    let binary_list_start = memmem::find(body, b"<binaryDataArrayList");

    let top_end = [scan_list_start, precursor_list_start, binary_list_start]
        .into_iter()
        .flatten()
        .min()
        .unwrap_or(body.len());

    // Parse top-level cvParams (and referenceableParamGroupRef)
    let mut ms_level: Option<i32> = None;
    let mut total_ion_current: Option<f64> = None;
    let mut spec_faims_cv: Option<f64> = None;
    let mut spec_im: Option<f64> = None;

    let mut apply_top_cv = |acc: &[u8], name: &[u8], val: &[u8]| {
        if acc == b"MS:1000511" || name == b"ms level" {
            if let Ok(s) = std::str::from_utf8(val) {
                if let Ok(lvl) = s.trim().parse::<i32>() {
                    ms_level = Some(lvl);
                }
            }
        } else if acc == b"MS:1000285" || name == b"total ion current" {
            total_ion_current = parse_finite_f64_bytes(val, false);
        } else if acc == b"MS:1001581" || name == b"FAIMS compensation voltage" {
            spec_faims_cv = parse_finite_f64_bytes(val, false);
        } else if acc == b"MS:1002815" || name == b"inverse reduced ion mobility" {
            spec_im = parse_finite_f64_bytes(val, false);
        }
    };

    let top_slice = &body[..top_end];
    let mut pos = 0usize;
    while let Some(rel) = memchr::memchr(b'<', &top_slice[pos..]) {
        let tstart = pos + rel + 1;
        let Some(gt_rel) = memchr::memchr(b'>', &top_slice[tstart..]) else {
            break;
        };
        let tag = &top_slice[tstart..tstart + gt_rel];
        pos = tstart + gt_rel + 1;
        if tag.starts_with(b"cvParam") && tag.len() > 7 && tag[7].is_ascii_whitespace() {
            let attrs = &tag[7..];
            let acc = get_attr(attrs, b"accession").unwrap_or(b"");
            let name = get_attr(attrs, b"name").unwrap_or(b"");
            let val = get_attr(attrs, b"value").unwrap_or(b"");
            apply_top_cv(acc, name, val);
        } else if tag.starts_with(b"referenceableParamGroupRef")
            && tag.len() > 26
            && tag[26].is_ascii_whitespace()
        {
            if let Some(ref_bytes) = get_attr(&tag[26..], b"ref") {
                let ref_id = unescape_xml(ref_bytes);
                if let Some(params) = param_groups.get(&ref_id) {
                    for p in params {
                        apply_top_cv(
                            p.accession.as_bytes(),
                            p.name.as_bytes(),
                            p.value.as_bytes(),
                        );
                    }
                }
            }
        }
    }

    let level = match ms_level {
        Some(l) => l,
        None => return Ok(ParsedSpectrum::Other),
    };

    if level != 1 && !(level == 2 && cfg.collect_ms2) {
        return Ok(ParsedSpectrum::Other);
    }

    // 3. Parse first <scan> inside <scanList>
    let mut rt_sec: Option<f64> = None;
    let mut scan_faims_cv: Option<f64> = None;
    let mut scan_im: Option<f64> = None;

    if let Some(sl_start) = scan_list_start {
        let sl_slice = &body[sl_start..];
        let sl_end = memmem::find(sl_slice, b"</scanList>").unwrap_or(sl_slice.len());
        let sl_body = &sl_slice[..sl_end];
        // Find first <scan ...> (not <scanList or <scanWindow...)
        let mut s_pos = 0usize;
        while let Some(rel) = memmem::find(&sl_body[s_pos..], b"<scan") {
            let cand = s_pos + rel + 5;
            if cand < sl_body.len()
                && (sl_body[cand] == b'>' || sl_body[cand].is_ascii_whitespace())
            {
                let Some(s_gt) = memchr::memchr(b'>', &sl_body[cand..]) else {
                    break;
                };
                let scan_body_start = cand + s_gt + 1;
                let scan_body_end = memmem::find(&sl_body[scan_body_start..], b"</scan>")
                    .map(|r| scan_body_start + r)
                    .unwrap_or(sl_body.len());
                // Exclude nested <scanWindowList> if present
                let scan_direct_end =
                    memmem::find(&sl_body[scan_body_start..scan_body_end], b"<scanWindowList")
                        .map(|r| scan_body_start + r)
                        .unwrap_or(scan_body_end);
                let scan_direct = &sl_body[scan_body_start..scan_direct_end];

                let mut cpos = 0usize;
                while let Some(crel) = memmem::find(&scan_direct[cpos..], b"<cvParam") {
                    let cstart = cpos + crel + 8;
                    let Some(cgt) = memchr::memchr(b'>', &scan_direct[cstart..]) else {
                        break;
                    };
                    let attrs = &scan_direct[cstart..cstart + cgt];
                    cpos = cstart + cgt + 1;
                    let acc = get_attr(attrs, b"accession").unwrap_or(b"");
                    let name = get_attr(attrs, b"name").unwrap_or(b"");
                    let val = get_attr(attrs, b"value").unwrap_or(b"");
                    if acc == b"MS:1000016" || name == b"scan start time" {
                        let unit_acc = get_attr(attrs, b"unitAccession");
                        let unit_name = get_attr(attrs, b"unitName");
                        rt_sec = Some(convert_rt_seconds(
                            val,
                            unit_acc,
                            unit_name,
                            cfg.input_rt_unit,
                        )?);
                    } else if acc == b"MS:1001581" || name == b"FAIMS compensation voltage" {
                        scan_faims_cv = parse_finite_f64_bytes(val, false);
                    } else if acc == b"MS:1002815" || name == b"inverse reduced ion mobility" {
                        scan_im = parse_finite_f64_bytes(val, false);
                    }
                }
                break;
            }
            s_pos = cand;
        }
    }

    // 4. MS2 handling
    if level == 2 {
        let ms2_faims = spec_faims_cv.or(scan_faims_cv);
        let mut events: Vec<ParsedMs2Event> = Vec::new();
        const FLAG_MISSING_PRECURSOR_MZ: u16 = 1;
        const FLAG_MISSING_CHARGE: u16 = 2;

        let make_event = |spec_ref: Option<String>,
                          iso_target: Option<f64>,
                          iso_lo: Option<f64>,
                          iso_hi: Option<f64>,
                          sel_mz: Option<f64>,
                          charge: Option<i16>,
                          sel_int: Option<f64>,
                          sel_im: Option<f64>| {
            let (precursor_mz, precursor_mz_source) = if let Some(m) = sel_mz {
                (Some(m), Some("selected_ion"))
            } else if let Some(m) = iso_target {
                (Some(m), Some("isolation_target"))
            } else {
                (None, None)
            };
            let mut flags = 0u16;
            if precursor_mz.is_none() {
                flags |= FLAG_MISSING_PRECURSOR_MZ;
            }
            if charge.is_none() {
                flags |= FLAG_MISSING_CHARGE;
            }
            ParsedMs2Event {
                spectrum_index,
                native_id: native_id.clone(),
                native_scan_number,
                rt_sec,
                selected_ion_mz: sel_mz,
                isolation_target_mz: iso_target,
                isolation_lower_offset: iso_lo,
                isolation_upper_offset: iso_hi,
                precursor_mz,
                precursor_mz_source,
                charge,
                selected_ion_intensity: sel_int,
                faims_cv: ms2_faims,
                ion_mobility: sel_im.or(scan_im).or(spec_im),
                metadata_flags: flags,
                spectrum_ref: spec_ref,
            }
        };

        if let Some(pl_start) = precursor_list_start {
            let pl_slice = &body[pl_start..];
            let pl_end = memmem::find(pl_slice, b"</precursorList>").unwrap_or(pl_slice.len());
            let pl_body = &pl_slice[..pl_end];

            let mut p_pos = 0usize;
            while let Some(rel) = memmem::find(&pl_body[p_pos..], b"<precursor") {
                let cand = p_pos + rel + 10;
                if cand >= pl_body.len()
                    || (pl_body[cand] != b'>'
                        && !pl_body[cand].is_ascii_whitespace()
                        && pl_body[cand] != b'/')
                {
                    p_pos = cand;
                    continue;
                }
                let Some(p_gt) = memchr::memchr(b'>', &pl_body[cand..]) else {
                    break;
                };
                let p_attrs = &pl_body[cand..cand + p_gt];
                let self_closing = p_attrs.ends_with(b"/");
                let spec_ref = get_attr(p_attrs, b"spectrumRef").map(unescape_xml);

                let p_body_start = cand + p_gt + 1;
                let (p_body, next_pos) = if self_closing {
                    (&[][..], p_body_start)
                } else {
                    let close_rel =
                        memmem::find(&pl_body[p_body_start..], b"</precursor>").unwrap_or(0);
                    (
                        &pl_body[p_body_start..p_body_start + close_rel],
                        p_body_start + close_rel + b"</precursor>".len(),
                    )
                };
                p_pos = next_pos;

                // Parse <isolationWindow>
                let mut iso_target: Option<f64> = None;
                let mut iso_lo: Option<f64> = None;
                let mut iso_hi: Option<f64> = None;
                if let Some(iw_rel) = memmem::find(p_body, b"<isolationWindow") {
                    let iw_slice = &p_body[iw_rel..];
                    let iw_end =
                        memmem::find(iw_slice, b"</isolationWindow>").unwrap_or(iw_slice.len());
                    let iw_body = &iw_slice[..iw_end];
                    let mut ipos = 0usize;
                    while let Some(crel) = memmem::find(&iw_body[ipos..], b"<cvParam") {
                        let cstart = ipos + crel + 8;
                        let Some(cgt) = memchr::memchr(b'>', &iw_body[cstart..]) else {
                            break;
                        };
                        let attrs = &iw_body[cstart..cstart + cgt];
                        ipos = cstart + cgt + 1;
                        let acc = get_attr(attrs, b"accession").unwrap_or(b"");
                        let name = get_attr(attrs, b"name").unwrap_or(b"");
                        let val = get_attr(attrs, b"value").unwrap_or(b"");
                        if acc == b"MS:1000827" || name == b"isolation window target m/z" {
                            iso_target = parse_finite_f64_bytes(val, true);
                        } else if acc == b"MS:1000828"
                            || name == b"isolation window lower offset"
                        {
                            iso_lo = parse_finite_f64_bytes(val, false);
                        } else if acc == b"MS:1000829"
                            || name == b"isolation window upper offset"
                        {
                            iso_hi = parse_finite_f64_bytes(val, false);
                        }
                    }
                }

                // Parse <selectedIonList> -> each <selectedIon>
                let mut found_selected = false;
                if let Some(sil_rel) = memmem::find(p_body, b"<selectedIonList") {
                    let sil_slice = &p_body[sil_rel..];
                    let sil_end =
                        memmem::find(sil_slice, b"</selectedIonList>").unwrap_or(sil_slice.len());
                    let sil_body = &sil_slice[..sil_end];
                    let mut si_pos = 0usize;
                    while let Some(srel) = memmem::find(&sil_body[si_pos..], b"<selectedIon") {
                        let scand = si_pos + srel + 12;
                        if scand >= sil_body.len()
                            || (sil_body[scand] != b'>'
                                && !sil_body[scand].is_ascii_whitespace()
                                && sil_body[scand] != b'/')
                        {
                            si_pos = scand;
                            continue;
                        }
                        let Some(sgt) = memchr::memchr(b'>', &sil_body[scand..]) else {
                            break;
                        };
                        let s_self_closing = sil_body[scand..scand + sgt].ends_with(b"/");
                        let s_body_start = scand + sgt + 1;
                        let (s_body, s_next) = if s_self_closing {
                            (&[][..], s_body_start)
                        } else {
                            let sclose = memmem::find(&sil_body[s_body_start..], b"</selectedIon>")
                                .unwrap_or(0);
                            (
                                &sil_body[s_body_start..s_body_start + sclose],
                                s_body_start + sclose + b"</selectedIon>".len(),
                            )
                        };
                        si_pos = s_next;
                        found_selected = true;

                        let mut sel_mz: Option<f64> = None;
                        let mut charge_state: Option<i16> = None;
                        let mut possible_charge: Option<i16> = None;
                        let mut sel_int: Option<f64> = None;
                        let mut sel_im: Option<f64> = None;

                        let mut cpos = 0usize;
                        while let Some(crel) = memmem::find(&s_body[cpos..], b"<cvParam") {
                            let cstart = cpos + crel + 8;
                            let Some(cgt) = memchr::memchr(b'>', &s_body[cstart..]) else {
                                break;
                            };
                            let attrs = &s_body[cstart..cstart + cgt];
                            cpos = cstart + cgt + 1;
                            let acc = get_attr(attrs, b"accession").unwrap_or(b"");
                            let name = get_attr(attrs, b"name").unwrap_or(b"");
                            let val = get_attr(attrs, b"value").unwrap_or(b"");
                            if acc == b"MS:1000744" || name == b"selected ion m/z" {
                                sel_mz = parse_finite_f64_bytes(val, true);
                            } else if acc == b"MS:1000041" || name == b"charge state" {
                                charge_state = parse_nullable_i16_bytes(val);
                            } else if acc == b"MS:1000633" || name == b"possible charge state" {
                                possible_charge = parse_nullable_i16_bytes(val);
                            } else if acc == b"MS:1000042" || name == b"peak intensity" {
                                sel_int = parse_finite_f64_bytes(val, false);
                            } else if acc == b"MS:1002815"
                                || name == b"inverse reduced ion mobility"
                            {
                                sel_im = parse_finite_f64_bytes(val, false);
                            }
                        }

                        events.push(make_event(
                            spec_ref.clone(),
                            iso_target,
                            iso_lo,
                            iso_hi,
                            sel_mz,
                            charge_state.or(possible_charge),
                            sel_int,
                            sel_im,
                        ));
                    }
                }
                if !found_selected {
                    events.push(make_event(
                        spec_ref, iso_target, iso_lo, iso_hi, None, None, None, None,
                    ));
                }
            }
        }
        if events.is_empty() {
            events.push(make_event(None, None, None, None, None, None, None, None));
        }
        return Ok(ParsedSpectrum::Ms2(events));
    }

    // 5. MS1 handling
    let rt_val = rt_sec.ok_or_else(|| {
        ParseError::Unsupported("MS1 spectrum missing scan start time".to_owned())
    })?;
    let in_rt_window = !cfg.rt_bounded || (rt_val >= cfg.rt_min && rt_val <= cfg.rt_max);

    if !in_rt_window && !cfg.collect_raw_ms1 {
        return Ok(ParsedSpectrum::Ms1(ParsedMs1 {
            native_id,
            native_scan_number,
            index_attr,
            rt_sec: rt_val,
            in_rt_window: false,
            faims_cv: spec_faims_cv,
            total_intensity: 0.0,
            raw_mz: Vec::new(),
            raw_intensity: Vec::new(),
            det_mz: Vec::new(),
            det_intensity: Vec::new(),
            det_im: None,
            det_equals_raw: false,
        }));
    }

    // Parse <binaryDataArrayList>
    let mut mz_vec: Option<Vec<f64>> = None;
    let mut int_vec: Option<Vec<f64>> = None;
    let mut im_vec: Option<Vec<f64>> = None;

    if let Some(bl_start) = binary_list_start {
        let bl_slice = &body[bl_start..];
        let bl_end = memmem::find(bl_slice, b"</binaryDataArrayList>").unwrap_or(bl_slice.len());
        let bl_body = &bl_slice[..bl_end];

        let mut bpos = 0usize;
        while let Some(rel) = memmem::find(&bl_body[bpos..], b"<binaryDataArray") {
            let bcand = bpos + rel + 16;
            if bcand >= bl_body.len()
                || (bl_body[bcand] != b'>' && !bl_body[bcand].is_ascii_whitespace())
            {
                bpos = bcand;
                continue;
            }
            let Some(bgt) = memchr::memchr(b'>', &bl_body[bcand..]) else {
                break;
            };
            let arr_start = bcand + bgt + 1;
            let Some(arr_end_rel) = memmem::find(&bl_body[arr_start..], b"</binaryDataArray>")
            else {
                break;
            };
            let arr_body = &bl_body[arr_start..arr_start + arr_end_rel];
            bpos = arr_start + arr_end_rel + b"</binaryDataArray>".len();

            let bin_tag_pos = memmem::find(arr_body, b"<binary").unwrap_or(arr_body.len());
            let meta_slice = &arr_body[..bin_tag_pos];

            let mut kind = ArrayKind::Unknown;
            let mut num_type = NumType::Unknown;
            let mut compression = Compression::Unknown;

            let mut mpos = 0usize;
            while let Some(mrel) = memchr::memchr(b'<', &meta_slice[mpos..]) {
                let ts = mpos + mrel + 1;
                let Some(mgt) = memchr::memchr(b'>', &meta_slice[ts..]) else {
                    break;
                };
                let tag = &meta_slice[ts..ts + mgt];
                mpos = ts + mgt + 1;
                if tag.starts_with(b"cvParam") && tag.len() > 7 && tag[7].is_ascii_whitespace() {
                    let attrs = &tag[7..];
                    let acc = get_attr(attrs, b"accession").unwrap_or(b"");
                    let name = get_attr(attrs, b"name").unwrap_or(b"");
                    classify_binary_cv(acc, name, &mut kind, &mut num_type, &mut compression);
                } else if tag.starts_with(b"referenceableParamGroupRef")
                    && tag.len() > 26
                    && tag[26].is_ascii_whitespace()
                {
                    if let Some(ref_bytes) = get_attr(&tag[26..], b"ref") {
                        let ref_id = unescape_xml(ref_bytes);
                        if let Some(params) = param_groups.get(&ref_id) {
                            for p in params {
                                classify_binary_cv(
                                    p.accession.as_bytes(),
                                    p.name.as_bytes(),
                                    &mut kind,
                                    &mut num_type,
                                    &mut compression,
                                );
                            }
                        }
                    }
                }
            }

            if kind == ArrayKind::Other || kind == ArrayKind::Unknown {
                continue;
            }

            // Extract <binary>...</binary> payload
            let b64_slice = if bin_tag_pos < arr_body.len() {
                let after_bin = &arr_body[bin_tag_pos + 7..];
                if let Some(gt_rel) = memchr::memchr(b'>', after_bin) {
                    if after_bin[..gt_rel].ends_with(b"/") {
                        &[][..]
                    } else {
                        let data_start = gt_rel + 1;
                        let data_end = memmem::find(&after_bin[data_start..], b"</binary>")
                            .map(|r| data_start + r)
                            .unwrap_or(after_bin.len());
                        &after_bin[data_start..data_end]
                    }
                } else {
                    &[][..]
                }
            } else {
                &[][..]
            };

            let values = decode_binary_array(b64_slice, num_type, compression)?;
            match kind {
                ArrayKind::Mz => mz_vec = Some(values),
                ArrayKind::Intensity => int_vec = Some(values),
                ArrayKind::MeanInverseReducedIm => im_vec = Some(values),
                _ => {}
            }
        }
    }

    let mz = mz_vec.unwrap_or_default();
    let intensity = int_vec.unwrap_or_default();
    if mz.len() != intensity.len() {
        return Err(ParseError::Invalid(
            "raw MS1 m/z and intensity arrays have different lengths".to_owned(),
        ));
    }
    if let Some(ref im) = im_vec {
        if im.len() != mz.len() {
            return Err(ParseError::Invalid(
                "MS1 ion mobility array length does not match m/z array".to_owned(),
            ));
        }
    }

    let total_intensity = match total_ion_current {
        Some(tic) => tic,
        None => intensity.iter().copied().sum(),
    };

    // Build sorted raw arrays (if requested) and filtered sorted detector arrays (if in_rt_window)
    let mut raw_mz = Vec::new();
    let mut raw_intensity = Vec::new();
    let mut det_mz = Vec::new();
    let mut det_intensity = Vec::new();
    let mut det_im: Option<Vec<f64>> = None;
    let mut det_equals_raw = false;

    // Fast-path check: all finite & non-decreasing m/z?
    let mut all_finite = true;
    let mut is_sorted = true;
    let mut all_pass_det = true;
    let mut prev_mz = f64::NEG_INFINITY;
    for i in 0..mz.len() {
        let m = mz[i];
        let v = intensity[i];
        if !m.is_finite() || !v.is_finite() {
            all_finite = false;
            is_sorted = false;
            all_pass_det = false;
            continue;
        }
        if m < prev_mz {
            is_sorted = false;
        }
        prev_mz = m;
        if !(v >= cfg.min_intensity && m >= cfg.min_mz && m <= cfg.max_mz) {
            all_pass_det = false;
        }
    }

    if cfg.collect_raw_ms1 {
        if all_finite && is_sorted {
            raw_mz = mz;
            raw_intensity = intensity;
            if in_rt_window {
                if all_pass_det && im_vec.is_none() {
                    det_equals_raw = true;
                } else {
                    let mut dm = Vec::with_capacity(raw_mz.len());
                    let mut di = Vec::with_capacity(raw_mz.len());
                    let mut dim = im_vec.as_ref().map(|_| Vec::with_capacity(raw_mz.len()));
                    for i in 0..raw_mz.len() {
                        let m = raw_mz[i];
                        let v = raw_intensity[i];
                        if v >= cfg.min_intensity && m >= cfg.min_mz && m <= cfg.max_mz {
                            dm.push(m);
                            di.push(v);
                            if let (Some(ref im_src), Some(ref mut dim_dst)) = (&im_vec, &mut dim) {
                                dim_dst.push(im_src[i]);
                            }
                        }
                    }
                    det_mz = dm;
                    det_intensity = di;
                    det_im = dim;
                }
            }
        } else {
            let mut indices: Vec<usize> = (0..mz.len())
                .filter(|&i| mz[i].is_finite() && intensity[i].is_finite())
                .collect();
            indices.sort_by(|&a, &b| mz[a].total_cmp(&mz[b]));
            raw_mz = Vec::with_capacity(indices.len());
            raw_intensity = Vec::with_capacity(indices.len());
            for &i in &indices {
                raw_mz.push(mz[i]);
                raw_intensity.push(intensity[i]);
            }
            if in_rt_window {
                let mut dm = Vec::with_capacity(indices.len());
                let mut di = Vec::with_capacity(indices.len());
                let mut dim = im_vec.as_ref().map(|_| Vec::with_capacity(indices.len()));
                for &i in &indices {
                    let m = mz[i];
                    let v = intensity[i];
                    if v >= cfg.min_intensity && m >= cfg.min_mz && m <= cfg.max_mz {
                        dm.push(m);
                        di.push(v);
                        if let (Some(ref im_src), Some(ref mut dim_dst)) = (&im_vec, &mut dim) {
                            dim_dst.push(im_src[i]);
                        }
                    }
                }
                det_mz = dm;
                det_intensity = di;
                det_im = dim;
            }
        }
    } else if in_rt_window {
        if all_pass_det && is_sorted {
            det_mz = mz;
            det_intensity = intensity;
            det_im = im_vec;
        } else {
            let mut det_idx: Vec<usize> = (0..mz.len())
                .filter(|&i| {
                    intensity[i] >= cfg.min_intensity
                        && mz[i] >= cfg.min_mz
                        && mz[i] <= cfg.max_mz
                })
                .collect();
            if !is_sorted {
                det_idx.sort_by(|&a, &b| mz[a].total_cmp(&mz[b]));
            }
            det_mz = Vec::with_capacity(det_idx.len());
            det_intensity = Vec::with_capacity(det_idx.len());
            let mut dim = im_vec.as_ref().map(|_| Vec::with_capacity(det_idx.len()));
            for i in det_idx {
                det_mz.push(mz[i]);
                det_intensity.push(intensity[i]);
                if let (Some(ref im_src), Some(ref mut dim_dst)) = (&im_vec, &mut dim) {
                    dim_dst.push(im_src[i]);
                }
            }
            det_im = dim;
        }
    }

    Ok(ParsedSpectrum::Ms1(ParsedMs1 {
        native_id,
        native_scan_number,
        index_attr,
        rt_sec: rt_val,
        in_rt_window,
        faims_cv: spec_faims_cv,
        total_intensity,
        raw_mz,
        raw_intensity,
        det_mz,
        det_intensity,
        det_im,
        det_equals_raw,
    }))
}

