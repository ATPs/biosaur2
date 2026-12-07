use numpy::PyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

// ---------------------------------------------------------------------------
// MS-Numpress decoders (Teleman et al., 2014) + 12-byte linear singleton fix
// ---------------------------------------------------------------------------

#[inline]
fn decode_int(data: &[u8], pos: &mut usize, half: &mut bool) -> Result<Option<i64>, String> {
    let len = data.len();
    if *pos >= len {
        return Ok(None);
    }
    let head: u8 = if *half {
        let v = data[*pos] & 0x0f;
        *pos += 1;
        *half = false;
        v
    } else {
        let v = (data[*pos] & 0xf0) >> 4;
        *half = true;
        v
    };

    if head == 8 {
        return Ok(Some(0));
    }

    let (n_nibbles, mask): (usize, u32) = if head > 8 {
        let n = (16 - head) as usize;
        let m = 0xffff_ffffu32 << (4 * n);
        (n, m)
    } else {
        ((8 - head) as usize, 0u32)
    };

    let rem_nibbles = (len - *pos) * 2 - usize::from(*half);
    if rem_nibbles < n_nibbles {
        // Trailing 0x0 padding nibble at end of stream when head == 0.
        if head == 0 && rem_nibbles == 0 {
            return Ok(None);
        }
        return Err("Truncated MS-Numpress integer stream".to_owned());
    }

    let mut res: u32 = mask;
    for i in 0..n_nibbles {
        let nib: u8 = if *half {
            let v = data[*pos] & 0x0f;
            *pos += 1;
            *half = false;
            v
        } else {
            let v = (data[*pos] & 0xf0) >> 4;
            *half = true;
            v
        };
        res |= (nib as u32) << (4 * i);
    }
    Ok(Some((res as i32) as i64))
}

pub(crate) fn decode_numpress_linear(data: &[u8]) -> Result<Vec<f64>, String> {
    if data.is_empty() {
        return Ok(Vec::new());
    }
    if data.len() < 8 {
        return Err("Truncated MS-Numpress linear fixed point".to_owned());
    }
    let fixed_point = f64::from_be_bytes(data[0..8].try_into().unwrap());
    if data.len() == 8 {
        return Ok(Vec::new());
    }
    if data.len() == 12 {
        if !fixed_point.is_finite() || fixed_point <= 0.0 {
            return Err("Invalid Numpress linear fixed point".to_owned());
        }
        let val = u32::from_le_bytes(data[8..12].try_into().unwrap()) as f64 / fixed_point;
        return Ok(vec![val]);
    }
    if data.len() < 16 {
        return Err("Truncated MS-Numpress linear initial values".to_owned());
    }
    if !fixed_point.is_finite() || fixed_point <= 0.0 {
        return Err("Invalid Numpress linear fixed point".to_owned());
    }

    let mut out = Vec::with_capacity(data.len());
    let mut ints = [0i64; 3];
    ints[1] = u32::from_le_bytes(data[8..12].try_into().unwrap()) as i64;
    ints[2] = u32::from_le_bytes(data[12..16].try_into().unwrap()) as i64;
    out.push(ints[1] as f64 / fixed_point);
    out.push(ints[2] as f64 / fixed_point);

    let mut pos = 16usize;
    let mut half = false;
    while pos < data.len() {
        ints[0] = ints[1];
        ints[1] = ints[2];
        let Some(diff) = decode_int(data, &mut pos, &mut half)? else {
            break;
        };
        let extrapol = ints[1] + (ints[1] - ints[0]);
        let y = extrapol + diff;
        ints[2] = y;
        out.push(y as f64 / fixed_point);
    }
    Ok(out)
}

pub(crate) fn decode_numpress_pic(data: &[u8]) -> Result<Vec<f64>, String> {
    if data.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(data.len());
    let mut pos = 0usize;
    let mut half = false;
    while pos < data.len() {
        let Some(val) = decode_int(data, &mut pos, &mut half)? else {
            break;
        };
        // PIC stores non-negative 32-bit integers; values with bit 31 set
        // should be interpreted as unsigned u32.
        out.push(((val as i32) as u32) as f64);
    }
    Ok(out)
}

pub(crate) fn decode_numpress_slof(data: &[u8]) -> Result<Vec<f64>, String> {
    if data.is_empty() {
        return Ok(Vec::new());
    }
    if data.len() < 8 {
        return Err("Truncated MS-Numpress slof fixed point".to_owned());
    }
    let fixed_point = f64::from_be_bytes(data[0..8].try_into().unwrap());
    let rem = data.len() - 8;
    if rem % 2 != 0 {
        return Err("Invalid MS-Numpress slof payload length".to_owned());
    }
    let count = rem / 2;
    let mut out = Vec::with_capacity(count);
    for chunk in data[8..].chunks_exact(2) {
        let x = u16::from_le_bytes([chunk[0], chunk[1]]) as f64;
        out.push((x / fixed_point).exp() - 1.0);
    }
    Ok(out)
}


#[pyfunction]
pub fn decode_numpress_linear_py<'py>(
    py: Python<'py>,
    data: &[u8],
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let vals = decode_numpress_linear(data).map_err(PyValueError::new_err)?;
    Ok(PyArray1::from_vec(py, vals))
}

#[pyfunction]
pub fn decode_numpress_pic_py<'py>(
    py: Python<'py>,
    data: &[u8],
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let vals = decode_numpress_pic(data).map_err(PyValueError::new_err)?;
    Ok(PyArray1::from_vec(py, vals))
}

#[pyfunction]
pub fn decode_numpress_slof_py<'py>(
    py: Python<'py>,
    data: &[u8],
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let vals = decode_numpress_slof(data).map_err(PyValueError::new_err)?;
    Ok(PyArray1::from_vec(py, vals))
}
