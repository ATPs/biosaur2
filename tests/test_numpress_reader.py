"""Regressions for valid singleton Numpress arrays in PRIDE mzML inputs."""

import base64
import gzip
import struct
import zlib

import numpy as np
import pynumpress
import pytest

from biosaur2.utils import (
    MS1AndMetadataMzML,
    MS1OnlyMzML,
    iter_all_spectra,
    iter_ms1_and_ms2_metadata,
    iter_ms1_spectra,
)


LINEAR = 'MS-Numpress linear prediction compression'


@pytest.mark.parametrize('reader_class', [MS1OnlyMzML, MS1AndMetadataMzML])
@pytest.mark.parametrize('compressed', [False, True])
def test_singleton_linear_array(reader_class, compressed):
    """Decode the exact one-peak m/z payload from PXD000563 run 144749."""
    raw = bytes.fromhex('41395493000000007afcff7f')
    source = zlib.compress(raw) if compressed else raw
    compression = LINEAR + ' followed by zlib compression' if compressed else LINEAR
    reader = object.__new__(reader_class)
    actual = reader.decode_data_array(base64.b64encode(source).decode("ascii"), compression)
    np.testing.assert_array_equal(actual, [2147482746 / 1660051])


@pytest.mark.parametrize('size', [0, 2, 5])
@pytest.mark.parametrize('compressed', [False, True])
def test_other_linear_arrays_keep_existing_decoder(size, compressed):
    """Keep empty and multi-value Numpress arrays on the existing decoder."""
    expected = np.arange(size, dtype=float) + 1293
    raw = pynumpress.encode_linear(expected, 1660051).tobytes()
    source = zlib.compress(raw) if compressed else raw
    compression = LINEAR + ' followed by zlib compression' if compressed else LINEAR
    reader = object.__new__(MS1AndMetadataMzML)
    actual = reader.decode_data_array(base64.b64encode(source).decode("ascii"), compression)
    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize('fixed_point', [0.0, -1.0, float('nan'), float('inf')])
def test_invalid_singleton_fixed_point_is_rejected(fixed_point):
    """Do not turn invalid singleton metadata into an apparent measurement."""
    raw = struct.pack('>d', fixed_point) + struct.pack('<I', 123)
    reader = object.__new__(MS1AndMetadataMzML)
    with pytest.raises(ValueError, match='fixed point'):
        reader._decompress(raw, LINEAR)


def test_truncated_linear_payload_still_fails():
    """A payload with a partial first value must retain its decoding error."""
    reader = object.__new__(MS1AndMetadataMzML)
    with pytest.raises(ValueError):
        reader._decompress(struct.pack('>d', 1660051) + b'\x01', LINEAR)


@pytest.mark.parametrize('iterator', [
    iter_ms1_spectra, iter_ms1_and_ms2_metadata, iter_all_spectra,
])
@pytest.mark.parametrize('compressed_file', [False, True])
def test_singleton_mzml_file(tmp_path, iterator, compressed_file):
    """Exercise actual XML, gzip input and every peak-decoding iterator."""
    mz = base64.b64encode(zlib.compress(
        bytes.fromhex('41395493000000007afcff7f')
    )).decode('ascii')
    intensity = base64.b64encode(struct.pack('<f', 42)).decode('ascii')
    document = f'''<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0">
<run id="test"><spectrumList count="1">
<spectrum index="0" id="scan=10" defaultArrayLength="1">
<cvParam accession="MS:1000511" name="ms level" value="1"/>
<binaryDataArrayList count="2">
<binaryDataArray encodedLength="{len(mz)}">
<cvParam accession="MS:1000521" name="32-bit float" value=""/>
<cvParam accession="MS:1002746" name="{LINEAR} followed by zlib compression" value=""/>
<cvParam accession="MS:1000514" name="m/z array" value=""/>
<binary>{mz}</binary></binaryDataArray>
<binaryDataArray encodedLength="{len(intensity)}">
<cvParam accession="MS:1000521" name="32-bit float" value=""/>
<cvParam accession="MS:1000576" name="no compression" value=""/>
<cvParam accession="MS:1000515" name="intensity array" value=""/>
<binary>{intensity}</binary></binaryDataArray>
</binaryDataArrayList></spectrum></spectrumList></run></mzML>'''
    path = tmp_path / ('singleton.mzML.gz' if compressed_file else 'singleton.mzML')
    path.write_bytes(gzip.compress(document.encode()) if compressed_file
                     else document.encode())
    spectra = list(iterator(str(path)))
    assert len(spectra) == 1
    np.testing.assert_allclose(spectra[0]['m/z array'], [1293.624560932164])
    np.testing.assert_array_equal(spectra[0]['intensity array'], [42])
