//! Header-prefixed binary blocks of a `<DataArray>` payload: raw or base64,
//! uncompressed or zlib-compressed, as laid out by `vtkXMLWriter`.

use super::{Compressor, XmlDocument};
use anyhow::{anyhow, bail, Context, Result};
use base64::engine::general_purpose::{GeneralPurpose, GeneralPurposeConfig};
use base64::engine::DecodePaddingMode;
use base64::Engine as _;
use std::io::Read;

/// Base64 engine that accepts both padded and unpadded quanta, since VTK
/// splits one logical payload into separately padded base64 runs.
const BASE64: GeneralPurpose = GeneralPurpose::new(
    &base64::alphabet::STANDARD,
    GeneralPurposeConfig::new()
        .with_decode_padding_mode(DecodePaddingMode::Indifferent)
        .with_decode_allow_trailing_bits(true),
);

impl XmlDocument<'_> {
    /// Read one header-prefixed block from raw bytes starting at `tail[0]`.
    pub(super) fn read_raw_block(&self, tail: &[u8]) -> Result<Vec<u8>> {
        let hw = self.header_width();
        match self.compressor {
            Compressor::None => {
                let n = self.header_word(tail, 0)?;
                let end = hw
                    .checked_add(n)
                    .ok_or_else(|| anyhow!("block size overflow"))?;
                Ok(tail
                    .get(hw..end)
                    .ok_or_else(|| {
                        anyhow!("data region of {n} bytes exceeds appended data length")
                    })?
                    .to_vec())
            }
            Compressor::Zlib => {
                let nblocks = self.header_word(tail, 0)?;
                let header_len = nblocks
                    .checked_add(3)
                    .and_then(|w| w.checked_mul(hw))
                    .ok_or_else(|| anyhow!("compression header size overflow"))?;
                let header = tail
                    .get(..header_len)
                    .ok_or_else(|| anyhow!("compression header truncated"))?;
                let comp_total = self.compressed_total(header, nblocks)?;
                let blocks = tail
                    .get(header_len..header_len + comp_total)
                    .ok_or_else(|| anyhow!("compressed blocks exceed appended data length"))?;
                self.inflate(header, nblocks, blocks)
            }
        }
    }

    /// Read one header-prefixed block from base64 text starting at `text[0]`.
    pub(super) fn read_base64_block(&self, text: &[u8]) -> Result<Vec<u8>> {
        let hw = self.header_width();
        let first = decode_b64_prefix(text, hw)?;
        match self.compressor {
            Compressor::None => {
                let n = self.header_word(&first, 0)?;
                let total = hw
                    .checked_add(n)
                    .ok_or_else(|| anyhow!("block size overflow"))?;
                let all = decode_b64_prefix(text, total)?;
                Ok(all[hw..total].to_vec())
            }
            Compressor::Zlib => {
                let nblocks = self.header_word(&first, 0)?;
                let header_len = nblocks
                    .checked_add(3)
                    .and_then(|w| w.checked_mul(hw))
                    .ok_or_else(|| anyhow!("compression header size overflow"))?;
                let header = decode_b64_prefix(text, header_len)?;
                let header_chars = b64_chars(header_len);
                let comp_total = self.compressed_total(&header, nblocks)?;
                let rest = text
                    .get(header_chars..)
                    .ok_or_else(|| anyhow!("compressed data missing"))?;
                let blocks = decode_b64_prefix(rest, comp_total)?;
                self.inflate(&header, nblocks, &blocks[..comp_total])
            }
        }
    }

    fn compressed_total(&self, header: &[u8], nblocks: usize) -> Result<usize> {
        (0..nblocks).try_fold(0usize, |acc, i| {
            acc.checked_add(self.header_word(header, 3 + i)?)
                .ok_or_else(|| anyhow!("compressed size overflow"))
        })
    }

    fn inflate(&self, header: &[u8], nblocks: usize, blocks: &[u8]) -> Result<Vec<u8>> {
        let block_size = self.header_word(header, 1)?;
        let last_size = self.header_word(header, 2)?;
        let mut out = Vec::new();
        let mut pos = 0;
        for i in 0..nblocks {
            let comp = self.header_word(header, 3 + i)?;
            let expect = if i + 1 == nblocks && last_size != 0 {
                last_size
            } else {
                block_size
            };
            let src = blocks
                .get(pos..pos + comp)
                .ok_or_else(|| anyhow!("compressed block {i} truncated"))?;
            let before = out.len();
            flate2::read::ZlibDecoder::new(src)
                .take(expect as u64)
                .read_to_end(&mut out)
                .with_context(|| format!("zlib block {i} failed to inflate"))?;
            if out.len() - before != expect {
                bail!(
                    "zlib block {i} inflated to {} bytes, header says {expect}",
                    out.len() - before
                );
            }
            pos += comp;
        }
        Ok(out)
    }
}

/// Number of base64 characters that encode `n` bytes.
const fn b64_chars(n: usize) -> usize {
    n.div_ceil(3) * 4
}

/// Decode the base64 characters that hold the first `n` bytes of `text`.
fn decode_b64_prefix(text: &[u8], n: usize) -> Result<Vec<u8>> {
    let chars = b64_chars(n);
    let src = text
        .get(..chars)
        .ok_or_else(|| anyhow!("base64 payload truncated: need {chars} characters"))?;
    let out = BASE64.decode(src).context("invalid base64 payload")?;
    if out.len() < n {
        bail!("base64 payload decodes to {} bytes, need {n}", out.len());
    }
    Ok(out)
}
