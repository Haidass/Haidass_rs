//! Pure-Rust CJK TrueType/OpenType font loading, glyph measurement, subsetting (`subsetter`),
//! PDF Type0/CIDFont + ToUnicode CMap embedding, and CJK/Latin line wrapping.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail, ensure};
use flate2::Compression;
use flate2::write::ZlibEncoder;
use lopdf::{Dictionary, Document, Object, ObjectId, Stream, StringFormat};
use subsetter::{GlyphRemapper, subset};
use ttf_parser::Face;

#[derive(Debug, Clone)]
pub struct LoadedFont {
    pub bytes: Vec<u8>,
    pub face_index: u32,
    pub family_name: String,
    pub units_per_em: u16,
    pub ascender: i16,
    pub descender: i16,
    pub bbox: [i16; 4],
    pub is_cff: bool,
}

impl LoadedFont {
    pub fn from_file(path: &Path, face_index: u32) -> Result<Self> {
        let bytes = fs::read(path)
            .with_context(|| format!("cannot read font file {}", path.display()))?;
        Self::from_bytes(bytes, face_index)
    }

    pub fn from_bytes(bytes: Vec<u8>, face_index: u32) -> Result<Self> {
        let face = Face::parse(&bytes, face_index)
            .map_err(|e| anyhow!("invalid TrueType/OpenType font (index {face_index}): {e:?}"))?;
        let units_per_em = face.units_per_em();
        ensure!(units_per_em > 0, "font has zero units_per_em");
        let ascender = face.ascender();
        let descender = face.descender();
        let bb = face.global_bounding_box();
        let is_cff = face.tables().cff.is_some() && face.tables().glyf.is_none();

        let family_name = face
            .names()
            .into_iter()
            .find(|n| n.name_id == ttf_parser::name_id::POST_SCRIPT_NAME && n.is_unicode())
            .and_then(|n| n.to_string())
            .filter(|s| s.bytes().all(|b| b.is_ascii_graphic()))
            .unwrap_or_else(|| "HaidassCJK".to_string());

        Ok(Self {
            bytes,
            face_index,
            family_name,
            units_per_em,
            ascender,
            descender,
            bbox: [bb.x_min, bb.y_min, bb.x_max, bb.y_max],
            is_cff,
        })
    }

    /// Auto-discover a system CJK TrueType/OpenType font on macOS, Linux, or Windows.
    pub fn discover_system_cjk() -> Result<(PathBuf, u32)> {
        let candidates: &[(&str, u32)] = &[
            // macOS system CJK fonts
            ("/System/Library/Fonts/STHeiti Light.ttc", 0),
            ("/System/Library/Fonts/STHeiti Medium.ttc", 0),
            ("/System/Library/Fonts/PingFang.ttc", 0),
            ("/System/Library/Fonts/Supplemental/Songti.ttc", 0),
            ("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", 0),
            ("/Library/Fonts/Arial Unicode.ttf", 0),
            // Linux Noto / WenQuanYi / Source Han CJK fonts
            ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2),
            ("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc", 2),
            ("/usr/share/fonts/truetype/noto/NotoSansSC-Regular.ttf", 0),
            ("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", 0),
            ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", 0),
            ("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf", 0),
            // Windows CJK fonts
            ("C:\\Windows\\Fonts\\msyh.ttc", 0),
            ("C:\\Windows\\Fonts\\simsun.ttc", 0),
            ("C:\\Windows\\Fonts\\simhei.ttf", 0),
        ];

        for &(path_str, idx) in candidates {
            let p = Path::new(path_str);
            if p.is_file() {
                if let Ok(loaded) = Self::from_file(p, idx) {
                    // Verify it actually maps a basic CJK glyph ('中') and can be subsetted.
                    if loaded.glyph_id('中').is_some() {
                        let mut test_remap = GlyphRemapper::new();
                        test_remap.remap(0);
                        if let Some(gid) = loaded.glyph_id('中') {
                            test_remap.remap(gid);
                        }
                        if subset(&loaded.bytes, idx, &test_remap).is_ok() {
                            return Ok((p.to_path_buf(), idx));
                        }
                    }
                }
            }
        }
        bail!(
            "no compatible system CJK font found; pass --font /path/to/NotoSansSC-Regular.ttf (or SourceHanSerifCN-Regular.ttf)"
        )
    }

    pub fn glyph_id(&self, ch: char) -> Option<u16> {
        let face = Face::parse(&self.bytes, self.face_index).ok()?;
        face.glyph_index(ch).map(|g| g.0)
    }

    /// Return horizontal advance width of `ch` in PDF points at `font_size`.
    pub fn char_advance_pt(&self, ch: char, font_size: f32) -> f32 {
        let Ok(face) = Face::parse(&self.bytes, self.face_index) else {
            return default_char_width(ch, font_size);
        };
        let Some(gid) = face.glyph_index(ch) else {
            return default_char_width(ch, font_size);
        };
        let adv = face.glyph_hor_advance(gid).unwrap_or(self.units_per_em / 2);
        (adv as f32 / self.units_per_em as f32) * font_size
    }

    pub fn text_width_pt(&self, text: &str, font_size: f32) -> f32 {
        let Ok(face) = Face::parse(&self.bytes, self.face_index) else {
            return text.chars().map(|c| default_char_width(c, font_size)).sum();
        };
        let scale = font_size / self.units_per_em as f32;
        text.chars()
            .map(|ch| {
                let adv = face
                    .glyph_index(ch)
                    .and_then(|g| face.glyph_hor_advance(g))
                    .unwrap_or_else(|| {
                        if is_cjk_char(ch) {
                            self.units_per_em
                        } else {
                            self.units_per_em / 2
                        }
                    });
                adv as f32 * scale
            })
            .sum()
    }
}

/// Subsetted font ready to encode UTF-8 strings into PDF 2-byte CID hex strings.
pub struct EmbeddedSubsetFont {
    pub font_obj_id: ObjectId,
    /// Maps Unicode scalar -> remapped 16-bit GID/CID inside the subsetted font.
    pub char_to_cid: HashMap<char, u16>,
}

impl EmbeddedSubsetFont {
    /// Subset `font` to only the characters in `used_chars` and embed it into `doc`
    /// as a standard PDF Type0 (`Identity-H`) + CIDFont + `/ToUnicode` CMap.
    pub fn embed_into(doc: &mut Document, font: &LoadedFont, used_chars: &[char]) -> Result<Self> {
        let face = Face::parse(&font.bytes, font.face_index)
            .map_err(|e| anyhow!("font parse failed: {e:?}"))?;

        let mut remapper = GlyphRemapper::new();
        remapper.remap(0); // Always preserve .notdef at GID 0.

        let mut char_to_orig_gid: BTreeMap<char, u16> = BTreeMap::new();
        for &ch in used_chars {
            if let Some(gid) = face.glyph_index(ch) {
                remapper.remap(gid.0);
                char_to_orig_gid.insert(ch, gid.0);
            }
        }

        let subset_bytes = subset(&font.bytes, font.face_index, &remapper)
            .map_err(|e| anyhow!("font subsetting failed: {e:?}"))?;

        let mut char_to_cid: HashMap<char, u16> = HashMap::with_capacity(char_to_orig_gid.len());
        let mut cid_to_char: BTreeMap<u16, char> = BTreeMap::new();
        let mut cid_widths: BTreeMap<u16, i64> = BTreeMap::new();
        cid_widths.insert(0, 1000);

        let upem = f64::from(font.units_per_em);
        for (ch, orig_gid) in char_to_orig_gid {
            if let Some(new_gid) = remapper.get(orig_gid) {
                char_to_cid.insert(ch, new_gid);
                cid_to_char.entry(new_gid).or_insert(ch);
                let adv = face
                    .glyph_hor_advance(ttf_parser::GlyphId(orig_gid))
                    .unwrap_or(font.units_per_em / 2);
                let w1000 = ((f64::from(adv) * 1000.0) / upem).round() as i64;
                cid_widths.insert(new_gid, w1000);
            }
        }

        // Compress subsetted font stream.
        let compressed_font = zlib_compress(&subset_bytes)?;
        let mut font_stream_dict = Dictionary::new();
        font_stream_dict.set("Filter", Object::Name(b"FlateDecode".to_vec()));
        if font.is_cff {
            font_stream_dict.set("Subtype", Object::Name(b"CIDFontType0C".to_vec()));
        } else {
            font_stream_dict.set("Length1", Object::Integer(subset_bytes.len() as i64));
        }
        let font_file_id = doc.add_object(Stream::new(font_stream_dict, compressed_font));

        let scale_metric = |v: i16| -> i64 { ((f64::from(v) * 1000.0) / upem).round() as i64 };
        let subset_tag = format!("HDSUB+{}", font.family_name);

        let mut descriptor = Dictionary::new();
        descriptor.set("Type", Object::Name(b"FontDescriptor".to_vec()));
        descriptor.set("FontName", Object::Name(subset_tag.as_bytes().to_vec()));
        descriptor.set("Flags", Object::Integer(4)); // Symbolic
        descriptor.set(
            "FontBBox",
            Object::Array(vec![
                Object::Integer(scale_metric(font.bbox[0])),
                Object::Integer(scale_metric(font.bbox[1])),
                Object::Integer(scale_metric(font.bbox[2])),
                Object::Integer(scale_metric(font.bbox[3])),
            ]),
        );
        descriptor.set("ItalicAngle", Object::Integer(0));
        descriptor.set("Ascent", Object::Integer(scale_metric(font.ascender)));
        descriptor.set("Descent", Object::Integer(scale_metric(font.descender)));
        descriptor.set("CapHeight", Object::Integer(scale_metric(font.ascender)));
        descriptor.set("StemV", Object::Integer(80));
        if font.is_cff {
            descriptor.set("FontFile3", Object::Reference(font_file_id));
        } else {
            descriptor.set("FontFile2", Object::Reference(font_file_id));
        }
        let descriptor_id = doc.add_object(descriptor);

        // Build `/W` widths array: `[cid [w] cid [w] ...]` grouped into contiguous runs.
        let w_array = build_widths_array(&cid_widths);

        let mut cid_system_info = Dictionary::new();
        cid_system_info.set(
            "Registry",
            Object::String(b"Adobe".to_vec(), StringFormat::Literal),
        );
        cid_system_info.set(
            "Ordering",
            Object::String(b"Identity".to_vec(), StringFormat::Literal),
        );
        cid_system_info.set("Supplement", Object::Integer(0));

        let mut cid_font = Dictionary::new();
        cid_font.set("Type", Object::Name(b"Font".to_vec()));
        cid_font.set(
            "Subtype",
            Object::Name(if font.is_cff {
                b"CIDFontType0".to_vec()
            } else {
                b"CIDFontType2".to_vec()
            }),
        );
        cid_font.set("BaseFont", Object::Name(subset_tag.as_bytes().to_vec()));
        cid_font.set("CIDSystemInfo", Object::Dictionary(cid_system_info));
        cid_font.set("FontDescriptor", Object::Reference(descriptor_id));
        cid_font.set("DW", Object::Integer(1000));
        cid_font.set("W", Object::Array(w_array));
        if !font.is_cff {
            cid_font.set("CIDToGIDMap", Object::Name(b"Identity".to_vec()));
        }
        let cid_font_id = doc.add_object(cid_font);

        // Build `/ToUnicode` CMap stream so copy-paste and text search work in viewers.
        let tounicode_bytes = build_tounicode_cmap(&cid_to_char);
        let compressed_cmap = zlib_compress(&tounicode_bytes)?;
        let mut cmap_dict = Dictionary::new();
        cmap_dict.set("Filter", Object::Name(b"FlateDecode".to_vec()));
        let tounicode_id = doc.add_object(Stream::new(cmap_dict, compressed_cmap));

        let mut type0 = Dictionary::new();
        type0.set("Type", Object::Name(b"Font".to_vec()));
        type0.set("Subtype", Object::Name(b"Type0".to_vec()));
        type0.set("BaseFont", Object::Name(subset_tag.as_bytes().to_vec()));
        type0.set("Encoding", Object::Name(b"Identity-H".to_vec()));
        type0.set(
            "DescendantFonts",
            Object::Array(vec![Object::Reference(cid_font_id)]),
        );
        type0.set("ToUnicode", Object::Reference(tounicode_id));
        let font_obj_id = doc.add_object(type0);

        Ok(Self {
            font_obj_id,
            char_to_cid,
        })
    }

    /// Encode a UTF-8 string into big-endian 2-byte CID bytes suitable for `Object::String(..., Hexadecimal)`.
    pub fn encode_cid_bytes(&self, text: &str) -> Vec<u8> {
        let mut out = Vec::with_capacity(text.chars().count() * 2);
        for ch in text.chars() {
            let cid = self.char_to_cid.get(&ch).copied().unwrap_or(0);
            out.extend_from_slice(&cid.to_be_bytes());
        }
        out
    }
}

fn zlib_compress(data: &[u8]) -> Result<Vec<u8>> {
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(data)?;
    Ok(enc.finish()?)
}

fn build_widths_array(cid_widths: &BTreeMap<u16, i64>) -> Vec<Object> {
    let mut arr = Vec::new();
    let mut run_start: Option<u16> = None;
    let mut run_prev: u16 = 0;
    let mut run_vals: Vec<Object> = Vec::new();

    for (&cid, &w) in cid_widths {
        match run_start {
            Some(start) if cid == run_prev + 1 => {
                run_vals.push(Object::Integer(w));
                run_prev = cid;
                let _ = start;
            }
            Some(start) => {
                arr.push(Object::Integer(i64::from(start)));
                arr.push(Object::Array(std::mem::take(&mut run_vals)));
                run_start = Some(cid);
                run_prev = cid;
                run_vals.push(Object::Integer(w));
            }
            None => {
                run_start = Some(cid);
                run_prev = cid;
                run_vals.push(Object::Integer(w));
            }
        }
    }
    if let Some(start) = run_start {
        arr.push(Object::Integer(i64::from(start)));
        arr.push(Object::Array(run_vals));
    }
    arr
}

fn build_tounicode_cmap(cid_to_char: &BTreeMap<u16, char>) -> Vec<u8> {
    let mut s = String::from(
        "/CIDInit /ProcSet findresource begin\n\
         12 dict begin\n\
         begincmap\n\
         /CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
         /CMapName /Adobe-Identity-UCS def\n\
         /CMapType 2 def\n\
         1 begincodespacerange\n\
         <0000> <FFFF>\n\
         endcodespacerange\n",
    );

    let entries: Vec<(u16, char)> = cid_to_char.iter().map(|(&k, &v)| (k, v)).collect();
    for chunk in entries.chunks(100) {
        s.push_str(&format!("{} beginbfchar\n", chunk.len()));
        for &(cid, ch) in chunk {
            let mut utf16 = [0u16; 2];
            let units = ch.encode_utf16(&mut utf16);
            s.push_str(&format!("<{cid:04X}> <"));
            for u in units {
                s.push_str(&format!("{u:04X}"));
            }
            s.push_str(">\n");
        }
        s.push_str("endbfchar\n");
    }

    s.push_str(
        "endcmap\n\
         CMapName currentdict /CMap defineresource pop\n\
         end\n\
         end\n",
    );
    s.into_bytes()
}

pub fn is_cjk_char(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x2E80..=0x2FFF
            | 0x3000..=0x303F
            | 0x3040..=0x30FF
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            | 0xFE30..=0xFE4F
            | 0xFF00..=0xFFEF
    )
}

fn is_no_line_start(ch: char) -> bool {
    matches!(
        ch,
        '，' | '。' | '、' | '；' | '：' | '？' | '！' | '）' | '】' | '》' | '」' | '』' | '”' | '’'
            | ',' | '.' | ';' | ':' | '?' | '!' | ')' | ']' | '}'
    )
}

fn default_char_width(ch: char, font_size: f32) -> f32 {
    if is_cjk_char(ch) {
        font_size
    } else if ch == ' ' {
        font_size * 0.3
    } else {
        font_size * 0.55
    }
}

/// Wrap text into lines fitting within `max_width_pt` using real glyph advance widths.
/// Respects CJK character breaks, Latin word boundaries, and simple kinsoku punctuation rules.
pub fn wrap_text(font: &LoadedFont, text: &str, font_size: f32, max_width_pt: f32) -> Vec<String> {
    let max_w = max_width_pt.max(font_size * 2.0);
    let mut lines = Vec::new();

    for raw_para in text.split('\n') {
        let trimmed = raw_para.trim();
        if trimmed.is_empty() {
            continue;
        }
        let tokens = tokenize_for_wrap(trimmed);
        let mut current = String::new();
        let mut current_w = 0.0f32;

        for tok in tokens {
            let tok_w = font.text_width_pt(&tok, font_size);
            if current.is_empty() {
                if tok == " " {
                    continue;
                }
                if tok_w <= max_w {
                    current.push_str(&tok);
                    current_w = tok_w;
                } else {
                    // Break oversized unbreakable token character by character.
                    for ch in tok.chars() {
                        let cw = font.char_advance_pt(ch, font_size);
                        if !current.is_empty() && current_w + cw > max_w {
                            lines.push(std::mem::take(&mut current));
                            current_w = 0.0;
                        }
                        current.push(ch);
                        current_w += cw;
                    }
                }
            } else if current_w + tok_w <= max_w {
                current.push_str(&tok);
                current_w += tok_w;
            } else if tok.chars().count() == 1
                && tok.chars().next().is_some_and(is_no_line_start)
                && current_w + tok_w <= max_w + font_size * 1.15
            {
                // Keep closing/trailing punctuation attached to the end of the line (kinsoku).
                current.push_str(&tok);
                lines.push(std::mem::take(&mut current));
                current_w = 0.0;
            } else {
                lines.push(current.trim_end().to_string());
                current.clear();
                current_w = 0.0;
                if tok != " " {
                    if tok_w <= max_w {
                        current.push_str(&tok);
                        current_w = tok_w;
                    } else {
                        for ch in tok.chars() {
                            let cw = font.char_advance_pt(ch, font_size);
                            if !current.is_empty() && current_w + cw > max_w {
                                lines.push(std::mem::take(&mut current));
                                current_w = 0.0;
                            }
                            current.push(ch);
                            current_w += cw;
                        }
                    }
                }
            }
        }
        if !current.trim().is_empty() {
            lines.push(current.trim_end().to_string());
        }
    }

    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

fn tokenize_for_wrap(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut latin = String::new();
    for ch in text.chars() {
        if is_cjk_char(ch) {
            if !latin.is_empty() {
                tokens.push(std::mem::take(&mut latin));
            }
            tokens.push(ch.to_string());
        } else if ch.is_whitespace() {
            if !latin.is_empty() {
                tokens.push(std::mem::take(&mut latin));
            }
            if tokens.last().map(String::as_str) != Some(" ") {
                tokens.push(" ".to_string());
            }
        } else {
            latin.push(ch);
        }
    }
    if !latin.is_empty() {
        tokens.push(latin);
    }
    tokens
}

/// Choose the largest font size `<= base_size` (down to `0.62 * base_size`) so wrapped lines fit
/// cleanly inside `(box_width, box_height)` without overlapping adjacent paragraphs or figures.
pub fn fit_wrapped_text(
    font: &LoadedFont,
    text: &str,
    base_size: f32,
    base_line_height: f32,
    box_width: f32,
    box_height: f32,
) -> (f32, f32, Vec<String>) {
    let ratio = (base_line_height / base_size.max(1.0)).clamp(1.12, 1.55);
    let max_h = (box_height + base_size * 0.45).max(base_size * 1.3);
    let mut size = base_size;
    let min_size = (base_size * 0.62).max(5.5);

    loop {
        let lh = size * ratio;
        let lines = wrap_text(font, text, size, box_width);
        let needed_h = lines.len() as f32 * lh;
        if needed_h <= max_h || size <= min_size + 0.05 {
            return (size, lh, lines);
        }
        size = (size * 0.92).max(min_size);
    }
}
