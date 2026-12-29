//! Typed view for volumetric lighting (`VOLI`): how strongly the air
//! itself is lit, named by a weather for each time of day (`WTHR` `HNAM`).
//!
//! Twelve fields of one float each, `CNAM` to `NNAM`, named after xEdit's
//! SSE definition (record `VOLI`): intensity, custom colour contribution,
//! red, green, blue, density contribution, density size, density wind
//! speed, density falling speed, phase function contribution, phase
//! function scattering, sampling range repartition factor. Checked against
//! the 42 records of the shipped plugins: all have the twelve, and only the
//! intensity and the two of the phase function differ among them.

use std::borrow::Cow;

use sky_esp::Subrecord;

use crate::error::Result;
use crate::field::*;
use crate::items::{RecordView, decode_with, view_accessors};

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Voli<'a> {
    pub form_id: u32,
    pub edid: Cow<'a, str>,
    pub intensity: Option<f32>,
    /// 0..1 share of `color` in the light's own colour.
    pub custom_color: Option<f32>,
    pub color: [Option<f32>; 3],
    /// `HNAM` to `NNAM` as stored (see the module docs for the order).
    pub rest: [Option<f32>; 7],
    pub subrecords: Vec<Subrecord<'a>>,
    pub unknown: Vec<Unknown<'a>>,
}

impl<'a> RecordView<'a> for Voli<'a> {
    const SIGNATURE: [u8; 4] = *b"VOLI";
    view_accessors!();
    fn decode(body: &'a RecordBody<'_>, _localized: bool) -> Result<Self> {
        decode_with!(Voli, b"VOLI", body, v, |sig, d| {
            if sig == b"EDID" {
                v.edid = text(d);
                return Ok(true);
            }
            let &[letter @ b'C'..=b'N', b'N', b'A', b'M'] = sig else {
                return Ok(false);
            };
            check_size(d, &[4])?;
            let x = Some(parse(d, |c| c.f32())?);
            match letter {
                b'C' => v.intensity = x,
                b'D' => v.custom_color = x,
                b'E'..=b'G' => v.color[usize::from(letter - b'E')] = x,
                _ => v.rest[usize::from(letter - b'H')] = x,
            }
            Ok(true)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sky_esp::Record;

    fn body(fields: &[(&[u8; 4], &[u8])]) -> RecordBody<'static> {
        let mut data = Vec::new();
        for (sig, d) in fields {
            data.extend(*sig);
            data.extend((d.len() as u16).to_le_bytes());
            data.extend(*d);
        }
        let mut v = b"VOLI".to_vec();
        v.extend((data.len() as u32).to_le_bytes());
        v.extend(0u32.to_le_bytes());
        v.extend(0xd53u32.to_le_bytes());
        v.extend([0u8; 8]);
        v.extend(data);
        RecordBody::new(&Record::parse(Vec::leak(v)).unwrap()).unwrap()
    }

    /// The values of Update.esm's `VLClearSunrise`.
    #[test]
    fn the_clear_sunrise_decodes() {
        let values = [
            4.0f32, 0.0, 1.0, 1.0, 1.0, 0.3, 10.0, 15.0, 0.3, 0.85, 0.85, 40.0,
        ];
        let bytes = values.map(f32::to_le_bytes);
        let names: Vec<[u8; 4]> = (b'C'..=b'N').map(|l| [l, b'N', b'A', b'M']).collect();
        let mut fields: Vec<(&[u8; 4], &[u8])> = vec![(b"EDID", b"VLClearSunrise\0")];
        fields.extend(names.iter().zip(&bytes).map(|(n, b)| (n, &b[..])));
        let b = body(&fields);
        let v = Voli::decode(&b, false).unwrap();
        assert_eq!(v.edid, "VLClearSunrise");
        assert_eq!((v.intensity, v.custom_color), (Some(4.0), Some(0.0)));
        assert_eq!(v.color, [Some(1.0); 3]);
        assert_eq!(v.rest.map(Option::unwrap), values[5..]);
        assert!(v.unknown.is_empty());
        assert_eq!(v.subrecords_raw(), b.data());
    }

    #[test]
    fn a_wrong_size_is_an_error_and_a_missing_field_none() {
        assert!(Voli::decode(&body(&[(b"CNAM", &[0; 3])]), false).is_err());
        assert!(Voli::decode(&body(&[(b"NNAM", &[0; 8])]), false).is_err());
        let b = body(&[(b"ONAM", &[0; 4])]);
        let v = Voli::decode(&b, false).unwrap();
        assert_eq!((v.intensity, v.unknown.len()), (None, 1));
    }
}
