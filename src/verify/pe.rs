//! Finds the icon pictures inside a Windows program, reading it only as bytes.

use serde::Serialize;
use std::ops::Range;

const ICON: u32 = 3;
const ICON_GROUP: u32 = 14;
const SUBDIRECTORY: usize = 1 << 31;

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Icon {
    pub width: usize,
    pub height: usize,
    /// Where the picture lies in the file.
    pub bytes: Range<usize>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Resources {
    pub section: Range<usize>,
    pub icons: Vec<Icon>,
}

fn word(bytes: &[u8], at: usize) -> Option<usize> {
    let raw = bytes.get(at..at.checked_add(2)?)?;
    Some(usize::from(u16::from_le_bytes([raw[0], raw[1]])))
}

fn long(bytes: &[u8], at: usize) -> Option<usize> {
    Some(word(bytes, at)? | word(bytes, at.checked_add(2)?)? << 16)
}

struct Tree<'a> {
    bytes: &'a [u8],
    root: usize,
    /// What to subtract from a loaded address to get a place in the file.
    loaded_at: usize,
}

impl Tree<'_> {
    /// The id and target of every entry in one directory.
    fn entries(&self, directory: usize) -> Option<Vec<(usize, usize)>> {
        let at = self.root + directory;
        let count = word(self.bytes, at + 12)? + word(self.bytes, at + 14)?;
        (0..count)
            .map(|i| {
                let entry = at + 16 + 8 * i;
                Some((long(self.bytes, entry)?, long(self.bytes, entry + 4)?))
            })
            .collect()
    }

    /// Every file range of one resource type, with the id it is stored under.
    fn files(&self, kind: u32) -> Option<Vec<(usize, Range<usize>)>> {
        let mut files = Vec::new();
        for (_, names) in self.entries(0)?.iter().filter(|e| e.0 == kind as usize) {
            for (id, languages) in self.entries(names & !SUBDIRECTORY)? {
                for (_, leaf) in self.entries(languages & !SUBDIRECTORY)? {
                    let start = (long(self.bytes, self.root + leaf)? + self.root)
                        .checked_sub(self.loaded_at)?;
                    let len = long(self.bytes, self.root + leaf + 4)?;
                    files.push((id, start..start + len));
                }
            }
        }
        Some(files)
    }
}

/// Lists the icons of a 32-bit or 64-bit Windows program in file order.
pub fn resources(bytes: &[u8]) -> Option<Resources> {
    let header = long(bytes, 0x3c)?;
    if bytes.get(header..header + 4)? != b"PE\0\0" {
        return None;
    }
    let sections = header + 24 + word(bytes, header + 20)?;
    let section = (0..word(bytes, header + 6)?)
        .map(|i| sections + 40 * i)
        .find(|&at| bytes.get(at..at + 8) == Some(b".rsrc\0\0\0"))?;
    let root = long(bytes, section + 20)?;
    let tree = Tree {
        bytes,
        root,
        loaded_at: long(bytes, section + 12)?,
    };
    let pictures = tree.files(ICON)?;
    let mut icons = Vec::new();
    for (_, group) in tree.files(ICON_GROUP)? {
        for i in 0..word(bytes, group.start + 4)? {
            let entry = group.start + 6 + 14 * i;
            let id = word(bytes, entry + 12)?;
            // One byte holds each side, so 256 is written as zero.
            let side = |at: usize| match bytes.get(at) {
                Some(0) => Some(256),
                other => other.map(|&side| usize::from(side)),
            };
            let (width, height) = (side(entry)?, side(entry + 1)?);
            let picture = pictures.iter().find(|p| p.0 == id)?.1.clone();
            bytes.get(picture.clone())?;
            icons.push(Icon {
                width,
                height,
                bytes: picture,
            });
        }
    }
    icons.sort_by_key(|icon| icon.bytes.start);
    icons.dedup();
    Some(Resources {
        section: root..root + long(bytes, section + 16)?,
        icons,
    })
}

/// A Windows image without its signature. The checksum and the pointer to the
/// signature are zeroed, as they are in a file that was never signed.
pub fn unsigned_image(bytes: &[u8]) -> Option<Vec<u8>> {
    let header = long(bytes, 0x3c)?;
    let optional = header.checked_add(24)?;
    let directories = match word(bytes, optional)? {
        0x020b => optional.checked_add(112)?,
        0x010b => optional.checked_add(96)?,
        _ => return None,
    };
    let certificate = long(bytes, directories.checked_add(32)?)?;
    let end = if certificate == 0 {
        bytes.len()
    } else {
        certificate
    };
    let mut image = bytes.get(..end)?.to_vec();
    image.get_mut(optional + 64..optional + 68)?.fill(0);
    image.get_mut(directories + 32..directories + 40)?.fill(0);
    Some(image)
}

#[cfg(test)]
pub mod testing {
    /// A program whose resource section at `at` holds the given square icons.
    pub fn program(mut body: Vec<u8>, at: usize, icons: &[(u8, Vec<u8>)]) -> Vec<u8> {
        const LOADED: usize = 0x9000;
        let put = |out: &mut Vec<u8>, at: usize, raw: &[u8]| {
            out[at..at + raw.len()].copy_from_slice(raw);
        };
        let long = |x: usize| (x as u32).to_le_bytes();
        let count = icons.len();
        body[..0x200].fill(0);
        put(&mut body, 0x3c, &long(0x80));
        put(&mut body, 0x80, b"PE\0\0");
        put(&mut body, 0x86, &[1]);
        put(&mut body, 0x94, &[0xe0]);
        let section = 0x80 + 24 + 0xe0;
        put(&mut body, section, b".rsrc\0\0\0");
        put(&mut body, section + 12, &long(LOADED));
        put(&mut body, section + 20, &long(at));

        let directory = |entries: &[(usize, usize)]| {
            let mut out = vec![0; 14];
            out.extend((entries.len() as u16).to_le_bytes());
            for &(id, target) in entries {
                out.extend(long(id));
                out.extend(long(target));
            }
            out
        };
        let sub = |x: usize| x | 1 << 31;
        // Types, icon ids, group ids, then one language directory per file.
        let names = 32;
        let groups = names + 16 + 8 * count;
        let languages = groups + 24;
        let leaves = languages + 24 * (count + 1);
        let mut data = leaves + 16 * (count + 1);
        let mut tree = directory(&[(3, sub(names)), (14, sub(groups))]);
        let ids: Vec<_> = (0..count)
            .map(|i| (i + 1, sub(languages + 24 * i)))
            .collect();
        tree.extend(directory(&ids));
        tree.extend(directory(&[(1, sub(languages + 24 * count))]));
        for i in 0..=count {
            tree.extend(directory(&[(1033, leaves + 16 * i)]));
        }
        let mut group = vec![0, 0, 1, 0, count as u8, 0];
        for (i, (side, picture)) in icons.iter().enumerate() {
            group.extend([*side, *side, 0, 0, 1, 0, 32, 0]);
            group.extend(long(picture.len()));
            group.extend([i as u8 + 1, 0]);
        }
        let mut files: Vec<&[u8]> = icons.iter().map(|i| i.1.as_slice()).collect();
        files.push(&group);
        let mut contents = Vec::new();
        for file in files {
            tree.extend(long(LOADED + data));
            tree.extend(long(file.len()));
            tree.extend([0; 8]);
            data += file.len();
            contents.extend_from_slice(file);
        }
        tree.extend(contents);
        put(&mut body, section + 16, &long(tree.len()));
        put(&mut body, at, &tree);
        body
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lists_each_icon_with_its_size_and_place() {
        let pictures = [(0, vec![7; 900]), (48, vec![8; 300])];
        let file = testing::program(vec![0xcc; 8_000], 0x400, &pictures);
        let found = resources(&file).unwrap();
        assert_eq!(found.section.start, 0x400);
        let sides: Vec<_> = found.icons.iter().map(|i| (i.width, i.height)).collect();
        assert_eq!(sides, [(256, 256), (48, 48)]);
        for (icon, (_, picture)) in found.icons.iter().zip(&pictures) {
            assert_eq!(&file[icon.bytes.clone()], picture);
        }
    }

    #[test]
    fn damaged_or_foreign_files_are_refused() {
        let file = testing::program(vec![0; 4_000], 0x400, &[(16, vec![1; 100])]);
        assert_eq!(resources(&file[..0x440]), None);
        assert_eq!(resources(b"not a program"), None);
    }
}
