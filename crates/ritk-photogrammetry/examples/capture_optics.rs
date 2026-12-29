//! Compare this identical driver on the base and candidate revisions.
//! Keep input creation and verification outside the timed loop.
use consus_raster::jpeg;
use ritk_photogrammetry::capture::Photo;
use std::{fs, hint::black_box, time::Instant};

fn main() -> Result<(), String> {
    let bare = jpeg::encode_gray(&vec![128; 1536 * 1152], 1536, 1152, 95)
        .map_err(|e| e.to_string())?;
    let root = b"II*\0\x08\0\0\0\x01\0\x10\x01\x02\0\x04\0\0\0Z12\0\0\0\0\0";
    let mut model = vec![255, 216, 255, 225, 0, 34];
    model.extend_from_slice(b"Exif\0\0");
    model.extend_from_slice(root);
    model.extend_from_slice(&bare[2..]);
    let path = std::env::temp_dir().join(format!("capture_optics_{}.jpg", std::process::id()));
    let mut file = fs::File::create_new(&path).map_err(|e| e.to_string())?;
    let run = (|| -> Result<(), String> {
        use std::io::{Seek, Write};
        println!("case,round,ns_per_photo");
        for (case, bytes) in [("none", bare), ("model", model)] {
            file.rewind().map_err(|e| e.to_string())?;
            file.write_all(&bytes).map_err(|e| e.to_string())?;
            file.flush().map_err(|e| e.to_string())?;
            let photo = Photo::read(&path, 1152)?;
            assert_eq!(photo.rgb.dimensions(), (1152, 864));
            eprintln!("{case} model {:?}", photo.model);
            drop(photo);
            for round in 0..15 {
                let start = Instant::now();
                for _ in 0..8 {
                    drop(black_box(Photo::read(&path, 1152)?));
                }
                println!("{case},{round},{}", start.elapsed().as_nanos() / 8);
            }
        }
        Ok(())
    })();
    drop(file);
    fs::remove_file(&path).map_err(|e| e.to_string())?;
    run
}
