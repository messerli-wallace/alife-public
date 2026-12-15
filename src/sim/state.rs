//! Simulation checkpoints.
//!
//! A dump is a framed binary file: a magic line, then named sections. Every
//! section is `u32 name_len | name | u64 len | bytes`. Reloading requires a
//! `Sim` built with the same `SimConfig` (same slot count, genome capacity,
//! field size), because the buffers are sized from it; only the dynamic state is
//! restored.
//!
//! Deliberately *not* saved: the delta accumulator (one tick of deposits, whose
//! loss is a rounding error) and the cell/hash scratch buffers (rebuilt from the
//! particles every tick).

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::sync::mpsc;

use crate::sim::Sim;

const MAGIC: &[u8; 8] = b"ALIFESV1";

impl Sim {
    /// Copy one buffer back to the host.
    fn read_buffer(device: &wgpu::Device, queue: &wgpu::Queue, buf: &wgpu::Buffer) -> Vec<u8> {
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("state_read"),
            size: buf.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("state_read"),
        });
        enc.copy_buffer_to_buffer(buf, 0, &staging, 0, buf.size());
        queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        let out = match slice.get_mapped_range() {
            Ok(d) => d.to_vec(),
            Err(_) => Vec::new(),
        };
        staging.unmap();
        out
    }

    fn write_section<W: Write>(w: &mut W, name: &str, bytes: &[u8]) -> std::io::Result<()> {
        w.write_all(&(name.len() as u32).to_le_bytes())?;
        w.write_all(name.as_bytes())?;
        w.write_all(&(bytes.len() as u64).to_le_bytes())?;
        w.write_all(bytes)?;
        Ok(())
    }

    /// Dump the whole dynamic state to `path`.
    pub fn save_state(&mut self, path: &str) -> std::io::Result<()> {
        let tick = self.params.tick as u64;
        let time = self.params.time;

        let mut w = BufWriter::new(File::create(path)?);
        w.write_all(MAGIC)?;
        Self::write_section(&mut w, "tick", &tick.to_le_bytes())?;
        Self::write_section(&mut w, "time", &time.to_le_bytes())?;

        let parts = Self::read_buffer(&self.device, &self.queue, &self.particles);
        Self::write_section(&mut w, "particles", &parts)?;
        let genomes = Self::read_buffer(&self.device, &self.queue, &self.genomes);
        Self::write_section(&mut w, "genomes", &genomes)?;
        let refs = Self::read_buffer(&self.device, &self.queue, &self.genome_refs);
        Self::write_section(&mut w, "genome_refs", &refs)?;
        let gfree = Self::read_buffer(&self.device, &self.queue, &self.genome_free);
        Self::write_section(&mut w, "genome_free", &gfree)?;
        let pfree = Self::read_buffer(&self.device, &self.queue, &self.pfree);
        Self::write_section(&mut w, "pfree", &pfree)?;
        let counters = Self::read_buffer(&self.device, &self.queue, &self.counters);
        Self::write_section(&mut w, "counters", &counters)?;
        let field = Self::read_buffer(&self.device, &self.queue, &self.field);
        Self::write_section(&mut w, "field", &field)?;
        let hidden = Self::read_buffer(&self.device, &self.queue, &self.hidden);
        Self::write_section(&mut w, "hidden", &hidden)?;
        let gate = Self::read_buffer(&self.device, &self.queue, &self.gate);
        Self::write_section(&mut w, "gate", &gate)?;
        let chem = Self::read_buffer(&self.device, &self.queue, &self.chem);
        Self::write_section(&mut w, "chem", &chem)?;
        let range = Self::read_buffer(&self.device, &self.queue, &self.sense_range);
        Self::write_section(&mut w, "sense_range", &range)?;
        let aim = Self::read_buffer(&self.device, &self.queue, &self.aim);
        Self::write_section(&mut w, "aim", &aim)?;
        let pop = Self::read_buffer(&self.device, &self.queue, &self.population);
        Self::write_section(&mut w, "population", &pop)?;
        w.flush()?;
        Ok(())
    }

    /// Restore a dump made by [`Sim::save_state`] into this sim.
    ///
    /// The sim must have been built with the same `SimConfig`; section lengths
    /// are checked against the buffers and a mismatch is reported rather than
    /// silently truncated.
    pub fn load_state(&mut self, path: &str) -> std::io::Result<()> {
        let mut r = BufReader::new(File::open(path)?);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "not an alife state file",
            ));
        }
        loop {
            let mut len4 = [0u8; 4];
            if r.read_exact(&mut len4).is_err() {
                break; // clean end of file
            }
            let nlen = u32::from_le_bytes(len4) as usize;
            let mut name = vec![0u8; nlen];
            r.read_exact(&mut name)?;
            let mut len8 = [0u8; 8];
            r.read_exact(&mut len8)?;
            let blen = u64::from_le_bytes(len8) as usize;
            let mut data = vec![0u8; blen];
            r.read_exact(&mut data)?;
            let name = String::from_utf8_lossy(&name).to_string();

            let (buf, expected): (&wgpu::Buffer, u64) = match name.as_str() {
                "particles" => (&self.particles, self.particles.size()),
                "genomes" => (&self.genomes, self.genomes.size()),
                "genome_refs" => (&self.genome_refs, self.genome_refs.size()),
                "genome_free" => (&self.genome_free, self.genome_free.size()),
                "pfree" => (&self.pfree, self.pfree.size()),
                "counters" => (&self.counters, self.counters.size()),
                "field" => (&self.field, self.field.size()),
                "hidden" => (&self.hidden, self.hidden.size()),
                "gate" => (&self.gate, self.gate.size()),
                "chem" => (&self.chem, self.chem.size()),
                "sense_range" => (&self.sense_range, self.sense_range.size()),
                "aim" => (&self.aim, self.aim.size()),
                "population" => (&self.population, self.population.size()),
                "tick" => {
                    let mut b = [0u8; 8];
                    b.copy_from_slice(&data);
                    self.params.tick = u64::from_le_bytes(b) as u32;
                    continue;
                }
                "time" => {
                    let mut b = [0u8; 4];
                    b.copy_from_slice(&data);
                    self.params.time = f32::from_le_bytes(b);
                    continue;
                }
                _ => continue,
            };
            if data.len() as u64 != expected {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "section {name}: {} bytes, buffer is {expected} (config mismatch)",
                        data.len()
                    ),
                ));
            }
            self.queue.write_buffer(buf, 0, &data);
        }
        Ok(())
    }
}
