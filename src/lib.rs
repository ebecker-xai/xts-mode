#![no_std]

/*!
[XTS block mode] implementation in Rust.

Currently this implementation supports only ciphers with 128-bit (16-byte)
block size (distinct from key size). Note that AES-256 uses 128-bit blocks,
so it is supported by this crate. If you require other block sizes, feel free
to open an issue, but notice that only XTS-AES has been standardized and the
AES standard supports only 128-bit blocks.

[XTS block mode]: https://en.wikipedia.org/wiki/Disk_encryption_theory#XEX-based_tweaked-codebook_mode_with_ciphertext_stealing_(XTS)

# Security warnings

This crate has never been independently audited, use at your own risk.

All of the usual caveats of XTS apply to this crate, and its only intended
usage is disk (sector-based storage) encryption. Some of these caveats:

- It has no authentication tags, so an adversary with write access may be able
  to randomize blocks.
- An adversary with read-write access may be able to reset blocks to a previous
  value they have seen.
- It's deterministic, so passive observers may be able to infer when each block
  has changed.

I recommend reading more about XTS weaknesses before using it.

# Examples:

Encrypting and decrypting multiple sectors at a time:
```
use aes::Aes128;
use aes::cipher::{Array, KeyInit, consts::{U16, U32}};
use xts_mode::{Xts128, get_tweak_default};

// Load encryption key
let key: Array<u8, U32> = Array([1; 32]);
let plaintext = [5; 0x400];

// Load data to be encrypted
let mut buffer = plaintext.to_owned();

let (key_1, key_2) = key.split::<U16>();
let cipher_1 = Aes128::new(&key_1);
let cipher_2 = Aes128::new(&key_2);

let xts = Xts128::<Aes128>::new(cipher_1, cipher_2);

let sector_size = 0x200;
let first_sector_index = 0;

// Encrypt data in the buffer
xts.encrypt_area(&mut buffer, sector_size, first_sector_index, get_tweak_default);

// Decrypt data in the buffer
xts.decrypt_area(&mut buffer, sector_size, first_sector_index, get_tweak_default);

assert_eq!(&buffer[..], &plaintext[..]);
```

AES-256 works too:
```
use aes::Aes256;
use aes::cipher::{Array, KeyInit, consts::{U32, U64}};
use xts_mode::{Xts128, get_tweak_default};

// Load the encryption key
let key: Array<u8, U64> = Array([1; 64]);
let plaintext = [5; 0x400];

// Load the data to be encrypted
let mut buffer = plaintext.to_owned();

let (key_1, key_2) = key.split::<U32>();
let cipher_1 = Aes256::new(&key_1);
let cipher_2 = Aes256::new(&key_2);

let xts = Xts128::<Aes256>::new(cipher_1, cipher_2);

let sector_size = 0x200;
let first_sector_index = 0;

xts.encrypt_area(&mut buffer, sector_size, first_sector_index, get_tweak_default);

xts.decrypt_area(&mut buffer, sector_size, first_sector_index, get_tweak_default);

assert_eq!(&buffer[..], &plaintext[..]);
```

Encrypting and decrypting a single sector:
```
use aes::Aes128;
use aes::cipher::{Array, KeyInit, consts::{U16, U32}};
use xts_mode::{Xts128, get_tweak_default};

// Load encryption key
let key: Array<u8, U32> = Array([1; 32]);

let plaintext = [5; 0x200];

// Load data to be encrypted
let mut buffer = plaintext.to_owned();

let (key_1, key_2) = key.split::<U16>();
let cipher_1 = Aes128::new(&key_1);
let cipher_2 = Aes128::new(&key_2);

let xts = Xts128::<Aes128>::new(cipher_1, cipher_2);

let tweak = get_tweak_default(0); // 0 is the sector index

// Encrypt data in the buffer
xts.encrypt_sector(&mut buffer, tweak);

// Decrypt data in the buffer
xts.decrypt_sector(&mut buffer, tweak);

assert_eq!(&buffer[..], &plaintext[..]);
```

Decrypting a [NCA](https://switchbrew.org/wiki/NCA_Format) (nintendo content archive) header:
```
use aes::Aes128;
use aes::cipher::{Array, KeyInit, consts::{U16, U32}};
use xts_mode::Xts128;

pub fn get_nintendo_tweak(sector_index: u128) -> Array<u8, U16> {
    Array(sector_index.to_be_bytes())
}

// Load header key
let header_key: Array<u8, U32> = Array([0; 0x20]);

// Read header to be decrypted into buffer
let mut buffer = vec![0; 0xC00];

let (header_key_1, header_key_2) = header_key.split::<U16>();
let cipher_1 = Aes128::new(&header_key_1);
let cipher_2 = Aes128::new(&header_key_2);

let xts = Xts128::new(cipher_1, cipher_2);

// Decrypt the first 0x400 bytes of the header in 0x200 sections
xts.decrypt_area(&mut buffer[0..0x400], 0x200, 0, get_nintendo_tweak);

let magic = &buffer[0x200..0x204];
# if false { // Removed from tests as we're not decrypting an actual NCA
assert_eq!(magic, b"NCA3"); // In older NCA versions the section index used in header encryption was different
# }

// Decrypt the rest of the header
xts.decrypt_area(&mut buffer[0x400..0xC00], 0x200, 2, get_nintendo_tweak);
```
*/

use core::convert::TryFrom;

pub use cipher::array::{self, Array};
use cipher::consts::U16;
use cipher::inout::InOutBuf;
use cipher::typenum::Unsigned;
use cipher::{
    BlockCipherDecBackend, BlockCipherDecClosure, BlockCipherDecrypt, BlockCipherEncBackend,
    BlockCipherEncClosure, BlockCipherEncrypt, BlockSizeUser, ParBlocks,
};

const BLOCK_SIZE: usize = 16;
const TWEAK_BATCH: usize = 64;

/// Xts128 block cipher. Does not implement implement BlockMode due to XTS differences detailed
/// [here](https://github.com/RustCrypto/block-ciphers/issues/48#issuecomment-574440662).
pub struct Xts128<C> {
    /// This cipher is actually used to encrypt the blocks.
    cipher_1: C,
    /// This cipher is used only to compute the tweak at each sector start.
    cipher_2: C,
}

impl<C> Xts128<C>
where
    C: BlockSizeUser<BlockSize = U16>,
{
    /// Creates a new Xts128 using two cipher instances: the first one's used to encrypt the blocks
    /// and the second one to compute the tweak at the start of each sector.
    ///
    /// Usually both ciphers are the same algorithm, the key is stored as double sized (256 bits for Aes128).
    /// When using, the key is split in half, the first half used for cipher_1 and the other for cipher_2.
    ///
    /// If you require support for different cipher types, or block sizes different than 16 bytes,
    /// open an issue.
    pub fn new(cipher_1: C, cipher_2: C) -> Xts128<C> {
        Xts128 { cipher_1, cipher_2 }
    }
}

impl<C> Xts128<C>
where
    C: BlockSizeUser<BlockSize = U16> + BlockCipherEncrypt,
{
    /// Encrypts a single sector in place using the given tweak.
    ///
    /// # Panics
    /// - If there's less than a single block in the sector.
    pub fn encrypt_sector(&self, sector: &mut [u8], mut tweak: Array<u8, U16>) {
        assert!(
            sector.len() >= BLOCK_SIZE,
            "AES-XTS needs at least one complete block in each sector"
        );

        // Compute tweak
        self.cipher_2.encrypt_block(&mut tweak);

        self.cipher_1.encrypt_with_backend(SectorEncClosure {
            initial_tweak: u128::from_le_bytes(tweak.0),
            sector,
        });
    }

    /// Encrypts a whole area in place, usually consisting of multiple sectors.
    ///
    /// The tweak is computed at the start of every sector using get_tweak_fn(sector_index).
    /// `get_tweak_fn` is usually `get_tweak_default`.
    ///
    /// # Panics
    /// - If there's less than a single block in the last sector.
    pub fn encrypt_area(
        &self,
        area: &mut [u8],
        sector_size: usize,
        first_sector_index: u128,
        get_tweak_fn: impl Fn(u128) -> Array<u8, U16>,
    ) {
        assert!(sector_size != 0, "sector size cannot be zero");
        if area.is_empty() {
            return;
        }

        let full_sectors = area.len() / sector_size;
        let (full_area, remainder) = area.split_at_mut(full_sectors * sector_size);

        if full_sectors > 0 {
            assert!(
                sector_size >= BLOCK_SIZE,
                "AES-XTS needs at least one complete block in each sector"
            );

            let mut tweaks = [Array([0u8; BLOCK_SIZE]); TWEAK_BATCH];
            let batch_bytes = sector_size.saturating_mul(TWEAK_BATCH);
            let mut sector_offset = 0usize;

            for batch in full_area.chunks_mut(batch_bytes) {
                let n = batch.len() / sector_size;
                for (j, tw) in tweaks[..n].iter_mut().enumerate() {
                    let idx = u128::try_from(sector_offset + j)
                        .expect("usize cannot be bigger than u128")
                        + first_sector_index;
                    *tw = get_tweak_fn(idx);
                }
                self.cipher_2.encrypt_blocks(&mut tweaks[..n]);
                self.cipher_1.encrypt_with_backend(AreaEncClosure {
                    sector_size,
                    initial_tweaks: &tweaks[..n],
                    area: batch,
                });
                sector_offset += n;
            }
        }

        if !remainder.is_empty() {
            let tweak = get_tweak_fn(
                u128::try_from(full_sectors).expect("usize cannot be bigger than u128")
                    + first_sector_index,
            );
            self.encrypt_sector(remainder, tweak);
        }
    }
}

impl<C> Xts128<C>
where
    C: BlockSizeUser<BlockSize = U16> + BlockCipherEncrypt + BlockCipherDecrypt,
{
    /// Decrypts a single sector in place using the given tweak.
    ///
    /// # Panics
    /// - If there's less than a single block in the sector.
    pub fn decrypt_sector(&self, sector: &mut [u8], mut tweak: Array<u8, U16>) {
        assert!(
            sector.len() >= BLOCK_SIZE,
            "AES-XTS needs at least one complete block in each sector"
        );

        // Compute tweak
        self.cipher_2.encrypt_block(&mut tweak);

        self.cipher_1.decrypt_with_backend(SectorDecClosure {
            initial_tweak: u128::from_le_bytes(tweak.0),
            sector,
        });
    }

    /// Decrypts a whole area in place, usually consisting of multiple sectors.
    ///
    /// The tweak is computed at the start of every sector using get_tweak_fn(sector_index).
    /// `get_tweak_fn` is usually `get_tweak_default`.
    ///
    /// # Panics
    /// - If there's less than a single block in the last sector.
    pub fn decrypt_area(
        &self,
        area: &mut [u8],
        sector_size: usize,
        first_sector_index: u128,
        get_tweak_fn: impl Fn(u128) -> Array<u8, U16>,
    ) {
        assert!(sector_size != 0, "sector size cannot be zero");
        if area.is_empty() {
            return;
        }

        let full_sectors = area.len() / sector_size;
        let (full_area, remainder) = area.split_at_mut(full_sectors * sector_size);

        if full_sectors > 0 {
            assert!(
                sector_size >= BLOCK_SIZE,
                "AES-XTS needs at least one complete block in each sector"
            );

            let mut tweaks = [Array([0u8; BLOCK_SIZE]); TWEAK_BATCH];
            let batch_bytes = sector_size.saturating_mul(TWEAK_BATCH);
            let mut sector_offset = 0usize;

            for batch in full_area.chunks_mut(batch_bytes) {
                let n = batch.len() / sector_size;
                for (j, tw) in tweaks[..n].iter_mut().enumerate() {
                    let idx = u128::try_from(sector_offset + j)
                        .expect("usize cannot be bigger than u128")
                        + first_sector_index;
                    *tw = get_tweak_fn(idx);
                }
                self.cipher_2.encrypt_blocks(&mut tweaks[..n]);
                self.cipher_1.decrypt_with_backend(AreaDecClosure {
                    sector_size,
                    initial_tweaks: &tweaks[..n],
                    area: batch,
                });
                sector_offset += n;
            }
        }

        if !remainder.is_empty() {
            let tweak = get_tweak_fn(
                u128::try_from(full_sectors).expect("usize cannot be bigger than u128")
                    + first_sector_index,
            );
            self.decrypt_sector(remainder, tweak);
        }
    }
}

/// This is the default way to get the tweak, which just consists of separating the sector_index
/// in an array of 16 bytes in little endian byte order. May be called to get the tweak for every
/// sector or passed directly to `(en/de)crypt_area`, which will basically do that.
pub fn get_tweak_default(sector_index: u128) -> Array<u8, U16> {
    Array(sector_index.to_le_bytes())
}

#[inline(always)]
fn gf_mul(tweak: u128) -> u128 {
    let carry = (tweak >> 127).wrapping_neg() & 0x87;
    (tweak << 1) ^ carry
}

#[inline(always)]
fn xor_block(block: [u8; BLOCK_SIZE], tweak: u128) -> [u8; BLOCK_SIZE] {
    (u128::from_le_bytes(block) ^ tweak).to_le_bytes()
}

#[inline(always)]
fn encrypt_sector_with_backend<B: BlockCipherEncBackend<BlockSize = U16>>(
    backend: &B,
    mut tweak: u128,
    sector: &mut [u8],
) {
    let (mut blocks, tail) = InOutBuf::from(sector).into_chunks::<U16>();

    {
        let mut cur = blocks.reborrow();
        if B::ParBlocksSize::USIZE > 1 && cur.len() >= B::ParBlocksSize::USIZE {
            let mut tweaks = ParBlocks::<B>::default();
            let (par_chunks, rem) = cur.into_chunks::<B::ParBlocksSize>();
            for mut chunk in par_chunks {
                let out = chunk.get_out();
                for (b, tw) in out.iter_mut().zip(tweaks.iter_mut()) {
                    tw.0 = tweak.to_le_bytes();
                    b.0 = xor_block(b.0, tweak);
                    tweak = gf_mul(tweak);
                }
                backend.encrypt_par_blocks_inplace(out);
                for (b, tw) in out.iter_mut().zip(tweaks.iter()) {
                    b.0 = xor_block(b.0, u128::from_le_bytes(tw.0));
                }
            }
            cur = rem;
        }

        for mut blk in cur {
            let out = blk.get_out();
            out.0 = xor_block(out.0, tweak);
            backend.encrypt_block_inplace(out);
            out.0 = xor_block(out.0, tweak);
            tweak = gf_mul(tweak);
        }
    }

    if !tail.is_empty() {
        let r = tail.len();
        let tail_out = tail.into_out();
        let last_block = blocks
            .get_out()
            .last_mut()
            .expect("sector.len() >= 16 guarantees at least one full block");

        let mut stolen = last_block.0;
        let mut tail_in = [0u8; BLOCK_SIZE];
        tail_in[..r].copy_from_slice(tail_out);
        tail_out.copy_from_slice(&stolen[..r]);
        stolen[..r].copy_from_slice(&tail_in[..r]);

        let mut x = Array(xor_block(stolen, tweak));
        backend.encrypt_block_inplace(&mut x);
        last_block.0 = xor_block(x.0, tweak);
    }
}

#[inline(always)]
fn decrypt_sector_with_backend<B: BlockCipherDecBackend<BlockSize = U16>>(
    backend: &B,
    mut tweak: u128,
    sector: &mut [u8],
) {
    let rem_len = sector.len() % BLOCK_SIZE;
    let full_bytes = if rem_len == 0 {
        sector.len()
    } else {
        sector.len() - rem_len - BLOCK_SIZE
    };

    let (full_sector, cts_sector) = sector.split_at_mut(full_bytes);
    let (mut blocks, _) = InOutBuf::from(full_sector).into_chunks::<U16>();

    if B::ParBlocksSize::USIZE > 1 && blocks.len() >= B::ParBlocksSize::USIZE {
        let mut tweaks = ParBlocks::<B>::default();
        let (par_chunks, rem) = blocks.into_chunks::<B::ParBlocksSize>();
        for mut chunk in par_chunks {
            let out = chunk.get_out();
            for (b, tw) in out.iter_mut().zip(tweaks.iter_mut()) {
                tw.0 = tweak.to_le_bytes();
                b.0 = xor_block(b.0, tweak);
                tweak = gf_mul(tweak);
            }
            backend.decrypt_par_blocks_inplace(out);
            for (b, tw) in out.iter_mut().zip(tweaks.iter()) {
                b.0 = xor_block(b.0, u128::from_le_bytes(tw.0));
            }
        }
        blocks = rem;
    }

    for mut blk in blocks {
        let out = blk.get_out();
        out.0 = xor_block(out.0, tweak);
        backend.decrypt_block_inplace(out);
        out.0 = xor_block(out.0, tweak);
        tweak = gf_mul(tweak);
    }

    if rem_len != 0 {
        let t_prev = tweak;
        let t_last = gf_mul(t_prev);

        let (penult, partial) = cts_sector.split_at_mut(BLOCK_SIZE);
        let mut c_penult = [0u8; BLOCK_SIZE];
        c_penult.copy_from_slice(penult);

        let mut pp = Array(xor_block(c_penult, t_last));
        backend.decrypt_block_inplace(&mut pp);
        let pp = xor_block(pp.0, t_last);

        let mut reconstructed = pp;
        reconstructed[..rem_len].copy_from_slice(partial);

        let mut p_penult = Array(xor_block(reconstructed, t_prev));
        backend.decrypt_block_inplace(&mut p_penult);
        let p_penult = xor_block(p_penult.0, t_prev);

        penult.copy_from_slice(&p_penult);
        partial.copy_from_slice(&pp[..rem_len]);
    }
}

struct SectorEncClosure<'a> {
    initial_tweak: u128,
    sector: &'a mut [u8],
}

impl BlockSizeUser for SectorEncClosure<'_> {
    type BlockSize = U16;
}

impl BlockCipherEncClosure for SectorEncClosure<'_> {
    #[inline(always)]
    fn call<B: BlockCipherEncBackend<BlockSize = U16>>(self, backend: &B) {
        encrypt_sector_with_backend(backend, self.initial_tweak, self.sector);
    }
}

struct SectorDecClosure<'a> {
    initial_tweak: u128,
    sector: &'a mut [u8],
}

impl BlockSizeUser for SectorDecClosure<'_> {
    type BlockSize = U16;
}

impl BlockCipherDecClosure for SectorDecClosure<'_> {
    #[inline(always)]
    fn call<B: BlockCipherDecBackend<BlockSize = U16>>(self, backend: &B) {
        decrypt_sector_with_backend(backend, self.initial_tweak, self.sector);
    }
}

struct AreaEncClosure<'a> {
    sector_size: usize,
    initial_tweaks: &'a [Array<u8, U16>],
    area: &'a mut [u8],
}

impl BlockSizeUser for AreaEncClosure<'_> {
    type BlockSize = U16;
}

impl BlockCipherEncClosure for AreaEncClosure<'_> {
    #[inline(always)]
    fn call<B: BlockCipherEncBackend<BlockSize = U16>>(self, backend: &B) {
        for (init_tw, sector) in self
            .initial_tweaks
            .iter()
            .zip(self.area.chunks_exact_mut(self.sector_size))
        {
            encrypt_sector_with_backend(backend, u128::from_le_bytes(init_tw.0), sector);
        }
    }
}

struct AreaDecClosure<'a> {
    sector_size: usize,
    initial_tweaks: &'a [Array<u8, U16>],
    area: &'a mut [u8],
}

impl BlockSizeUser for AreaDecClosure<'_> {
    type BlockSize = U16;
}

impl BlockCipherDecClosure for AreaDecClosure<'_> {
    #[inline(always)]
    fn call<B: BlockCipherDecBackend<BlockSize = U16>>(self, backend: &B) {
        for (init_tw, sector) in self
            .initial_tweaks
            .iter()
            .zip(self.area.chunks_exact_mut(self.sector_size))
        {
            decrypt_sector_with_backend(backend, u128::from_le_bytes(init_tw.0), sector);
        }
    }
}
