//! The Leopard codecs behind [`ReedSolomon`]: which codec a shape gets, and the calls of a block. The unit
//! tests of the crate compare the bytes of these codecs with the records of the Go package.

#[allow(dead_code)] // Every test file uses a part of the shared generator.
mod common;

use common::Rand;
use reedsolomon::{gf65536, CodecKind, Error, Options, ReedSolomon};

fn codec(data: usize, parity: usize, kind: CodecKind) -> Result<ReedSolomon, Error> {
    ReedSolomon::with_options(data, parity, &Options::new().codec(kind))
}

/// A shape of more than 256 shards gets the codec of GF(2^16), and a smaller one gets the codec that the
/// options name. A shape without parity shards keeps the matrix codec.
#[test]
fn the_shape_and_the_options_choose_the_codec() {
    use CodecKind::{Auto, Leopard, Leopard16};
    for (data, parity, kind, name) in [
        (300, 20, Auto, "leopard16"),
        (300, 20, Leopard, "leopard16"),
        (12, 4, Leopard16, "leopard16"),
        (12, 4, Leopard, "leopard8"),
    ] {
        let rs = codec(data, parity, kind).unwrap();
        assert_eq!(rs.kernel_name(), name, "{data}x{parity} {kind:?}");
        assert_eq!(rs.shard_size_multiple(), 64);
        assert_eq!(rs.matrix_row(0), None);
    }
    for (parity, kind) in [(4, Auto), (0, Leopard), (0, Leopard16)] {
        let rs = codec(12, parity, kind).unwrap();
        assert_eq!(rs.shard_size_multiple(), 1);
        assert_eq!(rs.matrix_row(0).unwrap().len(), 12);
    }
    // The parity shards count as the next power of two, which passes the 256 elements of the field.
    assert_eq!(codec(200, 50, Leopard).err(), Some(Error::UnsupportedShape));
    assert_eq!(
        codec(40_000, 30_000, Auto).err(),
        Some(Error::TooManyShards)
    );
}

/// A block goes through every call: split, encode, verify, the three rebuilds and join.
#[test]
fn a_block_survives_the_loss_of_its_shards() {
    for (data, parity, kind) in [
        (12, 4, CodecKind::Leopard),
        (5, 9, CodecKind::Leopard),
        (12, 4, CodecKind::Leopard16),
        (257, 31, CodecKind::Auto),
    ] {
        let rs = codec(data, parity, kind).unwrap();
        let mut object = vec![0u8; data * 200 + 1];
        Rand { state: 5 }.fill(&mut object);
        let mut buf = vec![0xA5; rs.split_buffer_len(object.len())];
        buf[..object.len()].copy_from_slice(&object);
        let mut shards = rs.split(&mut buf, object.len()).unwrap();
        assert!(shards.iter().all(|shard| shard.len() == 256));
        rs.encode(&mut shards).unwrap();
        let block: Vec<Vec<u8>> = shards.iter().map(|shard| shard.to_vec()).collect();
        let refs: Vec<&[u8]> = block.iter().map(Vec::as_slice).collect();
        assert_eq!(rs.verify(&refs), Ok(true));
        let mut broken = block.clone();
        broken[data + parity - 1][255] ^= 1;
        let broken: Vec<&[u8]> = broken.iter().map(Vec::as_slice).collect();
        assert_eq!(rs.verify(&broken), Ok(false));

        // One data shard and as many shards from the end as the shape still can lose.
        let total = data + parity;
        let lost: Vec<usize> = std::iter::once(0)
            .chain(total - (parity - 1)..total)
            .collect();
        let mut missing: Vec<Option<Vec<u8>>> = block.iter().cloned().map(Some).collect();
        lost.iter().for_each(|&index| missing[index] = None);
        let mut data_only = missing.clone();
        rs.reconstruct_data(&mut data_only).unwrap();
        assert!(data_only[..data].iter().flatten().eq(&block[..data]));
        assert_eq!(data_only[total - 1], None);
        let mut some = missing.clone();
        rs.reconstruct_some(&mut some, &vec![true; data]).unwrap();
        assert!(some == data_only);
        rs.reconstruct(&mut missing).unwrap();
        assert!(missing.iter().flatten().eq(&block));

        let mut joined = vec![0u8; object.len()];
        rs.join(&mut joined, &refs, object.len()).unwrap();
        assert!(joined == object);
    }
}

/// A Leopard codec refuses a shard size that is no multiple of 64, and the calls that need a matrix.
#[test]
fn a_leopard_codec_names_what_it_cannot_do() {
    let rs = codec(4, 2, CodecKind::Leopard).unwrap();
    let block = vec![vec![1u8; 65]; 6];
    let refs: Vec<&[u8]> = block.iter().map(Vec::as_slice).collect();
    assert_eq!(rs.verify(&refs), Err(Error::InvalidShardSize));
    let mut missing: Vec<Option<Vec<u8>>> = block.iter().cloned().map(Some).collect();
    missing[0] = None;
    assert_eq!(rs.reconstruct(&mut missing), Err(Error::InvalidShardSize));
    let mut parity = vec![vec![0u8; 64]; 2];
    let mut parity: Vec<&mut [u8]> = parity.iter_mut().map(Vec::as_mut_slice).collect();
    assert_eq!(
        rs.encode_idx(&[1; 64], 0, &mut parity),
        Err(Error::NotSupported)
    );
    assert_eq!(rs.update(&[], &[], &mut parity), Err(Error::NotSupported));
    assert_eq!(rs.decode_idx(&mut [], &[], &[]), Err(Error::NotSupported));
    assert_eq!(rs.merge_decoded(&mut [], &[]), Err(Error::NotSupported));
}

/// The slice multiply of GF(2^16) gives the product of every element.
#[test]
fn the_slice_multiply_agrees_with_the_multiply_of_elements() {
    let mut input = [0u8; 192];
    Rand { state: 3 }.fill(&mut input);
    let element = |bytes: &[u8], unit: usize, i: usize| {
        u16::from_le_bytes([bytes[unit * 64 + i], bytes[unit * 64 + 32 + i]])
    };
    for scalar in [0, 1, 2, 0x8001, 0xffff] {
        let mut output = [0x5a; 192];
        gf65536::multiply_slice_add(scalar, &input, &mut output);
        for (unit, i) in (0..3).flat_map(|unit| (0..32).map(move |i| (unit, i))) {
            let product = gf65536::multiply(scalar, element(&input, unit, i));
            assert_eq!(element(&output, unit, i), 0x5a5a ^ product);
        }
    }
}
