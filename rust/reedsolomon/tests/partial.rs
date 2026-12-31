//! The calls that code a part of a block, and calls on several threads. Each must give the bytes of one call for the
//! whole block. `options.rs` and `vectors.rs` compare that call with the Go package.

mod common;

use common::{Rand, refs, views, without};
use reed_solomon_mlir::{CodecKind, Error, Options, ReedSolomon, Shard, gf256};

const SHAPES: [(usize, usize); 6] = [(1, 1), (4, 2), (2, 7), (8, 4), (12, 11), (17, 3)];

/// Around the passes of the kernels, and one length that several threads share.
const SIZES: [usize; 5] = [1, 63, 64, 1000, 70_001];

fn encoded(rs: &ReedSolomon, size: usize) -> Vec<Vec<u8>> {
    let mut rand = Rand {
        state: (rs.data_shards() * 1000 + rs.parity_shards() * 7 + size) as u64,
    };
    let mut shards = rand.shards(rs.total_shards(), size);
    rs.encode(&mut views(&mut shards)).unwrap();
    shards
}

fn each_block(mut check: impl FnMut(&ReedSolomon, usize, &[Vec<u8>])) {
    for (data, parity) in SHAPES {
        let rs = ReedSolomon::new(data, parity).unwrap();
        for size in SIZES {
            check(&rs, size, &encoded(&rs, size));
        }
    }
}

/// The data shards can come in any order.
#[test]
fn encode_idx_adds_up_to_an_encode() {
    each_block(|rs, size, block| {
        let (data, want) = block.split_at(rs.data_shards());
        let mut parity = vec![vec![0u8; size]; rs.parity_shards()];
        for index in (0..data.len()).rev() {
            rs.encode_idx(&data[index], index, &mut views(&mut parity))
                .unwrap();
        }
        assert!(parity == want, "{rs:?} size {size}");
    });
}

/// An update must not change either version of the data.
#[test]
fn update_gives_the_parity_of_the_changed_block() {
    each_block(|rs, size, block| {
        let count = rs.data_shards();
        let (old, parity) = block.split_at(count);
        let mut changed = block.to_vec();
        let mut new: Vec<Vec<u8>> = vec![Vec::new(); count];
        for index in (0..count).step_by(3) {
            changed[index].iter_mut().for_each(|byte| *byte = !*byte);
            new[index] = changed[index].clone();
        }
        rs.encode(&mut views(&mut changed)).unwrap();

        let mut parity = parity.to_vec();
        rs.update(&refs(old), &refs(&new), &mut views(&mut parity))
            .unwrap();
        assert!(parity == changed[count..], "{rs:?} size {size}");
    });
}

/// `reconstruct_some` rebuilds only what the list marks.
#[test]
fn reconstruct_some_fills_only_what_is_required() {
    each_block(|rs, size, block| {
        let lost: Vec<usize> = (0..rs.total_shards())
            .step_by(2)
            .take(rs.parity_shards())
            .collect();
        for &wanted in &lost {
            let mut shards = without(block, &lost);
            let mut required = vec![false; rs.total_shards()];
            required[wanted] = true;
            rs.reconstruct_some(&mut shards, &required).unwrap();
            for &index in &lost {
                let want = (index == wanted).then(|| block[index].clone());
                assert!(shards[index] == want, "{rs:?} size {size} shard {index}");
            }
        }
    });
}

/// A block comes back from its shards one by one, and from two halves that are merged.
#[test]
fn decode_idx_adds_up_to_a_rebuild() {
    each_block(|rs, size, block| {
        let (total, count) = (rs.total_shards(), rs.data_shards());
        let lost: Vec<usize> = (0..total).step_by(2).take(rs.parity_shards()).collect();
        let expected: Vec<bool> = (0..total).map(|index| !lost.contains(&index)).collect();
        let present: Vec<usize> = (0..total).filter(|&index| expected[index]).collect();
        let decode = |indices: &[usize]| {
            let mut rebuilt = vec![vec![0u8; size]; total];
            for &index in indices {
                let mut input = vec![None; total];
                input[index] = Some(&block[index][..]);
                let mut dst: Vec<Option<&mut [u8]>> = rebuilt
                    .iter_mut()
                    .zip(&expected)
                    .map(|(shard, &have)| (!have).then_some(&mut shard[..]))
                    .collect();
                rs.decode_idx(&mut dst, &expected, &input).unwrap();
            }
            rebuilt
        };
        let whole = decode(&present);
        let (head, tail) = present.split_at(count / 2);
        let (mut head, tail) = (decode(head), decode(tail));
        let input: Vec<Option<&[u8]>> = tail.iter().map(|shard| Some(&shard[..])).collect();
        let mut dst: Vec<Option<&mut [u8]>> = head.iter_mut().map(|s| Some(&mut s[..])).collect();
        rs.merge_decoded(&mut dst, &input).unwrap();
        for &index in &lost {
            assert!(whole[index] == block[index], "{rs:?} size {size}: {index}");
            assert!(head[index] == block[index], "{rs:?} size {size}: {index}");
        }
    });
}

/// Arguments that do not fit are errors.
#[test]
fn partial_calls_report_what_does_not_fit() {
    let rs = ReedSolomon::new(4, 2).unwrap();
    let shard = [1u8; 64];
    let mut parity = vec![vec![0u8; 64]; 2];
    let mut short = vec![vec![0u8; 63]; 2];
    let encode = |index, parity: &mut [Vec<u8>]| rs.encode_idx(&shard, index, &mut views(parity));
    assert_eq!(encode(4, &mut parity), Err(Error::InvalidShardCount));
    assert_eq!(encode(0, &mut parity[..1]), Err(Error::TooFewShards));
    assert_eq!(encode(0, &mut short), Err(Error::ShardSizeMismatch));

    let old: [&[u8]; 4] = [&shard, &[], &shard, &shard];
    let update = |new: &[&[u8]], parity: &mut [Vec<u8>]| rs.update(&old, new, &mut views(parity));
    let none: &[u8] = &[];
    let first: [&[u8]; 4] = [&shard, none, none, none];
    let second: [&[u8]; 4] = [none, &shard, none, none];
    assert_eq!(update(&[none; 4], &mut parity), Err(Error::NoShardData));
    assert_eq!(update(&second, &mut parity), Err(Error::InvalidInput));
    assert_eq!(update(&first[..3], &mut parity), Err(Error::TooFewShards));
    assert_eq!(update(&first, &mut short), Err(Error::ShardSizeMismatch));

    let mut block: Vec<Option<Vec<u8>>> = vec![Some(shard.to_vec()); 6];
    let some = rs.reconstruct_some(&mut block, &[true; 5]);
    assert_eq!(some, Err(Error::InvalidInput));

    let mut out = [0u8; 64];
    let mut decode = |expected: [bool; 6], input: usize, output: usize| {
        let mut dst: [Option<&mut [u8]>; 6] = [const { None }; 6];
        dst[output] = Some(&mut out);
        let mut shards: [Option<&[u8]>; 6] = [None; 6];
        shards[input] = Some(&shard);
        rs.decode_idx(&mut dst, &expected, &shards)
    };
    let four = [false, true, true, true, true, false];
    let three = [false, true, true, true, false, false];
    assert_eq!(decode(four, 1, 0), Ok(()));
    assert_eq!(decode(four, 5, 0), Err(Error::InvalidInput));
    assert_eq!(decode(four, 1, 2), Err(Error::InvalidInput));
    assert_eq!(decode(three, 1, 0), Err(Error::TooFewShards));
}

/// The count of threads and the least share of a thread must not change the bytes.
#[test]
fn threads_do_not_change_a_byte() {
    for (data, parity) in SHAPES {
        let one = ReedSolomon::new(data, parity).unwrap();
        for size in [1, 4095, 4096, 4097, 70_001, 300_000] {
            let block = encoded(&one, size);
            for (threads, least) in [(2, 1), (3, 5000), (16, 1), (0, usize::MAX), (5, 0)] {
                let options = Options::new().max_threads(threads).min_split_size(least);
                let rs = ReedSolomon::with_options(data, parity, &options).unwrap();
                let name = format!("{data}x{parity} size {size} threads {threads} least {least}");
                assert!(encoded_from(&rs, &block) == block, "{name}");
                assert_eq!(rs.verify(&refs(&block)), Ok(true), "{name}");
                let lost: Vec<usize> = (0..parity.min(data)).collect();
                let mut shards = without(&block, &lost);
                rs.reconstruct(&mut shards).unwrap();
                assert!(shards.iter().flatten().eq(block.iter()), "{name}");
            }
        }
    }
}

fn encoded_from(rs: &ReedSolomon, block: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let mut shards = block.to_vec();
    for shard in &mut shards[rs.data_shards()..] {
        shard.fill(0xA5);
    }
    rs.encode(&mut views(&mut shards)).unwrap();
    shards
}

/// The kernel of the options also multiplies single buffers.
#[test]
fn the_kernel_multiplies_buffers_of_the_caller() {
    let kernels = [Options::new(), Options::new().avx2(false).neon(false)];
    let input = Rand { state: 1 }.bytes(1000);
    for options in kernels {
        let kernel = options.kernel();
        for coef in [0, 1, 2, 0x8e, 0xff] {
            let want: Vec<u8> = input.iter().map(|&b| gf256::multiply(coef, b)).collect();
            let mut out = vec![0x5a; 1000];
            kernel.code(&[coef], &[&input], &mut [&mut out], true);
            assert!(out == want, "{} times {coef}", kernel.name());
            kernel.code(&[coef], &[&input], &mut [&mut out], false);
            assert!(out.iter().all(|&byte| byte == 0), "{}", kernel.name());
        }
    }
    assert_eq!(
        Options::new().avx2(false).neon(false).kernel().name(),
        "table"
    );
}

/// `rebuild` writes only to the wanted buffers, on every codec.
#[test]
fn rebuild_fills_the_buffers_of_the_caller() {
    for (data, parity, kind) in [
        (12, 4, CodecKind::Auto),
        (5, 3, CodecKind::Leopard),
        (5, 3, CodecKind::Leopard16),
    ] {
        let options = Options::new().codec(kind);
        let rs = ReedSolomon::with_options(data, parity, &options).unwrap();
        let block = encoded(&rs, 1024);
        let mut buffers = rs.alloc_aligned(1024);
        // Shard 3 is lost, but nobody wants it.
        let total = rs.total_shards();
        let mut list: Vec<Shard> = buffers
            .shards_mut()
            .into_iter()
            .map(Shard::Wanted)
            .collect();
        for index in (0..total - 1).filter(|&index| index != 1) {
            list[index] = Shard::Present(&block[index]);
        }
        list[3] = Shard::Lost;
        rs.rebuild(&mut list).unwrap();
        for (index, shard) in buffers.shards().iter().enumerate() {
            if index == 1 || index == total - 1 {
                assert!(*shard == block[index], "{rs:?} shard {index}");
            } else {
                assert!(shard.iter().all(|&byte| byte == 0), "{rs:?} shard {index}");
            }
        }

        let (mut short, mut other) = ([7u8; 1023], [7u8; 1024]);
        let mut few: Vec<Shard> = block.iter().map(|shard| Shard::Present(shard)).collect();
        assert_eq!(rs.rebuild(&mut few), Ok(()));
        for shard in &mut few[..=parity] {
            *shard = Shard::Lost;
        }
        assert_eq!(rs.rebuild(&mut few), Ok(()));
        few[0] = Shard::Wanted(&mut short);
        assert_eq!(rs.rebuild(&mut few), Err(Error::ShardSizeMismatch));
        few[0] = Shard::Wanted(&mut other);
        assert_eq!(rs.rebuild(&mut few), Err(Error::TooFewShards));
        assert_eq!(rs.rebuild(&mut few[1..]), Err(Error::TooFewShards));
        few.fill_with(|| Shard::Lost);
        assert_eq!(rs.rebuild(&mut few), Err(Error::NoShardData));
        assert!(short == [7; 1023] && other == [7; 1024]);
    }
}

/// A caller can hand a kernel any buffers. It stops at the shortest one, and refuses too few coefficients.
#[test]
fn a_kernel_stays_inside_the_buffers_of_the_caller() {
    let kernel = Options::new().kernel();
    let input = [3u8; 700];
    for (inputs, outputs) in [(1, 1), (8, 4), (12, 4), (11, 13)] {
        let coefs: Vec<u8> = (0..inputs * outputs).map(|i| i as u8 + 1).collect();
        let shards = vec![&input[..]; inputs];
        let mut short = vec![[0x5a; 300]; outputs];
        let mut long = vec![[0x5a; 900]; outputs];
        let mut views: Vec<&mut [u8]> = short.iter_mut().map(|s| &mut s[..]).collect();
        kernel.code(&coefs, &shards, &mut views, true);
        let mut views: Vec<&mut [u8]> = long.iter_mut().map(|s| &mut s[..]).collect();
        kernel.code(&coefs, &shards, &mut views, true);
        for ((short, long), row) in short.iter().zip(&long).zip(coefs.chunks(inputs)) {
            let want = row.iter().fold(0, |sum, &c| sum ^ gf256::multiply(c, 3));
            assert!(short.iter().chain(&long[..700]).all(|&byte| byte == want));
            assert!(long[700..].iter().all(|&byte| byte == 0x5a));
        }
        let few = std::panic::AssertUnwindSafe(|| {
            let mut buffers = vec![[0u8; 700]; outputs];
            let mut views: Vec<&mut [u8]> = buffers.iter_mut().map(|s| &mut s[..]).collect();
            Options::new()
                .kernel()
                .code(&coefs[1..], &shards, &mut views, true);
        });
        assert!(std::panic::catch_unwind(few).is_err(), "{inputs}x{outputs}");
    }
}

#[test]
fn an_update_without_parity_shards_checks_only_the_changed_shards() {
    let rs = ReedSolomon::new(2, 0).unwrap();
    let old: [&[u8]; 2] = [&[1], &[7, 8]];
    assert_eq!(rs.update(&old, &[&[2], &[]], &mut []), Ok(()));
    let changed: [&[u8]; 2] = [&[2], &[3]];
    assert_eq!(
        rs.update(&old, &changed, &mut []),
        Err(Error::ShardSizeMismatch)
    );
}
