//! The operations of a Leopard codec on the bytes of its shards.
//!
//! [`Kernels`] runs each operation. The machine code of the CPU codes whole passes, and the loops of the field
//! in plain Rust code the bytes that it leaves. Without machine code, those loops code every byte.

use super::field::Element;
use crate::machine_leo::{sets, Form, LeoKernels};
use crate::machine_xor::{xor_slices, XorKernels};
use crate::options::IsaSet;
use std::marker::PhantomData;

/// The code that a codec multiplies and adds with. The buffers of one call have the same length, which is a
/// multiple of [`UNIT`](super::UNIT).
///
/// An exponent names a constant. The order of the field names the element 0 in a butterfly, and the element 1 in
/// a multiply.
#[derive(Clone, Copy)]
pub(crate) struct Kernels<E> {
    /// The machine code for the multiplies, and what it reads of every constant of the field.
    machine: Option<(&'static LeoKernels, &'static [u64])>,
    xor: Option<&'static XorKernels>,
    field: PhantomData<E>,
}

impl<E> std::fmt::Debug for Kernels<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let set = self.machine.map_or("portable", |(set, _)| set.name);
        f.debug_tuple("Kernels").field(&set).finish()
    }
}

impl<E: Element> Kernels<E> {
    /// The fastest code of the running CPU that needs no instruction set of `isa_off`.
    pub(crate) fn allowed(isa_off: IsaSet) -> Self {
        let sets = sets()[E::BYTES - 1];
        Self {
            machine: LeoKernels::allowed(sets, isa_off).map(|set| (set, E::constants(set.form))),
            xor: XorKernels::allowed(isa_off),
            field: PhantomData,
        }
    }

    /// The machine code, with what it reads of the constant of `exponent`.
    fn machine(&self, exponent: E) -> Option<(&'static LeoKernels, &'static [u64])> {
        let (set, constants) = self.machine?;
        let words = set.words();
        Some((set, &constants[exponent.index() * words..][..words]))
    }

    /// Adds `input` into `output`.
    pub(crate) fn add(&self, output: &mut [u8], input: &[u8]) {
        xor_slices(self.xor, output, input);
    }

    /// Writes the products of `input` with a constant over `output`.
    pub(crate) fn multiply(&self, output: &mut [u8], input: &[u8], exponent: E) {
        if exponent == E::default() || exponent == E::ORDER {
            output.copy_from_slice(input);
            return;
        }
        let machine = self.machine(exponent);
        let done = machine.map_or(0, |(set, constant)| set.multiply(output, input, constant));
        if done < output.len() {
            E::multiply(&mut output[done..], &input[done..], exponent);
        }
    }

    /// Adds the products of `input` with a constant into `output`.
    pub(crate) fn multiply_add(&self, output: &mut [u8], input: &[u8], exponent: E) {
        if exponent == E::default() || exponent == E::ORDER {
            self.add(output, input);
            return;
        }
        let machine = self.machine(exponent);
        let done = machine.map_or(0, |(set, constant)| {
            set.multiply_add(output, input, constant)
        });
        if done < output.len() {
            E::multiply_add(&mut output[done..], &input[done..], exponent);
        }
    }

    /// Runs a butterfly of the inverse transform: `y ^= x`, then `x ^= y * constant`.
    pub(crate) fn inverse_butterfly(&self, x: &mut [u8], y: &mut [u8], exponent: E) {
        if exponent == E::ORDER {
            self.add(y, x);
            return;
        }
        let machine = self.machine(exponent);
        let done = machine.map_or(0, |(set, constant)| set.inverse(x, y, constant));
        if done < x.len() {
            E::inverse_butterfly(&mut x[done..], &mut y[done..], exponent);
        }
    }

    /// Runs a butterfly of the forward transform: `x ^= y * constant`, then `y ^= x`.
    pub(crate) fn forward_butterfly(&self, x: &mut [u8], y: &mut [u8], exponent: E) {
        if exponent == E::ORDER {
            self.add(y, x);
            return;
        }
        let machine = self.machine(exponent);
        let done = machine.map_or(0, |(set, constant)| set.forward(x, y, constant));
        if done < x.len() {
            E::forward_butterfly(&mut x[done..], &mut y[done..], exponent);
        }
    }

    /// Takes four buffers through two layers of the inverse transform. The exponents belong to the first pair, to
    /// both pairs at twice the distance, and to the second pair.
    pub(crate) fn inverse_group(&self, mut buffers: [&mut [u8]; 4], exponents: [E; 3]) {
        let done = self.group(&mut buffers, exponents, true);
        let [a, b, c, d] = buffers.map(|buffer| &mut buffer[done..]);
        let [first, both, second] = exponents;
        if !a.is_empty() {
            self.inverse_butterfly(a, b, first);
            self.inverse_butterfly(c, d, second);
            self.inverse_butterfly(a, c, both);
            self.inverse_butterfly(b, d, both);
        }
    }

    /// Takes four buffers through two layers of the forward transform, with the exponents of
    /// [`Kernels::inverse_group`].
    pub(crate) fn forward_group(&self, mut buffers: [&mut [u8]; 4], exponents: [E; 3]) {
        let done = self.group(&mut buffers, exponents, false);
        let [a, b, c, d] = buffers.map(|buffer| &mut buffer[done..]);
        let [first, both, second] = exponents;
        if !a.is_empty() {
            self.forward_butterfly(a, c, both);
            self.forward_butterfly(b, d, both);
            self.forward_butterfly(a, b, first);
            self.forward_butterfly(c, d, second);
        }
    }

    /// Runs the machine code of a group and answers the bytes that it coded in each buffer.
    fn group(&self, buffers: &mut [&mut [u8]; 4], exponents: [E; 3], inverse: bool) -> usize {
        self.machine.map_or(0, |(set, _)| {
            let constants = exponents.map(|exponent| {
                let machine = self.machine(exponent).filter(|_| exponent != E::ORDER);
                machine.map(|(_, constant)| constant)
            });
            set.group(buffers, constants, inverse)
        })
    }
}

/// What machine code of one form reads of every constant of the field, by exponent.
pub(crate) fn constants<E: Element>(form: Form) -> Vec<u64> {
    let tables = E::tables();
    let mut words = vec![0; E::COUNT * E::BYTES * E::BYTES * form.words()];
    let mut parts = words.chunks_exact_mut(form.words());
    for exponent in 0..E::COUNT {
        for (output, input) in (0..E::BYTES).flat_map(|o| (0..E::BYTES).map(move |i| (o, i))) {
            let product = |byte: u8| {
                let element = E::from_low_bits(usize::from(byte) << (8 * input));
                let product = tables.product(element, E::from_low_bits(exponent));
                (product.index() >> (8 * output)) as u8
            };
            form.fill(
                product,
                parts
                    .next()
                    .expect("a constant has a part per pair of bytes"),
            );
        }
    }
    words
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::leopard::records::Rand;
    use crate::leopard::UNIT;

    /// The bytes on either side of a buffer that no call may change.
    const GUARD: usize = 64;

    /// The operations of [`Kernels`] by the count of their buffers.
    const PAIRS: [&str; 5] = ["add", "multiply", "multiply_add", "inverse", "forward"];
    const GROUPS: [&str; 2] = ["inverse_group", "forward_group"];

    fn run<E: Element>(kernels: &Kernels<E>, name: &str, x: [&mut [u8]; 4], exponents: [E; 3]) {
        let exponent = exponents[2];
        match (name, x) {
            ("add", [a, b, ..]) => kernels.add(a, b),
            ("multiply", [a, b, ..]) => kernels.multiply(a, b, exponent),
            ("multiply_add", [a, b, ..]) => kernels.multiply_add(a, b, exponent),
            ("inverse", [a, b, ..]) => kernels.inverse_butterfly(a, b, exponent),
            ("forward", [a, b, ..]) => kernels.forward_butterfly(a, b, exponent),
            ("inverse_group", x) => kernels.inverse_group(x, exponents),
            ("forward_group", x) => kernels.forward_group(x, exponents),
            _ => unreachable!("{name} is no operation"),
        }
    }

    /// The operation on one element of each buffer, from its definition.
    fn define<E: Element>(name: &str, x: &mut [E; 4], [first, both, second]: [E; 3]) {
        let tables = E::tables();
        let sum = |a: E, b: E| E::from_low_bits(a.index() ^ b.index());
        let times = |a, exponent| match exponent == E::ORDER {
            true => E::default(),
            false => tables.product(a, exponent),
        };
        let inverse = |x: &mut [E; 4], a: usize, b: usize, exponent| {
            x[b] = sum(x[b], x[a]);
            x[a] = sum(x[a], times(x[b], exponent));
        };
        let forward = |x: &mut [E; 4], a: usize, b: usize, exponent| {
            x[a] = sum(x[a], times(x[b], exponent));
            x[b] = sum(x[b], x[a]);
        };
        match name {
            "add" => x[0] = sum(x[0], x[1]),
            "multiply" => x[0] = tables.product(x[1], second),
            "multiply_add" => x[0] = sum(x[0], tables.product(x[1], second)),
            "inverse" => inverse(x, 0, 1, second),
            "forward" => forward(x, 0, 1, second),
            "inverse_group" => {
                inverse(x, 0, 1, first);
                inverse(x, 2, 3, second);
                inverse(x, 0, 2, both);
                inverse(x, 1, 3, both);
            }
            "forward_group" => {
                forward(x, 0, 2, both);
                forward(x, 1, 3, both);
                forward(x, 0, 1, first);
                forward(x, 2, 3, second);
            }
            _ => unreachable!("{name} is no operation"),
        }
    }

    /// The elements of a buffer. A unit holds the low bytes of its elements first.
    fn elements<E: Element>(buffer: &[u8]) -> Vec<E> {
        let count = UNIT / E::BYTES;
        let element = |unit: &[u8], i: usize| {
            let bytes = (0..E::BYTES).map(|byte| usize::from(unit[byte * count + i]) << (8 * byte));
            E::from_low_bits(bytes.sum())
        };
        buffer
            .chunks_exact(UNIT)
            .flat_map(|unit| (0..count).map(move |i| element(unit, i)))
            .collect()
    }

    /// Runs one operation on random buffers that start at odd addresses, and compares every element with the
    /// definition and every byte beside the buffers with what it was.
    fn check<E: Element>(kernels: &Kernels<E>, name: &str, bytes: usize, exponents: [E; 3]) {
        let set = kernels.machine.map_or("portable", |(set, _)| set.name);
        let at = format!("{set} {name} of {bytes} bytes with {exponents:?}");
        let mut rand = Rand {
            state: bytes as u64,
        };
        let old: [Vec<u8>; 4] = std::array::from_fn(|_| {
            let mut buffer = vec![0; bytes + 3 * GUARD];
            rand.fill(&mut buffer);
            buffer
        });
        let range = |index: usize| {
            let start = GUARD + 1 + 2 * ((7 * index + bytes / UNIT) % 32);
            start..start + bytes
        };
        let mut new = old.clone();
        let mut index = 0;
        let buffers = new.each_mut().map(|buffer| {
            index += 1;
            &mut buffer[range(index - 1)]
        });
        run(kernels, name, buffers, exponents);

        let read = |buffers: &[Vec<u8>; 4]| -> [Vec<E>; 4] {
            std::array::from_fn(|index| elements(&buffers[index][range(index)]))
        };
        let (before, after) = (read(&old), read(&new));
        for i in 0..before[0].len() {
            let mut want: [E; 4] = std::array::from_fn(|index| before[index][i]);
            define(name, &mut want, exponents);
            let got: [E; 4] = std::array::from_fn(|index| after[index][i]);
            assert_eq!(got, want, "{at}: element {i}");
        }
        for (index, (old, new)) in old.iter().zip(&new).enumerate() {
            let range = range(index);
            assert!(
                old[..range.start] == new[..range.start],
                "{at}: buffer {index}"
            );
            assert!(old[range.end..] == new[range.end..], "{at}: buffer {index}");
        }
    }

    /// Every set that the CPU runs, and the plain Rust, follow the definition of each operation, at lengths
    /// around the passes of the machine code.
    fn check_field<E: Element>() {
        let machine = sets()[E::BYTES - 1].iter().filter(|set| (set.ready)());
        let machine = machine.map(|set| Some((set, E::constants(set.form))));
        for machine in machine.chain([None]) {
            let xor = XorKernels::allowed(IsaSet::default()).filter(|_| machine.is_some());
            let kernels = Kernels::<E> {
                machine,
                xor,
                field: PhantomData,
            };
            let last = E::ORDER.index();
            for units in [0, 1, 2, 3, 4, 5, 7, 65] {
                for exponent in [0, 1, 2, 77, last - 1, last] {
                    let near = |step| E::from_low_bits((exponent + step) % last);
                    let exponents = [near(5), near(9), E::from_low_bits(exponent)];
                    for name in PAIRS.into_iter().chain(GROUPS) {
                        check(&kernels, name, units * UNIT, exponents);
                    }
                    let no12 = [E::ORDER, E::ORDER, near(3)];
                    let mixed = [near(5), E::ORDER, near(3)];
                    for name in GROUPS {
                        check(&kernels, name, units * UNIT, no12);
                        check(&kernels, name, units * UNIT, mixed);
                    }
                }
            }
        }
    }

    #[test]
    fn every_set_follows_the_definitions() {
        check_field::<u8>();
        check_field::<u16>();
    }

    /// A caller that takes the vector base of an architecture away gets the plain Rust.
    #[test]
    fn a_set_that_needs_a_set_taken_away_is_skipped() {
        let none = IsaSet::AVX2.with(IsaSet::NEON);
        assert!(Kernels::<u8>::allowed(none).machine.is_none());
        assert!(Kernels::<u16>::allowed(none).machine.is_none());
        let first = sets()[0].iter().find(|set| (set.ready)());
        let chosen = Kernels::<u8>::allowed(IsaSet::default()).machine;
        assert_eq!(chosen.map(|(set, _)| set.name), first.map(|set| set.name));
    }
}
