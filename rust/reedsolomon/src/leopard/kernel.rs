//! The operations of a Leopard codec on the bytes of its shards.
//!
//! [`Kernels`] runs each operation. The machine code of the CPU codes whole passes, and plain Rust codes the bytes
//! that it leaves. Without machine code, plain Rust codes every byte.

use super::field::Element;
use crate::constant::Form;
use crate::machine_leo::LeoKernels;
use crate::options::IsaSet;
use std::marker::PhantomData;

/// The code that a codec multiplies and adds with. The buffers of one call have the same length, which is a
/// multiple of [`UNIT`](super::UNIT).
///
/// An exponent names a constant. The order of the field names the element 0 in a butterfly, and the element 1 in
/// a multiply.
#[derive(Clone, Copy)]
pub(crate) struct Kernels<E> {
    /// The machine code. The second set codes what the first one leaves: its passes are shorter, and it reads a
    /// constant in the same form.
    machine: [Option<LeoKernels>; 2],
    /// What the sets read of every constant of the field, by exponent.
    constants: &'static [u64],
    field: PhantomData<E>,
}

impl<E> std::fmt::Debug for Kernels<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let names = self.machine.map(|set| set.map(LeoKernels::name));
        f.debug_tuple("Kernels").field(&names).finish()
    }
}

impl<E: Element> Kernels<E> {
    /// The fastest code of the running CPU that needs no instruction set of `isa_off`.
    pub(crate) fn allowed(isa_off: IsaSet) -> Self {
        let mut sets = LeoKernels::allowed(E::BYTES, isa_off);
        let first = sets.next();
        let rest = first.and_then(|first| {
            sets.find(|set| set.form() == first.form() && set.bytes() < first.bytes())
        });
        Self::over([first, rest])
    }

    fn over(machine: [Option<LeoKernels>; 2]) -> Self {
        Self {
            machine,
            constants: machine[0].map_or(&[], |set| E::constants(set.form())),
            field: PhantomData,
        }
    }

    /// Runs `code` with each set over the bytes from an offset on, which the sets before it left. `code` answers the
    /// bytes that it coded. The answer is the bytes that all sets coded, out of `bytes`.
    fn run(&self, bytes: usize, mut code: impl FnMut(LeoKernels, usize) -> usize) -> usize {
        let mut done = 0;
        for set in self.machine.into_iter().flatten() {
            if done < bytes {
                done += code(set, done);
            }
        }
        done
    }

    /// What a set reads of the constant of `exponent`.
    fn constant(&self, set: LeoKernels, exponent: E) -> &'static [u64] {
        &self.constants[exponent.index() * set.words()..][..set.words()]
    }

    /// Adds `input` into `output`.
    pub(crate) fn add(&self, output: &mut [u8], input: &[u8]) {
        let done = self.run(output.len(), |set, from| {
            set.add(&mut output[from..], &input[from..])
        });
        for (output, input) in output[done..].iter_mut().zip(&input[done..]) {
            *output ^= input;
        }
    }

    /// Writes the products of `input` with a constant over `output`.
    pub(crate) fn multiply(&self, output: &mut [u8], input: &[u8], exponent: E) {
        if exponent == E::default() || exponent == E::ORDER {
            output.copy_from_slice(input);
            return;
        }
        let done = self.run(output.len(), |set, from| {
            let constant = self.constant(set, exponent);
            set.multiply(&mut output[from..], &input[from..], constant, true)
        });
        output[done..].fill(0);
        multiply_add_plain(&mut output[done..], &input[done..], exponent);
    }

    /// Adds the products of `input` with a constant into `output`.
    pub(crate) fn multiply_add(&self, output: &mut [u8], input: &[u8], exponent: E) {
        if exponent == E::default() || exponent == E::ORDER {
            self.add(output, input);
            return;
        }
        let done = self.run(output.len(), |set, from| {
            let constant = self.constant(set, exponent);
            set.multiply(&mut output[from..], &input[from..], constant, false)
        });
        multiply_add_plain(&mut output[done..], &input[done..], exponent);
    }

    /// Runs a butterfly of the inverse transform: `y ^= x`, then `x ^= y * constant`.
    pub(crate) fn inverse_butterfly(&self, x: &mut [u8], y: &mut [u8], exponent: E) {
        if exponent == E::ORDER {
            self.add(y, x);
            return;
        }
        let done = self.run(x.len(), |set, from| {
            let constant = self.constant(set, exponent);
            set.inverse(&mut x[from..], &mut y[from..], constant)
        });
        let (x, y) = (&mut x[done..], &mut y[done..]);
        self.add(y, x);
        multiply_add_plain(x, y, exponent);
    }

    /// Runs a butterfly of the forward transform: `x ^= y * constant`, then `y ^= x`.
    pub(crate) fn forward_butterfly(&self, x: &mut [u8], y: &mut [u8], exponent: E) {
        if exponent == E::ORDER {
            self.add(y, x);
            return;
        }
        let done = self.run(x.len(), |set, from| {
            let constant = self.constant(set, exponent);
            set.forward(&mut x[from..], &mut y[from..], constant)
        });
        let (x, y) = (&mut x[done..], &mut y[done..]);
        multiply_add_plain(x, y, exponent);
        self.add(y, x);
    }

    /// Takes four buffers through two layers of the inverse transform. The exponents belong to the first pair, to
    /// both pairs at twice the distance, and to the second pair.
    pub(crate) fn inverse_group(&self, buffers: [&mut [u8]; 4], exponents: [E; 3]) {
        let [a, b, c, d] = self.group(buffers, exponents, true);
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
    pub(crate) fn forward_group(&self, buffers: [&mut [u8]; 4], exponents: [E; 3]) {
        let [a, b, c, d] = self.group(buffers, exponents, false);
        let [first, both, second] = exponents;
        if !a.is_empty() {
            self.forward_butterfly(a, c, both);
            self.forward_butterfly(b, d, both);
            self.forward_butterfly(a, b, first);
            self.forward_butterfly(c, d, second);
        }
    }

    /// Runs the machine code of a group and answers the parts of the buffers that it left.
    fn group<'a>(
        &self,
        mut buffers: [&'a mut [u8]; 4],
        exponents: [E; 3],
        inverse: bool,
    ) -> [&'a mut [u8]; 4] {
        let done = self.run(buffers[0].len(), |set, from| {
            let constants = exponents
                .map(|exponent| (exponent != E::ORDER).then(|| self.constant(set, exponent)));
            let mut rest = buffers.each_mut().map(|buffer| &mut buffer[from..]);
            set.group(&mut rest, constants, inverse)
        });
        buffers.map(|buffer| &mut buffer[done..])
    }
}

/// [`Element::multiply_add`] for the bytes that the machine code left, which mostly are none.
fn multiply_add_plain<E: Element>(output: &mut [u8], input: &[u8], exponent: E) {
    if !output.is_empty() {
        E::multiply_add(output, input, exponent);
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
    use crate::leopard::UNIT;
    use crate::leopard::tests::common::Rand;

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
            .as_chunks::<UNIT>()
            .0
            .iter()
            .flat_map(|unit| (0..count).map(move |i| element(unit, i)))
            .collect()
    }

    /// Runs one operation on random buffers that start at odd addresses, and compares every element with the
    /// definition and every byte beside the buffers with what it was.
    fn check<E: Element>(kernels: &Kernels<E>, name: &str, bytes: usize, exponents: [E; 3]) {
        let at = format!("{kernels:?} {name} of {bytes} bytes with {exponents:?}");
        let mut rand = Rand {
            state: bytes as u64,
        };
        let old: [Vec<u8>; 4] = std::array::from_fn(|_| rand.bytes(bytes + 3 * GUARD));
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

    /// Every set that the CPU runs, alone and as the codec picks it, and the plain Rust follow the definition of each
    /// operation, at lengths around the passes of the machine code.
    fn check_field<E: Element>() {
        let alone = LeoKernels::allowed(E::BYTES, IsaSet::default());
        let alone = alone.map(|set| Kernels::over([Some(set), None]));
        let picked = [
            Kernels::over([None; 2]),
            Kernels::allowed(IsaSet::default()),
        ];
        for kernels in alone.chain(picked) {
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
        assert!(Kernels::<u8>::allowed(none).machine[0].is_none());
        assert!(Kernels::<u16>::allowed(none).machine[0].is_none());
    }

    /// Machine code leaves no unit of 64 bytes to the plain Rust, which is many times slower.
    #[test]
    fn machine_code_covers_every_unit() {
        let machine = Kernels::<u16>::allowed(IsaSet::default()).machine;
        if let Some(last) = machine.into_iter().flatten().last() {
            assert_eq!(last.bytes(), UNIT);
        }
    }
}
